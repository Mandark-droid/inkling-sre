"""Label SFT rows with an LLM as a second check, through any OpenAI-compatible API. Labels only: nothing is dropped
here; build_training.py --drop_labels applies them, so the filter is recorded and can be undone.

    python -m inkling_sre.label --kind itbench|teacher --rows <sft jsonl> --out <labels jsonl> --model <labeler> \
        --base_url <provider /v1 URL> --api_key_env <ENV VAR NAME> --provider <name> \
        [--price_in <$/M> --price_out <$/M> --budget_usd <cap> --ledger <json>] [--workers 8]

Kinds:
- itbench: the question was paraphrased by a small model; does it still ask what the (original) answer answers?
- teacher: the answer is already scored correct; does the thinking reach it from the evidence, or guess?

Each label row: {"id", "kind", "ok", "reason", "model", "provider", "usage", "cost_usd"}. A reply that is not the
asked JSON is recorded with ok null and kept out of any filter. Resumable: ids already in --out are skipped.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from inkling_sre.build_training import label_key
from inkling_sre.gen_teacher import Budget, make_client

RUBRICS = {
    "match": """You are grading an SRE assistant's answer to one incident question against the REFERENCE answer.
The assistant did not see the reference.

Mark ok=true if the ANSWER reaches the same conclusion as the REFERENCE: the same root-cause entity (or the same
alerts, symptoms, remediation steps or impacted entities, whatever the question asks for) and the same nature of
fault. Different wording or a different name for the same fault category is fine; extra correct detail is fine.
Mark ok=false if it names a different root cause or entity, misses a main element the REFERENCE has, hedges between
several answers, or adds a claim that contradicts the REFERENCE.

QUESTION:
{question}

REFERENCE:
{reference}

ANSWER:
{answer}

Reply with JSON only, on one line: {{"ok": true or false, "reason": "<one short sentence>"}}""",
    "itbench":"""You are checking one training example for an SRE assistant. The QUESTION was paraphrased by a small
model from an original question; the ANSWER is the original reference answer.

Mark ok=false only if the QUESTION is incoherent, asks about a different fault, component or task than the ANSWER
answers, or leaves out information the ANSWER depends on so that no reader could arrive at it. Otherwise ok=true.

QUESTION:
{question}

ANSWER:
{answer}

Reply with JSON only, on one line: {{"ok": true or false, "reason": "<one short sentence>"}}""",
    "teacher": """You are checking one training example for an SRE root-cause assistant. The INCIDENT is a telemetry
digest; the final ANSWER has already been verified correct. Judge only the THINKING that leads to it.

Mark ok=false if the thinking reaches the answer by guessing, contradicts itself or the evidence, cites signals that
are not in the incident, or switches to the answer without a reason. Otherwise ok=true.

INCIDENT:
{question}

THINKING:
{thinking}

ANSWER:
{answer}

Reply with JSON only, on one line: {{"ok": true or false, "reason": "<one short sentence>"}}""",
}


def row_id(r: dict) -> str:
    return label_key(r)


def fill(kind: str, r: dict) -> str:
    msgs = r["messages"]
    user = next(m["content"] for m in msgs if m["role"] == "user")
    asst = next(m for m in msgs if m["role"] == "assistant")
    return RUBRICS[kind].format(question=user, answer=asst["content"], thinking=asst.get("reasoning_content", ""),
                                reference=r.get("reference", ""))


def parse(text: str) -> tuple[bool | None, str]:
    m = re.search(r"\{.*\}", text or "", re.DOTALL)
    try:
        d = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        d = None
    if not isinstance(d, dict) or not isinstance(d.get("ok"), bool):
        return None, (text or "")[:200]
    return d["ok"], str(d.get("reason", ""))[:300]


def run(kind: str, rows: list[dict], out: Path, call, workers: int, meta: dict, budget: Budget | None) -> dict:
    done = set()
    if out.exists():
        done = {json.loads(l)["id"] for l in out.read_text(encoding="utf-8").splitlines() if l.strip()}
    jobs = [r for r in rows if row_id(r) not in done]
    lock = threading.Lock()
    stats = {"jobs": len(jobs), "ok": 0, "flagged": 0, "unparsed": 0, "errors": 0}

    def work(r):
        prompt = fill(kind, r)
        w = budget.reserve(prompt) if budget else None
        if budget and w is None:
            return
        res = call(prompt, 0)
        cost = budget.book(w, res.get("usage", {})) if budget else None
        with lock:
            if "error" in res:
                stats["errors"] += 1
                print("error", row_id(r), res["error"][:200], file=sys.stderr)
                return
            ok, reason = parse(res["content"])
            stats["ok" if ok else "unparsed" if ok is None else "flagged"] += 1
            lab = {"id": row_id(r), "kind": kind, "ok": ok, "reason": reason, "usage": res["usage"], **meta}
            if cost is not None:
                lab["cost_usd"] = cost
            with out.open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(lab, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(work, jobs))
    if budget:
        stats.update(spent_usd=round(budget.spent, 6), skipped_for_budget=budget.skipped)
    return stats


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=sorted(RUBRICS), required=True)
    ap.add_argument("--rows", required=True, help="SFT rows (build_training.py output or ITBench rows)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--base_url", required=True)
    ap.add_argument("--api_key_env", required=True)
    ap.add_argument("--provider", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max_tokens", type=int, default=2048, help="reasoning labelers bill their thinking here too")
    ap.add_argument("--price_in", type=float)
    ap.add_argument("--price_out", type=float)
    ap.add_argument("--budget_usd", type=float)
    ap.add_argument("--ledger")
    args = ap.parse_args(argv)
    key = os.environ.get(args.api_key_env)
    if not key:
        raise SystemExit(f"set {args.api_key_env}")
    budget = None
    if args.budget_usd is not None:
        if args.price_in is None or args.price_out is None:
            raise SystemExit("--budget_usd needs --price_in and --price_out")
        budget = Budget(args.price_in, args.price_out, args.budget_usd, args.max_tokens,
                        Path(args.ledger) if args.ledger else None)
    with open(args.rows, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    if args.kind == "teacher":
        # only rows with thinking to judge (original ITBench rows carry none)
        rows = [r for r in rows if any(m.get("reasoning_content") for m in r["messages"] if m["role"] == "assistant")]
    else:
        rows = [{**r, "item_id": r.get("item_id") or r["id"]} for r in rows]
    call = make_client(args.base_url, key, args.model, 0.0, args.max_tokens, system=False)
    stats = run(args.kind, rows, Path(args.out), call, args.workers,
                {"model": args.model, "provider": args.provider}, budget)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
