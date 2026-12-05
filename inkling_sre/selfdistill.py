"""Self-distillation SFT rows from the policy's own sampled turns, and the dev split they are checked on.

Rows come from the student's own samples (gen_teacher.py --completions --no_system, optionally --guide): the guide
is only ever in the prompt that was sent, never in a row, so the model learns to reach the guided answers from the
plain prompt (context distillation). Rows are the student's own text, so their style and length stay its own.

Dev split (`dev`): a fixed, stratified slice of the train items, held out of the rows and used to pick checkpoints.
    python -m inkling_sre.selfdistill dev --items <train jsonl>... --out <dev ids json> [--frac 0.2]
        [--frac_for rcaeval:cpu=0.4 genaiops:*=0.05 genaiops:none=0.2]

Rows (`rows`):
    python -m inkling_sre.selfdistill rows --items <train jsonl>... --samples <samples jsonl>... --out <sft jsonl>
        [--dev <dev ids json> --dev_out <sft jsonl>] [--guide <guide txt>]... [--min_correct 2]
        [--max_completion_tokens 1500] [--max_answer_chars 600] [--per_class_cap 120] [--drops_out <json>]

Per sample, in order (each drop reason is counted):
  - the whole turn must split exactly (`turn_ok`) and end normally; the answer must score strict;
  - completion tokens <= --max_completion_tokens; answer <= --max_answer_chars and no markdown headings/bold;
  - no mention of the guide: words such as "guide" or "field notes", or any 5-word run shared with a guide that is
    not also in the item's own prompt;
  - RCAEval: the thinking names the gold component and the metrics that decide the fault type (EVIDENCE below).
Per item: at least --min_correct strict samples among those sent with the same prompt variant (a single lucky draw
is not kept); then the shortest passing sample. Per (benchmark, gold reason) at most --per_class_cap rows, chosen by a
fixed hash so the class mix stays close to the train mix.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

REASONING_EFFORT = "low"

# metric words the thinking must mention for an RCAEval fault type (any one per group)
EVIDENCE = {
    "cpu": [r"\bcpu\b", r"\bmem(ory)?\b"],
    "disk": [r"\bcpu\b|disk", r"\bmem(ory)?\b|diskio|disk ?i/?o"],
    "mem": [r"\bmem(ory)?\b"],
    "delay": [r"p50|latency-50|median", r"p90|latency-90|tail"],
    "loss": [r"p50|latency-50|median|socket", r"p90|latency-90|tail|socket"],
    "socket": [r"socket"],
}
GUIDE_WORDS = re.compile(r"\b(guide|field notes?|the notes|notes say|per the notes|as instructed above)\b", re.I)
REF = re.compile(r"\b(?:(?:per|as|from) (?:the )?|the )?field notes?(?: (?:explicitly |also |clearly )?(?:say|says|state|states|note|notes|mention|mentions)(?: that)?)?\s*:?\s*", re.I)
MARKDOWN = re.compile(r"^\s*(#{1,6}\s|\*\*|\|)", re.M)


def read_jsonl(paths: list[str]) -> list[dict]:
    out = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            out += [json.loads(l) for l in f if l.strip()]
    return out


def _h(s: str) -> str:
    return hashlib.md5(s.encode()).hexdigest()


def stratum(it: dict) -> str:
    reason = it["gold"][0].get("reason", "") if it.get("gold") else ""
    system = it.get("system") or it.get("source", "")
    if it["benchmark"] == "openrca":
        reason = "n=%d" % len(it["gold"])
    return f"{it['benchmark']}|{system}|{reason}"


def dev_split(items: list[dict], frac: float, frac_for: dict[str, float] | None = None) -> list[str]:
    """Item ids held out as dev: per stratum (benchmark, system, gold reason; OpenRCA by gold count), the items with
    the lowest id hash, round(frac * n) of them (at least 1 when the stratum has 3 or more). frac_for overrides the
    fraction per "benchmark:reason", then per "benchmark:*"."""
    frac_for = frac_for or {}
    groups: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        if it["split"] == "train":
            groups[stratum(it)].append(it)
    dev = []
    for key, its in sorted(groups.items()):
        bench, _, reason = key.split("|")
        f = frac_for.get(f"{bench}:{reason}", frac_for.get(f"{bench}:*", frac))
        n = round(f * len(its))
        if n == 0 and len(its) >= 3:
            n = 1
        dev += [it["id"] for it in sorted(its, key=lambda x: _h(x["id"]))[:n]]
    return sorted(dev)


def shingles(text: str, n: int = 5) -> set[str]:
    w = re.findall(r"[a-z0-9]+", text.lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def scrub_refs(text: str) -> str:
    """Remove explicit references to the guide ("Field notes: X" -> "X"), keeping the statement itself."""
    out = REF.sub("", text)
    return re.sub(r"(^|[.!?]\s+|\n)([a-z])", lambda m: m.group(1) + m.group(2).upper(), out)


def mentions_guide(text: str, guide_shingles: set[str], prompt: str, copy_check: bool = True) -> bool:
    if GUIDE_WORDS.search(text):
        return True
    if not copy_check:
        return False
    own = guide_shingles - shingles(prompt)
    return bool(own & shingles(text))


def cites_evidence(it: dict, thinking: str) -> bool:
    if it["benchmark"] != "rcaeval":
        return True
    g = it["gold"][0]
    t = thinking.lower()
    if g["component"].lower() not in t:
        return False
    return all(re.search(p, t) for p in EVIDENCE.get(g["reason"], []))


def build_rows(items: list[dict], samples: list[dict], guides: list[str] = (), min_correct: int = 2,
               max_completion_tokens: int | None = None, max_answer_chars: int | None = None,
               per_class_cap: int | None = None, drops: Counter | None = None, scrub: bool = False,
               copy_check: bool = True) -> list[dict]:
    """scrub: strip explicit references to the guide from guided samples before the checks (the stated rule stays);
    copy_check: also drop samples sharing a 5-word run with a guide (off when restated rules are wanted)."""
    by_id = {it["id"]: it for it in items}
    drops = drops if drops is not None else Counter()
    gsh = set().union(*(shingles(g) for g in guides)) if guides else set()
    correct: Counter = Counter()  # (item, variant) -> strict count
    for s in samples:
        if s["item_id"] in by_id and s.get("strict"):
            correct[(s["item_id"], s.get("guide"))] += 1
    cands: dict[str, list[tuple]] = defaultdict(list)
    for s in samples:
        it = by_id.get(s["item_id"])
        if it is None or it["split"] != "train":
            continue
        if not s.get("strict"):
            continue
        if not s.get("turn_ok") or s.get("finish_reason") not in (None, "stop"):
            drops["turn_not_exact"] += 1
            continue
        if correct[(s["item_id"], s.get("guide"))] < min_correct:
            drops["item_below_min_correct"] += 1
            continue
        thinking, answer = (s.get("reasoning") or "").strip(), s["completion"].strip()
        if scrub and s.get("guide"):
            t2 = scrub_refs(thinking)
            if t2 != thinking:
                drops["scrubbed_refs (kept)"] += 1
            thinking = t2.strip()
        if not thinking:
            drops["no_thinking"] += 1
            continue
        n = (s.get("usage") or {}).get("completion_tokens", 0)
        if max_completion_tokens and n > max_completion_tokens:
            drops["over_completion_tokens"] += 1
            continue
        if (max_answer_chars and len(answer) > max_answer_chars) or MARKDOWN.search(answer):
            drops["answer_style"] += 1
            continue
        if mentions_guide(thinking + "\n" + answer, gsh, it["prompt"], copy_check):
            drops["mentions_guide"] += 1
            continue
        if not cites_evidence(it, thinking):
            drops["no_evidence"] += 1
            continue
        cands[s["item_id"]].append((n, s.get("sample", 0), s, thinking, answer))
    per_class: dict[str, list[dict]] = defaultdict(list)
    for item_id, cs in sorted(cands.items()):
        cs.sort(key=lambda c: (c[0], c[1]))
        _, _, s, thinking, answer = cs[0]
        drops["not_selected"] += len(cs) - 1
        it = by_id[item_id]
        row = {"messages": [{"role": "user", "content": it["prompt"]},
                            {"role": "assistant", "content": answer, "reasoning_content": thinking}],
               "reasoning_effort": REASONING_EFFORT,
               "source": f"{it['source']} / self ({'guided' if s.get('guide') else 'plain'})",
               "item_id": item_id}
        reason = it["gold"][0].get("reason", "") if it["benchmark"] != "openrca" else "-"
        per_class[f"{it['benchmark']}:{reason}"].append(row)
    rows = []
    for key, rs in sorted(per_class.items()):
        rs.sort(key=lambda r: _h(r["item_id"]))
        if per_class_cap and len(rs) > per_class_cap:
            drops["over_class_cap"] += len(rs) - per_class_cap
            rs = rs[:per_class_cap]
        rows += rs
    return rows


def write_jsonl(rows: list[dict], path: str) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dev")
    d.add_argument("--items", nargs="+", required=True)
    d.add_argument("--out", required=True)
    d.add_argument("--frac", type=float, default=0.2)
    d.add_argument("--frac_for", nargs="*", default=[], help="benchmark:reason=fraction")
    r = sub.add_parser("rows")
    r.add_argument("--items", nargs="+", required=True)
    r.add_argument("--samples", nargs="+", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--dev")
    r.add_argument("--dev_out")
    r.add_argument("--guide", nargs="*", default=[])
    r.add_argument("--min_correct", type=int, default=2)
    r.add_argument("--max_completion_tokens", type=int)
    r.add_argument("--max_answer_chars", type=int)
    r.add_argument("--per_class_cap", type=int)
    r.add_argument("--drops_out")
    r.add_argument("--scrub_refs", action="store_true", help="strip 'Field notes:'-style references (guided samples)")
    r.add_argument("--no_copy_check", action="store_true", help="keep samples that restate the guide's rules")
    a = ap.parse_args(argv)
    items = read_jsonl(a.items)
    if a.cmd == "dev":
        ff = {k: float(v) for k, v in (x.split("=") for x in a.frac_for)}
        ids = dev_split(items, a.frac, ff)
        Path(a.out).write_text(json.dumps(ids, indent=0), encoding="utf-8")
        print(json.dumps({"dev": len(ids), "by_stratum": Counter(stratum(i) for i in items if i["id"] in set(ids))}))
        return
    dev = set(json.loads(Path(a.dev).read_text(encoding="utf-8"))) if a.dev else set()
    guides = [Path(g).read_text(encoding="utf-8") for g in a.guide]
    samples = read_jsonl(a.samples)
    drops: Counter = Counter()
    kw = dict(guides=guides, min_correct=a.min_correct, max_completion_tokens=a.max_completion_tokens,
              max_answer_chars=a.max_answer_chars, scrub=a.scrub_refs, copy_check=not a.no_copy_check)
    train = build_rows([i for i in items if i["id"] not in dev], samples, per_class_cap=a.per_class_cap,
                       drops=drops, **kw)
    write_jsonl(train, a.out)
    out = {"rows": len(train), "by_class": Counter(r["source"].split(" / ")[0] for r in train), "drops": drops}
    if a.dev_out:
        dv = build_rows([i for i in items if i["id"] in dev], samples, **kw)
        write_jsonl(dv, a.dev_out)
        out["dev_rows"] = len(dv)
    if a.drops_out:
        Path(a.drops_out).write_text(json.dumps(drops, indent=1), encoding="utf-8")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
