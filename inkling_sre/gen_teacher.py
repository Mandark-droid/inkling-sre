"""Generate teacher trajectories for training items through any OpenAI-compatible API, score each with the shared
scorer, and append them to a JSONL file. Resumable: (item id, sample index) pairs already in the output are skipped.

    python -m inkling_sre.gen_teacher --items <train jsonl> --out <samples jsonl> --model <teacher> \
        --base_url <provider /v1 URL> --api_key_env <ENV VAR NAME> [--samples 4] [--workers 8]

Every row records provider, model, sampling settings, token usage and the score, so the published dataset can
state `generated_with` and the spend can be logged. Only open-weight teachers are used for the public set.

Spend cap: with --price_in/--price_out (USD per million tokens) and --budget_usd, each call reserves its worst case
(prompt estimate + max_tokens) before it is sent and is skipped if that could pass the cap; actual cost is then
booked. --ledger names a JSON file shared by successive runs (e.g. one per teacher model), so the cap is on their
total, not per run. Run the models one after another when they share a ledger.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib import request as urlrequest

from inkling_sre.answer import final_content, split_turn
from inkling_sre.reward import score

SYSTEM = ("You are an expert site reliability engineer. Work from the evidence in the digest, keep the reasoning "
          "short and concrete, and finish with the answer block exactly as instructed.")


def done_keys(path: Path) -> set[tuple[str, int]]:
    if not path.exists():
        return set()
    keys = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                keys.add((r["item_id"], r["sample"]))
    return keys


def split_chunks(content) -> tuple[str, str]:
    """Mistral returns a reasoning turn as chunks: [{"type": "thinking", "thinking": [{"type": "text", ...}]},
    {"type": "text", "text": ...}]. Returns (answer text, thinking text); a plain string is the answer."""
    if not isinstance(content, list):
        return content or "", ""
    text, thinking = [], []
    for c in content:
        if c.get("type") == "thinking":
            thinking += [t.get("text", "") for t in c.get("thinking", []) if isinstance(t, dict)]
        elif c.get("type") == "text":
            text.append(c.get("text", ""))
    return "".join(text), "".join(thinking)


def make_client(base_url: str, api_key: str, model: str, temperature: float, max_tokens: int,
                reasoning_effort: str | None = None, system: bool = True, raw: bool = False,
                api_reasoning_effort: str | None = None, seed_field: str = "seed"):
    def call(prompt: str, seed: int) -> dict:
        messages = [{"role": "system", "content": SYSTEM}] if system else []
        body = {"model": model, "temperature": temperature, "max_tokens": max_tokens, seed_field: seed,
                "messages": messages + [{"role": "user", "content": prompt}]}
        if reasoning_effort:  # only for servers that render the template (vLLM, llama.cpp): our policy sampling
            body["chat_template_kwargs"] = {"reasoning_effort": reasoning_effort}
        if api_reasoning_effort:  # hosted APIs that take it as a request field (Mistral: "high" turns thinking on)
            body["reasoning_effort"] = api_reasoning_effort
        if raw:  # vLLM: keep the turn's special tokens, so thinking and answer split exactly (answer.split_turn)
            body["skip_special_tokens"] = False
        req = urlrequest.Request(base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"})
        for attempt in range(5):
            try:
                with urlrequest.urlopen(req, timeout=600) as resp:
                    data = json.loads(resp.read())
                msg = data["choices"][0]["message"]
                content, thinking = split_chunks(msg.get("content"))
                out = {"content": content, "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or thinking,
                       "usage": data.get("usage", {}), "finish_reason": data["choices"][0].get("finish_reason")}
                if raw:
                    turn = split_turn(out["content"])
                    out["raw"] = out["content"]
                    out["turn_ok"] = turn is not None
                    out["reasoning"], out["content"] = turn if turn else ("", final_content(out["content"]))
                return out
            except Exception as e:  # rate limits and transient errors
                if attempt == 4:
                    return {"error": f"{type(e).__name__}: {e}"}
                time.sleep(2 ** attempt * 3)
        return {"error": "unreachable"}

    return call


def native_body(prompt_ids: list[int], temperature: float, max_tokens: int, top_p: float) -> dict:
    """SGLang's native /generate request: the prompt as token ids (rendered by the caller with the model's own chat
    template), special tokens kept in the output text."""
    return {"input_ids": prompt_ids,
            "sampling_params": {"temperature": temperature, "top_p": top_p, "max_new_tokens": max_tokens,
                                "skip_special_tokens": False}}


def parse_native(data: dict) -> dict:
    """The sampler's row fields from a /generate response; the text is the whole turn, split by answer.split_turn."""
    meta = data.get("meta_info", {})
    finish = meta.get("finish_reason")
    finish = finish.get("type") if isinstance(finish, dict) else finish
    raw = data["text"]
    turn = split_turn(raw)
    reasoning, content = turn if turn else ("", final_content(raw))
    return {"content": content, "reasoning": reasoning, "raw": raw, "turn_ok": turn is not None,
            "finish_reason": finish,
            "usage": {"prompt_tokens": meta.get("prompt_tokens", 0), "completion_tokens": meta.get("completion_tokens", 0)}}


def make_native_client(base_url: str, tokenizer_id: str, temperature: float, max_tokens: int, top_p: float,
                       reasoning_effort: str | None):
    """Policy sampling through SGLang's native API. Its OpenAI chat layer applies the model's reasoning parser (on
    by default for Inkling) and drops special tokens, so a turn cannot be split exactly there. Here the prompt is
    rendered exactly as the eval renders it (user turn only, the given reasoning effort) and sent as token ids."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_id)
    url = base_url.rstrip("/").removesuffix("/v1") + "/generate"

    def call(prompt: str, seed: int) -> dict:  # seed unused: the server's RNG varies the samples
        kwargs = {"reasoning_effort": reasoning_effort} if reasoning_effort else {}
        text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                       add_generation_prompt=True, **kwargs)
        ids = tok(text, add_special_tokens=False)["input_ids"]
        req = urlrequest.Request(url, data=json.dumps(native_body(ids, temperature, max_tokens, top_p)).encode(),
                                 headers={"Content-Type": "application/json"})
        for attempt in range(5):
            try:
                with urlrequest.urlopen(req, timeout=900) as resp:
                    return parse_native(json.loads(resp.read()))
            except Exception as e:
                if attempt == 4:
                    return {"error": f"{type(e).__name__}: {e}"}
                time.sleep(2 ** attempt * 3)
        return {"error": "unreachable"}

    return call


def completions_body(model: str, prompt_ids: list[int], temperature: float, max_tokens: int, top_p: float,
                     seed: int) -> dict:
    """vLLM's OpenAI /v1/completions request: the prompt as token ids rendered with the model's own chat template,
    special tokens kept in the output, so a reasoning parser on the server cannot strip the thinking."""
    return {"model": model, "prompt": prompt_ids, "temperature": temperature, "top_p": top_p,
            "max_tokens": max_tokens, "seed": seed, "skip_special_tokens": False}


def parse_completions(data: dict) -> dict:
    """The sampler's row fields from a /v1/completions response (whole turn, split by answer.split_turn)."""
    choice = data["choices"][0]
    raw = choice["text"]
    turn = split_turn(raw)
    reasoning, content = turn if turn else ("", final_content(raw))
    return {"content": content, "reasoning": reasoning, "raw": raw, "turn_ok": turn is not None,
            "finish_reason": choice.get("finish_reason"), "usage": data.get("usage", {})}


def add_guide(prompt: str, guide: str, marker: str) -> str:
    """The prompt with the guide placed just before the first occurrence of the marker (the instruction line)."""
    i = prompt.find(marker)
    if i < 0:
        raise ValueError(f"marker {marker!r} not in prompt")
    return prompt[:i] + guide.strip() + "\n\n" + prompt[i:]


def make_completions_client(base_url: str, model: str, tokenizer_id: str, temperature: float, max_tokens: int,
                            top_p: float, reasoning_effort: str | None):
    """Policy sampling through vLLM's /v1/completions with the prompt rendered here (user turn only, the given
    reasoning effort), as the eval renders it."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_id)
    url = base_url.rstrip("/") + "/completions"

    def call(prompt: str, seed: int) -> dict:
        kwargs = {"reasoning_effort": reasoning_effort} if reasoning_effort else {}
        text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                       add_generation_prompt=True, **kwargs)
        ids = tok(text, add_special_tokens=False)["input_ids"]
        body = completions_body(model, ids, temperature, max_tokens, top_p, seed)
        req = urlrequest.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        for attempt in range(5):
            try:
                with urlrequest.urlopen(req, timeout=900) as resp:
                    return parse_completions(json.loads(resp.read()))
            except Exception as e:
                if attempt == 4:
                    return {"error": f"{type(e).__name__}: {e}"}
                time.sleep(2 ** attempt * 3)
        return {"error": "unreachable"}

    return call


class Budget:
    """A spend cap across calls (and, through the ledger file, across runs). Thread-safe."""

    def __init__(self, price_in: float, price_out: float, cap: float, max_tokens: int, ledger: Path | None = None):
        self.pin, self.pout, self.cap, self.max_tokens, self.ledger = price_in / 1e6, price_out / 1e6, cap, max_tokens, ledger
        self.spent = json.loads(ledger.read_text())["spent_usd"] if ledger and ledger.exists() else 0.0
        self.reserved = 0.0
        self.skipped = 0
        self.lock = threading.Lock()

    def worst(self, prompt: str) -> float:
        return (len(prompt) / 2 + 200) * self.pin + self.max_tokens * self.pout  # 2 chars/token: a high estimate

    def reserve(self, prompt: str) -> float | None:
        w = self.worst(prompt)
        with self.lock:
            if self.spent + self.reserved + w > self.cap:
                self.skipped += 1
                return None
            self.reserved += w
            return w

    def book(self, w: float, usage: dict) -> float:
        cost = usage.get("prompt_tokens", 0) * self.pin + usage.get("completion_tokens", 0) * self.pout
        with self.lock:
            self.reserved -= w
            self.spent += cost
            if self.ledger:
                self.ledger.write_text(json.dumps({"spent_usd": self.spent, "cap_usd": self.cap}))
        return cost


def run(items: list[dict], out: Path, call, samples: int, workers: int, meta: dict,
        budget: Budget | None = None, seed_offset: int = 0, transform=None) -> dict:
    """transform, if given, changes the prompt that is sent (e.g. add_guide); scoring and the stored row refer to
    the item as it is."""
    done = done_keys(out)
    jobs = [(it, s) for it in items for s in range(samples) if (it["id"], s) not in done]
    lock = threading.Lock()
    stats = {"jobs": len(jobs), "ok": 0, "errors": 0, "strict": 0, "prompt_tokens": 0, "completion_tokens": 0}

    def work(job):
        it, s = job
        w = budget.reserve(it["prompt"]) if budget else None
        if budget and w is None:
            return
        sent = transform(it["prompt"]) if transform else it["prompt"]
        r = call(sent, s + seed_offset)  # a later round over the same items needs new seeds
        cost = budget.book(w, r.get("usage", {})) if budget else None
        with lock:
            if "error" in r:
                stats["errors"] += 1
                print("error", it["id"], s, r["error"][:200], file=sys.stderr)
                return
            sc = score(it, r["content"])
            row = {"item_id": it["id"], "sample": s, "benchmark": it["benchmark"], "split": it["split"],
                   "completion": r["content"], "reasoning": r["reasoning"], "finish_reason": r["finish_reason"],
                   "usage": r["usage"], **sc, **meta}
            if cost is not None:
                row["cost_usd"] = cost
            if "raw" in r:
                row.update(raw=r["raw"], turn_ok=r["turn_ok"])
            with out.open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            stats["ok"] += 1
            stats["strict"] += sc["strict"]
            stats["prompt_tokens"] += r["usage"].get("prompt_tokens", 0)
            stats["completion_tokens"] += r["usage"].get("completion_tokens", 0)
            if stats["ok"] % 20 == 0:
                print(json.dumps(stats), file=sys.stderr, flush=True)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(work, jobs))
    if budget:
        stats.update(spent_usd=round(budget.spent, 6), skipped_for_budget=budget.skipped)
    return stats


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--base_url", required=True)
    ap.add_argument("--api_key_env", required=True)
    ap.add_argument("--provider", required=True, help="name recorded in generated_with, e.g. nebius")
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max_tokens", type=int, default=4096)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--reasoning_effort", help="pass as chat_template_kwargs (local vLLM/llama.cpp only)")
    ap.add_argument("--api_reasoning_effort", help="send as the request's reasoning_effort field (Mistral: high)")
    ap.add_argument("--seed_field", default="seed", help="request field for the seed (Mistral: random_seed)")
    ap.add_argument("--seed_offset", type=int, default=0,
                    help="added to the sample index to form the seed; give a later round over the same items its own "
                         "range, or seeded providers repeat earlier answers word for word")
    ap.add_argument("--no_system", action="store_true",
                    help="send the user turn alone, as the eval and the GRPO rows do (policy sampling)")
    ap.add_argument("--raw", action="store_true",
                    help="vLLM serving Inkling 2: keep special tokens and store thinking and answer apart (policy)")
    ap.add_argument("--native", action="store_true",
                    help="SGLang's native /generate with the prompt rendered here as token ids; whole turns kept "
                         "(policy sampling; --base_url may end in /v1)")
    ap.add_argument("--completions", action="store_true",
                    help="vLLM's /v1/completions with the prompt rendered here as token ids; whole turns kept even "
                         "when the server runs a reasoning parser (policy sampling)")
    ap.add_argument("--guide", help="text file placed in the sent prompt before --guide_marker; rows keep the item's "
                                    "own prompt (context distillation)")
    ap.add_argument("--guide_marker", default="You are an SRE on call",
                    help="the guide goes just before this text")
    ap.add_argument("--tokenizer", default="thinkingmachines/Inkling-2-Mini",
                    help="--native/--completions: renders the prompt")
    ap.add_argument("--top_p", type=float, default=0.95, help="--native: nucleus sampling (the eval's 0.95)")
    ap.add_argument("--price_in", type=float, help="USD per million prompt tokens (with --budget_usd)")
    ap.add_argument("--price_out", type=float, help="USD per million completion tokens (with --budget_usd)")
    ap.add_argument("--budget_usd", type=float, help="hard cap on spend; with --ledger, across runs")
    ap.add_argument("--ledger", help="JSON file holding the spend shared by runs under one cap")
    args = ap.parse_args(argv)
    budget = None
    if args.budget_usd is not None:
        if args.price_in is None or args.price_out is None:
            raise SystemExit("--budget_usd needs --price_in and --price_out")
        budget = Budget(args.price_in, args.price_out, args.budget_usd, args.max_tokens,
                        Path(args.ledger) if args.ledger else None)

    # --api_key_env none: a local server (vLLM serving the policy for stage-2 sampling) that needs no key.
    key = "" if args.api_key_env.lower() == "none" else os.environ.get(args.api_key_env)
    if key is None or (not key and args.api_key_env.lower() != "none"):
        raise SystemExit(f"set {args.api_key_env}")
    with open(args.items, encoding="utf-8") as f:
        items = [json.loads(l) for l in f if l.strip()][: args.limit]
    if any(it["split"] != "train" for it in items):
        raise SystemExit("teacher data is generated for train items only")
    transform = None
    meta_guide = {}
    if args.guide:
        guide = Path(args.guide).read_text(encoding="utf-8")
        for it in items:
            add_guide(it["prompt"], guide, args.guide_marker)  # fail before any call if a prompt lacks the marker
        transform = lambda p: add_guide(p, guide, args.guide_marker)  # noqa: E731
        meta_guide = {"guide": Path(args.guide).name}
    if args.completions:
        call = make_completions_client(args.base_url, args.model, args.tokenizer, args.temperature, args.max_tokens,
                                       args.top_p, args.reasoning_effort)
    elif args.native:
        call = make_native_client(args.base_url, args.tokenizer, args.temperature, args.max_tokens, args.top_p,
                                  args.reasoning_effort)
    else:
        call = make_client(args.base_url, key, args.model, args.temperature, args.max_tokens, args.reasoning_effort,
                           system=not args.no_system, raw=args.raw, api_reasoning_effort=args.api_reasoning_effort,
                           seed_field=args.seed_field)
    meta = {"provider": args.provider, "model": args.model, "temperature": args.temperature, **meta_guide}
    stats = run(items, Path(args.out), call, args.samples, args.workers, meta, budget, args.seed_offset, transform)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
