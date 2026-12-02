"""Score a model on the frozen eval items. One command, run on the base model and on ours, 3 seeds.

    python -m inkling_sre.eval.run_eval --data <jsonl or dir> --model <hub id or path> [--adapter <path>]
        [--backend transformers|openai] [--seed 0] [--out results.json]

- `transformers` (default): generates inside the Halo image with no server and no token.
- `openai`: any OpenAI-compatible server (vLLM, llama.cpp) at --base_url; used for development.

Prints and writes one JSON report: per (benchmark, split) the mean score, strict accuracy (score == 1.0) and the
rate of well-formed answer blocks, plus the headline: strict accuracy over all items.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib import request as urlrequest

from inkling_sre.reward import score

DEFAULTS = {"temperature": 0.6, "top_p": 0.95, "max_new_tokens": 4096, "reasoning_effort": "low"}


def load_items(paths: list[str]) -> list[dict]:
    files: list[Path] = []
    for p in map(Path, paths):
        files += sorted(p.glob("*.jsonl")) if p.is_dir() else [p]
    items = []
    for f in files:
        with f.open(encoding="utf-8") as fh:
            items += [json.loads(line) for line in fh if line.strip()]
    if not items:
        raise SystemExit(f"no eval items found in {paths}")
    return items


def aggregate(items: list[dict], results: list[dict]) -> dict:
    groups: dict[str, list[dict]] = {}
    for item, r in zip(items, results):
        groups.setdefault(f"{item['benchmark']}/{item['split']}", []).append(r)
    report = {}
    for key, rs in sorted(groups.items()):
        n = len(rs)
        report[key] = {
            "n": n,
            "mean_score": sum(r["score"] for r in rs) / n,
            "strict": sum(r["strict"] for r in rs) / n,
            "format_ok": sum(r["format_ok"] for r in rs) / n,
        }
    allr = results
    report["headline_strict"] = sum(r["strict"] for r in allr) / len(allr)
    report["n_items"] = len(allr)
    return report


def evaluate(items: list[dict], generate) -> tuple[dict, list[dict]]:
    completions = generate([it["prompt"] for it in items])
    results = [score(it, c) for it, c in zip(items, completions)]
    rows = [{"id": it["id"], "completion": c, **r} for it, c, r in zip(items, completions, results)]
    return aggregate(items, results), rows


# ---------- backends ----------


def openai_generator(base_url: str, model: str, seed: int, params: dict, workers: int = 4):
    def one(prompt: str) -> str:
        body = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": params["temperature"],
            "top_p": params["top_p"],
            "max_tokens": params["max_new_tokens"],
            "seed": seed,
            "chat_template_kwargs": {"reasoning_effort": params["reasoning_effort"]},
        }
        req = urlrequest.Request(base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
        for attempt in range(3):
            try:
                with urlrequest.urlopen(req, timeout=1800) as resp:
                    msg = json.loads(resp.read())["choices"][0]["message"]
                return msg.get("content") or ""  # servers return the final text apart from the reasoning
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(5)
        return ""

    def generate(prompts: list[str]) -> list[str]:
        with ThreadPoolExecutor(workers) as pool:
            return list(pool.map(one, prompts))

    return generate


def transformers_generator(model_id: str, adapter: str | None, seed: int, params: dict, batch_size: int = 8):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()

    def generate(prompts: list[str]) -> list[str]:
        torch.manual_seed(seed)
        out = []
        for i in range(0, len(prompts), batch_size):
            texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                             add_generation_prompt=True,
                                             reasoning_effort=params["reasoning_effort"])
                     for p in prompts[i:i + batch_size]]
            enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
            with torch.no_grad():
                gen = model.generate(**enc, do_sample=True, temperature=params["temperature"], top_p=params["top_p"],
                                     max_new_tokens=params["max_new_tokens"], pad_token_id=tok.pad_token_id)
            # Keep special tokens: the scorer splits Inkling's thinking from its final text on them.
            out += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=False)
            print(f"generated {len(out)}/{len(prompts)}", file=sys.stderr, flush=True)
        return out

    return generate


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--backend", choices=("transformers", "openai"), default="transformers")
    ap.add_argument("--base_url", default="http://localhost:8080/v1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, help="score only the first N items (smoke tests)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="eval_results.json")
    for k, v in DEFAULTS.items():
        ap.add_argument(f"--{k}", type=type(v), default=v)
    args = ap.parse_args(argv)

    items = load_items(args.data)[: args.limit]
    params = {k: getattr(args, k) for k in DEFAULTS}
    if args.backend == "openai":
        gen = openai_generator(args.base_url, args.model, args.seed, params, args.workers)
    else:
        gen = transformers_generator(args.model, args.adapter, args.seed, params)
    t = time.time()
    report, rows = evaluate(items, gen)
    report.update({"model": args.model, "adapter": args.adapter, "seed": args.seed, "backend": args.backend,
                   "params": params, "minutes": round((time.time() - t) / 60, 1)})
    Path(args.out).write_text(json.dumps({"report": report, "rows": rows}, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    return report


if __name__ == "__main__":
    main()
