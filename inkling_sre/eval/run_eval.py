"""Score a model on the frozen eval items. One command, run on the base model and on ours, 3 seeds.

    python -m inkling_sre.eval.run_eval --data <jsonl or dir> --model <hub id or path> [--adapter <path>]
        [--backend transformers|openai] [--seed 0] [--out results.json]

- `transformers` (default): generates inside the Halo image with no server and no token.
- `openai`: any OpenAI-compatible server (vLLM, llama.cpp) at --base_url; used for development.

Prints and writes one JSON report: per (benchmark, split) the mean score, strict accuracy (score == 1.0), the
rate of well-formed answer blocks and the rate of generations cut off by the token budget, plus the headline: strict
accuracy over all items. Each row keeps the raw completion, how it ended and its token count, so a scorer change can
be re-applied to saved completions without generating again (`--rescore`).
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
            "truncated": sum(bool(r.get("truncated")) for r in rs) / n,
        }
    allr = results
    report["headline_strict"] = sum(r["strict"] for r in allr) / len(allr)
    report["n_items"] = len(allr)
    return report


def _as_generation(g) -> dict:
    """Backends return {"completion", "truncated", "completion_tokens"}; a bare string (tests) is a completion."""
    return {"completion": g, "truncated": None, "completion_tokens": None} if isinstance(g, str) else g


def evaluate(items: list[dict], generate) -> tuple[dict, list[dict]]:
    gens = [_as_generation(g) for g in generate([it["prompt"] for it in items])]
    rows = [{"id": it["id"], **g, **score(it, g["completion"])} for it, g in zip(items, gens)]
    return aggregate(items, rows), rows


def rescore(items: list[dict], rows: list[dict]) -> tuple[dict, list[dict]]:
    """Apply the current scorer to saved completions (same item order)."""
    by_id = {it["id"]: it for it in items}
    rows = [{**r, **score(by_id[r["id"]], r["completion"])} for r in rows]
    return aggregate([by_id[r["id"]] for r in rows], rows), rows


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
            "chat_template_kwargs": params.get("chat_template_kwargs") or {"reasoning_effort": params["reasoning_effort"]},
        }
        req = urlrequest.Request(base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
        for attempt in range(3):
            try:
                with urlrequest.urlopen(req, timeout=1800) as resp:
                    data = json.loads(resp.read())
                choice = data["choices"][0]
                return {  # servers return the final text apart from the reasoning
                    "completion": choice["message"].get("content") or "",
                    "truncated": choice.get("finish_reason") == "length",
                    "completion_tokens": data.get("usage", {}).get("completion_tokens"),
                }
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(5)
        return {"completion": "", "truncated": None, "completion_tokens": None}

    def generate(prompts: list[str]) -> list[dict]:
        with ThreadPoolExecutor(workers) as pool:
            return list(pool.map(one, prompts))

    return generate


def length_batches(lengths: list[int], batch_size: int, max_prefill: float) -> list[list[int]]:
    """Indices grouped longest prompt first (an out-of-memory batch fails in the first minutes, not the last); a
    batch grows while it has fewer than batch_size prompts and (prompts x its longest prompt^2) stays within
    max_prefill. Eager attention holds a full prompt x prompt matrix per sequence and head during prefill, so long
    prompts go in small batches and short ones in full ones."""
    order = sorted(range(len(lengths)), key=lambda i: (-lengths[i], i))
    batches: list[list[int]] = []
    for i in order:
        b = batches[-1] if batches else None
        if b and len(b) < batch_size and (len(b) + 1) * lengths[b[0]] ** 2 <= max_prefill:
            b.append(i)
        else:
            batches.append([i])
    return batches


def transformers_generator(model_id: str, adapter: str | None, seed: int, params: dict, batch_size: int = 8,
                           max_prefill: float = 2e8, partial: str | None = None):
    """Left-padded batches. With `partial`, every finished batch is written there at once (index -> result), so a job
    stopped by its timeout keeps what it generated. Whether Inkling's looped architecture gives the same greedy output batched as alone is
    checked on the GPU by the smoke step (--batch_size 1 vs 8 at --temperature 0), not assumed."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto")
    except ValueError:
        # Inkling-2 checkpoints are multimodal composites (Inkling2LoopForConditionalGeneration for Mini), which the
        # causal-LM auto class does not map; the image-text-to-text class loads them and generates from text alone
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto")
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
        # lora_B starts at zero, so an adapter whose weights did not load leaves the base model unchanged: refuse
        b = [p for n, p in model.named_parameters() if "lora_B" in n]
        if not b or any(float(p.detach().abs().max()) == 0 for p in b):
            raise SystemExit(f"adapter {adapter}: {len(b)} lora_B tensors, some all zero (weights not loaded)")
        print(f"adapter loaded: {len(b)} lora_B tensors, all non-zero", file=sys.stderr, flush=True)
    model.eval()

    eos = tok.convert_tokens_to_ids(tok.eos_token)

    def generate(prompts: list[str]) -> list[dict]:
        torch.manual_seed(seed)
        chats = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True,
                                         reasoning_effort=params["reasoning_effort"]) for p in prompts]
        lengths = [len(tok(c, add_special_tokens=False)["input_ids"]) for c in chats]
        results: dict[int, dict] = {}
        for idx in length_batches(lengths, batch_size, max_prefill):
            enc = tok([chats[i] for i in idx], return_tensors="pt", padding=True).to(model.device)
            sample = params["temperature"] > 0
            with torch.no_grad():
                gen = model.generate(**enc, do_sample=sample, temperature=params["temperature"] if sample else None,
                                     top_p=params["top_p"] if sample else None,
                                     max_new_tokens=params["max_new_tokens"], pad_token_id=tok.pad_token_id)
            new = gen[:, enc["input_ids"].shape[1]:]
            for i, row in zip(idx, new.tolist()):
                ended = eos in row
                n = row.index(eos) + 1 if ended else len(row)
                # Keep special tokens (the scorer splits Inkling's thinking from its final text on them), but not the
                # batch padding after the end of sampling
                results[i] = {"completion": tok.decode(row[:n], skip_special_tokens=False), "truncated": not ended,
                              "completion_tokens": n}
            if partial:
                Path(partial).write_text(json.dumps({str(k): v for k, v in results.items()}), encoding="utf-8")
            print(f"generated {len(results)}/{len(prompts)} (batch {len(idx)}, prompt <= {lengths[idx[0]]} tokens)",
                  file=sys.stderr, flush=True)
        return [results[i] for i in range(len(prompts))]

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
    ap.add_argument("--ids", help="file with one item id per line: score only those items (a fixed subset)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="eval_results.json")
    ap.add_argument("--batch_size", type=int, default=8, help="transformers backend: most prompts per batch")
    ap.add_argument("--max_prefill", type=float, default=2e8,
                    help="transformers backend: cap on prompts x longest prompt^2 (tokens) per batch, against OOM")
    ap.add_argument("--chat_template_kwargs", type=json.loads,
                    help="openai backend: JSON for the server's chat template in place of {\"reasoning_effort\": ...}, e.g. '{\"enable_thinking\": true}' for templates with that switch")
    ap.add_argument("--rescore", help="saved results JSON: re-apply the current scorer to its completions, no generation")
    for k, v in DEFAULTS.items():
        ap.add_argument(f"--{k}", type=type(v), default=v)
    args = ap.parse_args(argv)

    items = load_items(args.data)
    if args.ids:
        keep = set(Path(args.ids).read_text(encoding="utf-8").split())
        items = [it for it in items if it["id"] in keep]
        if len(items) != len(keep):
            raise SystemExit(f"{len(keep) - len(items)} ids in {args.ids} are not in the eval data")
    items = items[: args.limit]
    params = {k: getattr(args, k) for k in DEFAULTS}
    if args.chat_template_kwargs is not None:
        params["chat_template_kwargs"] = args.chat_template_kwargs
    if args.rescore:
        saved = json.loads(Path(args.rescore).read_text(encoding="utf-8"))
        report, rows = rescore(items, saved["rows"])
        report.update({k: saved["report"].get(k) for k in ("model", "adapter", "seed", "backend", "params")})
        report["rescored_from"] = args.rescore
    else:
        if args.backend == "openai":
            gen = openai_generator(args.base_url, args.model, args.seed, params, args.workers)
        else:
            gen = transformers_generator(args.model, args.adapter, args.seed, params, args.batch_size, args.max_prefill,
                                         partial=args.out + ".partial.json")
        t = time.time()
        report, rows = evaluate(items, gen)
        report.update({"model": args.model, "adapter": args.adapter, "seed": args.seed, "backend": args.backend,
                       "params": params, "batch_size": args.batch_size, "max_prefill": args.max_prefill, "minutes": round((time.time() - t) / 60, 1)})
    Path(args.out).write_text(json.dumps({"report": report, "rows": rows}, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    return report


if __name__ == "__main__":
    main()
