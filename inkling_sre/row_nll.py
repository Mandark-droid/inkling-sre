"""Per-row likelihood of SFT rows under a served model, with and without a prompt guide.

    python -m inkling_sre.row_nll --rows <sft jsonl> --base_url <vLLM /v1 URL> --model <served name> --out <jsonl>
        [--guide <guide txt> --guide_marker "You are an SRE on call"] [--workers 16]

For each row the whole conversation is rendered with the model's chat template and sent to vLLM's /v1/completions
with max_tokens 1 and prompt_logprobs 0; the mean negative log-likelihood of the assistant turn's tokens (thinking,
answer and end tokens) is recorded. With --guide the same is done with the guide added to the user turn, and
`gap` = nll(plain) - nll(guided): rows whose text only makes sense with the guide in view have a large gap. Drop the
rows with the largest gaps and read a sample of them by hand before training.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib import request as urlrequest

from inkling_sre.gen_teacher import add_guide


def assistant_span(tok, messages: list[dict], effort: str | None) -> tuple[list[int], int]:
    """Token ids of the whole conversation and the index where the assistant turn starts."""
    kw = {"reasoning_effort": effort} if effort else {}
    head = tok.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True, **kw)
    full = tok.apply_chat_template(messages, tokenize=False, **kw)
    if not full.startswith(head):
        raise ValueError("chat template does not extend the prompt")
    ids_head = tok(head, add_special_tokens=False)["input_ids"]
    ids = tok(full, add_special_tokens=False)["input_ids"]
    return ids, len(ids_head)


def mean_nll(prompt_logprobs: list, start: int, ids: list[int]) -> float:
    """Mean NLL of ids[start:] from vLLM's prompt_logprobs (one dict per position, the first None)."""
    vals = []
    for i in range(start, len(ids)):
        d = prompt_logprobs[i]
        e = d.get(str(ids[i])) if isinstance(d, dict) else None
        if e is None:
            raise ValueError(f"no logprob for position {i}")
        vals.append(-(e["logprob"] if isinstance(e, dict) else e))
    return sum(vals) / len(vals)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--base_url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--guide")
    ap.add_argument("--guide_marker", default="You are an SRE on call")
    ap.add_argument("--tokenizer", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args(argv)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    guide = Path(a.guide).read_text(encoding="utf-8") if a.guide else None
    rows = [json.loads(l) for l in open(a.rows, encoding="utf-8") if l.strip()]
    url = a.base_url.rstrip("/") + "/completions"

    def nll(messages, effort):
        ids, start = assistant_span(tok, messages, effort)
        body = {"model": a.model, "prompt": ids, "max_tokens": 1, "prompt_logprobs": 0, "temperature": 0}
        req = urlrequest.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        for attempt in range(4):
            try:
                with urlrequest.urlopen(req, timeout=600) as resp:
                    data = json.loads(resp.read())
                return mean_nll(data["choices"][0]["prompt_logprobs"], start, ids), len(ids) - start
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(3 * 2 ** attempt)

    def work(r):
        out = {"item_id": r.get("item_id"), "source": r.get("source")}
        out["nll"], out["tokens"] = nll(r["messages"], r.get("reasoning_effort"))
        if guide:
            m = [dict(x) for x in r["messages"]]
            m[0]["content"] = add_guide(m[0]["content"], guide, a.guide_marker)
            out["nll_guided"], _ = nll(m, r.get("reasoning_effort"))
            out["gap"] = out["nll"] - out["nll_guided"]
        return out

    with ThreadPoolExecutor(a.workers) as pool, open(a.out, "w", encoding="utf-8", newline="\n") as f:
        for o in pool.map(work, rows):
            f.write(json.dumps(o) + "\n")


if __name__ == "__main__":
    main()
