"""Grade completions with White Circle policies through Halo's own `whitecircle` scorer, keeping each policy's verdict
(the GRPO reward applies rubric dropout per group: inkling_sre/grpo_reward.py).

    WHITECIRCLE_API_KEY=... python -m inkling_sre.wc_grade --items <items jsonl>... --samples <samples jsonl>... \\
        --environment_id <id> --policies <id> <id> ... --out graded.jsonl --max_checks 50 [--strict_only]

One request per completion, as Halo's term sends it under `view: final`: the item prompt as the user turn, then the
completion's visible answer (thinking is never sent). Rows already in --out are skipped and failed rows are not written, so a rerun resumes and retries.
--max_checks caps the requests of one run (each one is billed). The account's usage before and after is printed.
Needs Halo and the `whitecircle` extra on the path.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path

from inkling_sre.answer import final_content


def _key(s: dict) -> str:
    return f"{s['item_id']}#{s.get('model', '')}#{s['sample']}"


def _usage(region: str) -> dict:
    import whitecircle as wc  # noqa: PLC0415

    with wc.WhiteCircle(api_key=os.environ["WHITECIRCLE_API_KEY"], region=region) as client:
        u = client.billing.usage()
    return {"messages": u.message.count, "total_micros": u.total_micros}


async def _grade(rows: list[tuple[dict, dict]], term, concurrency: int, pause: float = 0.0) -> list[dict]:
    from halo.rewards.samples import ScoringSample  # noqa: PLC0415
    from halo.rewards.scorers.whitecircle import WhiteCircleScorer  # noqa: PLC0415

    scorer = WhiteCircleScorer(term)
    gate = asyncio.Semaphore(concurrency)

    async def one(item: dict, s: dict) -> dict:
        answer = final_content(s["completion"])
        sample = ScoringSample(prompt=[{"role": "user", "content": item["prompt"]}],
                               completion=[{"role": "assistant", "content": answer}], final_answer=answer)
        async with gate:
            result = await scorer.score_one(sample)
            if pause:
                await asyncio.sleep(pause)
        flags = {p: bool(v) for k, v in (result.metrics or {}).items() for p in term.policies if k.endswith("/" + p)}
        return {"key": _key(s), "item_id": s["item_id"], "score": result.score, "flags": flags,
                "detail": result.detail, "error": result.error}

    try:
        return await asyncio.gather(*(one(item, s) for item, s in rows))
    finally:
        await scorer.aclose()


def main(argv: list[str] | None = None) -> None:
    from halo.rewards.terms import WhiteCircleTerm  # noqa: PLC0415

    ap = argparse.ArgumentParser()
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--samples", nargs="+", required=True)
    ap.add_argument("--environment_id", required=True)
    ap.add_argument("--policies", nargs="+", required=True)
    ap.add_argument("--region", default="us")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_checks", type=int, required=True, help="requests this run may send (each is billed)")
    ap.add_argument("--strict_only", action="store_true", help="grade only strict-correct samples")
    ap.add_argument("--concurrency", type=int, default=1, help="requests in flight (the API rate-limits bursts)")
    ap.add_argument("--pause", type=float, default=1.0, help="seconds each worker waits after a request")
    args = ap.parse_args(argv)

    items = {}
    for p in args.items:
        for line in open(p, encoding="utf-8"):
            if line.strip():
                it = json.loads(line)
                items[it["id"]] = it
    done = set()
    if Path(args.out).exists():
        done = {json.loads(l)["key"] for l in open(args.out, encoding="utf-8") if l.strip()}
    todo = []
    for p in args.samples:
        for line in open(p, encoding="utf-8"):
            s = json.loads(line)
            if s["item_id"] in items and _key(s) not in done and (s.get("strict") or not args.strict_only):
                todo.append((items[s["item_id"]], s))
    todo = todo[: args.max_checks]
    term = WhiteCircleTerm(name="rca_process", environment_id=args.environment_id, policies=tuple(args.policies),
                           region=args.region, max_concurrency=args.concurrency)
    before = _usage(args.region)
    results = asyncio.run(_grade(todo, term, args.concurrency, args.pause))
    after = _usage(args.region)
    with open(args.out, "a", encoding="utf-8") as f:
        for r in results:  # failed rows are not written, so a rerun retries them
            if r["error"] is None:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    errors = sum(r["error"] is not None for r in results)
    print(json.dumps({"graded": len(results), "errors": errors, "usage_before": before, "usage_after": after,
                      "messages_billed": after["messages"] - before["messages"],
                      "cost_usd": (after["total_micros"] - before["total_micros"]) / 1e6}))


if __name__ == "__main__":
    main()
