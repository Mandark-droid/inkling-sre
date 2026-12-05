"""Paired comparison of two models on the same eval items (run_eval.py result files, one per seed).

    python -m inkling_sre.eval.compare --ours ours_seed0.json ours_seed1.json ours_seed2.json \
        --base base_seed0.json base_seed1.json base_seed2.json [--resamples 10000]

Per item, strict is averaged over that model's seeds; the difference (ours - base) is averaged over items (the
headline difference, in points), and its 95% interval comes from resampling items with replacement (paired: both models
keep the same resampled items), which covers item sampling as well as seed noise. Also per benchmark: the
difference and each model's truncation rate (answers cut by the token budget).
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict


def per_item(paths: list[str]) -> tuple[dict[str, float], dict[str, float], dict[str, str]]:
    """item -> mean strict over the files, item -> truncation rate, item -> benchmark (from its report key)."""
    strict, trunc = defaultdict(list), defaultdict(list)
    for p in paths:
        with open(p, encoding="utf-8") as f:
            rows = json.load(f)["rows"]
        for r in rows:
            strict[r["id"]].append(float(r["strict"]))
            trunc[r["id"]].append(float(r["truncated"]))
    n = {len(v) for v in strict.values()}
    if len(n) != 1:
        raise SystemExit(f"items scored a different number of times across {paths}")
    bench = {i: i.split("-")[0] for i in strict}
    return ({i: sum(v) / len(v) for i, v in strict.items()}, {i: sum(v) / len(v) for i, v in trunc.items()}, bench)


def compare(ours: list[str], base: list[str], resamples: int = 10000, seed: int = 0) -> dict:
    o, ot, bench = per_item(ours)
    b, bt, _ = per_item(base)
    if set(o) != set(b):
        raise SystemExit(f"different items: {len(set(o) ^ set(b))} not in both")
    ids = sorted(o)
    d = [o[i] - b[i] for i in ids]
    mean = sum(d) / len(d)
    rng = random.Random(seed)
    boots = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(resamples))
    lo, hi = boots[int(0.025 * resamples)], boots[int(0.975 * resamples) - 1]
    out = {"items": len(ids), "seeds_ours": len(ours), "seeds_base": len(base),
           "ours": sum(o.values()) / len(o), "base": sum(b.values()) / len(b),
           "diff_points": 100 * mean, "ci95_points": [100 * lo, 100 * hi],
           "truncated_ours": sum(ot.values()) / len(ot), "truncated_base": sum(bt.values()) / len(bt),
           "by_benchmark": {}}
    for bm in sorted(set(bench.values())):
        sel = [i for i in ids if bench[i] == bm]
        out["by_benchmark"][bm] = {
            "items": len(sel), "ours": sum(o[i] for i in sel) / len(sel), "base": sum(b[i] for i in sel) / len(sel),
            "diff_points": 100 * sum(o[i] - b[i] for i in sel) / len(sel),
            "truncated_ours": sum(ot[i] for i in sel) / len(sel), "truncated_base": sum(bt[i] for i in sel) / len(sel)}
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ours", nargs="+", required=True)
    ap.add_argument("--base", nargs="+", required=True)
    ap.add_argument("--resamples", type=int, default=10000)
    args = ap.parse_args(argv)
    print(json.dumps(compare(args.ours, args.base, args.resamples), indent=1))


if __name__ == "__main__":
    main()
