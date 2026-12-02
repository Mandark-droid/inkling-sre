"""Check that no eval item appears in the training data, by id or as near-duplicate text.

    python -m inkling_sre.dedupe --eval <eval jsonl or dir>... --train <train jsonl>... [--threshold 0.6]

Text of a row is its `prompt`, or the user turns of its `messages`. Similarity is Jaccard over word 8-gram
shingles. Exits non-zero, listing offenders, if any eval id is in train or any pair is at or above the threshold.
Run before every upload of training data.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

K = 8


def rows(paths: list[str]) -> list[dict]:
    out = []
    for p in map(Path, paths):
        for f in sorted(p.glob("*.jsonl")) if p.is_dir() else [p]:
            with f.open(encoding="utf-8") as fh:
                out += [json.loads(l) for l in fh if l.strip()]
    return out


def text_of(row: dict) -> str:
    if "prompt" in row:
        return row["prompt"]
    return "\n".join(m["content"] for m in row.get("messages", []) if m["role"] == "user")


def shingles(text: str) -> set[int]:
    words = re.findall(r"\w+", text.lower())
    return {hash(" ".join(words[i:i + K])) for i in range(max(len(words) - K + 1, 1))}


def check(eval_rows: list[dict], train_rows: list[dict], threshold: float) -> list[str]:
    problems = []
    train_ids = {r.get("id") or r.get("item_id") for r in train_rows}
    for r in eval_rows:
        if r["id"] in train_ids:
            problems.append(f"eval id {r['id']} is in train")
    index: dict[int, set[int]] = {}
    train_sh = []
    for j, r in enumerate(train_rows):
        sh = shingles(text_of(r))
        train_sh.append(sh)
        for h in sh:
            index.setdefault(h, set()).add(j)
    for r in eval_rows:
        sh = shingles(text_of(r))
        counts: dict[int, int] = {}
        for h in sh:
            for j in index.get(h, ()):
                counts[j] = counts.get(j, 0) + 1
        for j, inter in counts.items():
            jac = inter / (len(sh) + len(train_sh[j]) - inter)
            if jac >= threshold:
                tid = train_rows[j].get("id") or train_rows[j].get("item_id")
                problems.append(f"eval {r['id']} ~ train {tid}: jaccard {jac:.2f}")
    return problems


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", nargs="+", required=True)
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--threshold", type=float, default=0.6)
    args = ap.parse_args(argv)
    ev, tr = rows(args.eval), rows(args.train)
    problems = check(ev, tr, args.threshold)
    print(f"eval {len(ev)} rows, train {len(tr)} rows, problems {len(problems)}")
    for p in problems[:50]:
        print(" ", p)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
