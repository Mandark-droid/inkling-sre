"""Build Cloud-OpsBench Online Boutique training items (see inkling_sre/adapters/cloudopsbench.py).

    python -m inkling_sre.build_cloudopsbench --root <snapshot of LLM4Ops/Cloud-OpsBench> --out cloudopsbench_train.jsonl

Download only what is read (~1.8 GB):
    snapshot_download("LLM4Ops/Cloud-OpsBench", repo_type="dataset", allow_patterns=["index.jsonl", "release.json",
        "LICENSE", "benchmark/boutique/*/*/metadata.json", "benchmark/boutique/*/*/raw_data/*"])
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from inkling_sre.adapters import cloudopsbench as cob


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--system", default="boutique")
    args = ap.parse_args(argv)

    root = Path(args.root)
    index = [json.loads(l) for l in (root / "index.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    index = sorted((r for r in index if r["system"] == args.system), key=lambda r: r["case_key"])
    faults = sorted({r["root_cause"] for r in index})
    cases = {r["case_key"]: cob.load_case(root / Path(r["metadata_path"]).parent) for r in index}
    baseline = cob.build_baseline([c["states"] for c in cases.values()])

    items, gold_added = [], 0
    for r in index:
        item = cob.build_item(r["case_key"], cases[r["case_key"]], baseline, faults)
        items.append(item)
    with open(args.out, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    lengths = sorted(len(i["prompt"]) for i in items)
    print(json.dumps({"items": len(items), "faults": len(faults),
                      "prompt_chars_median": lengths[len(lengths) // 2], "p90": lengths[int(len(lengths) * 0.9)],
                      "max": lengths[-1], "truncated": sum("(digest truncated)" in i["prompt"] for i in items),
                      "difficulty": Counter(i["difficulty"] for i in items)}))


if __name__ == "__main__":
    main()
