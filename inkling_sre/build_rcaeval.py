"""Build the RCAEval prompt items for every split in the frozen split file.

Usage: python -m inkling_sre.build_rcaeval <RCAEval dir> <split json> <out dir>
Writes <out dir>/rcaeval_<split>.jsonl for train, eval_in_dist and eval_heldout_system.
"""

import json
import sys
from pathlib import Path

import pandas as pd

from inkling_sre.adapters.rcaeval import build_item

SPLITS = ("train", "eval_in_dist", "eval_heldout_system")


def main(argv: list[str]) -> None:
    root, split_file, out = Path(argv[0]), Path(argv[1]), Path(argv[2])
    out.mkdir(parents=True, exist_ok=True)
    index = pd.read_parquet(root / "cases.parquet").set_index("case", drop=False)
    splits = json.loads(split_file.read_text())
    for split in SPLITS:
        path = out / f"rcaeval_{split}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as f:
            for case in splits[split]:
                item = build_item(root / case, index.loc[case].to_dict(), split)
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(path, len(splits[split]))


if __name__ == "__main__":
    main(sys.argv[1:])
