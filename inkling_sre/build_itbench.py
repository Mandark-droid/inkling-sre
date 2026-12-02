"""Filter ITBench-derived SFT rows for the public training set.

Rule (recorded in every output row and in the summary): keep a row only if
  1. its `license` column is exactly "apache-2.0" (rows without a per-row licence are dropped), and
  2. its `task_type` is an SRE root-cause task: fault_symptoms, fault_classification, fault_remediation,
     blast_radius (FinOps and compliance tasks are off-topic for this model).
Only the `augmented` and `taxonomy` configs carry SRE rows with a per-row Apache licence.

Usage: python -m inkling_sre.build_itbench <dir with augmented.parquet and taxonomy.parquet> <out.jsonl>
"""

import json
import sys
from pathlib import Path

import pandas as pd

CONFIGS = ("augmented", "taxonomy")
LICENSE = "apache-2.0"
SRE_TASKS = ("fault_symptoms", "fault_classification", "fault_remediation", "blast_radius")


def select(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[(frame["license"] == LICENSE) & frame["task_type"].isin(SRE_TASKS)]


def main(argv: list[str]) -> None:
    src, out = Path(argv[0]), Path(argv[1])
    kept, summary = 0, {}
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for config in CONFIGS:
            frame = pd.read_parquet(src / f"{config}.parquet")
            rows = select(frame)
            summary[config] = {"total": len(frame), "kept": len(rows)}
            for r in rows.to_dict("records"):
                f.write(json.dumps({
                    "id": f"itbench-{config}-{kept}",
                    "messages": [{"role": m["role"], "content": m["content"]} for m in r["messages"]],
                    "task_type": r["task_type"],
                    "source": r["source"],
                    "generator": r.get("generator") or None,
                    "license": r["license"],
                    "filter": "license == apache-2.0 and task_type in " + ",".join(SRE_TASKS),
                }, ensure_ascii=False) + "\n")
                kept += 1
    print(json.dumps(summary), "kept", kept)


if __name__ == "__main__":
    main(sys.argv[1:])
