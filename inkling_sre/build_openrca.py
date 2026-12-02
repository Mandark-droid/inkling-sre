"""Build the OpenRCA prompt items for every split in the frozen split file.

Usage: python -m inkling_sre.build_openrca <OpenRCA data dir> <split json> <out dir>
Writes <out dir>/openrca_<split>.jsonl for train, eval_in_dist and eval_heldout_system. Telemetry is read one day at
a time (a Telecom trace file is ~1 GB), so queries are grouped by dataset and day.
"""

import json
import sys
from pathlib import Path

import pandas as pd

from inkling_sre.adapters.openrca import (BASELINE_S, build_item, load_logs, load_metrics, load_traces,
                                          parse_window)

SPLITS = ("train", "eval_in_dist", "eval_heldout_system")


def main(argv: list[str]) -> None:
    root, split_file, out = Path(argv[0]), Path(argv[1]), Path(argv[2])
    out.mkdir(parents=True, exist_ok=True)
    splits = json.loads(split_file.read_text())
    wanted = {key: split for split in SPLITS for key in splits[split]}
    jobs: dict[str, list[tuple[str, int]]] = {}
    for key in wanted:
        dataset, row = key.rsplit("/", 1)
        jobs.setdefault(dataset, []).append((key, int(row)))
    items: dict[str, dict] = {}
    for dataset, entries in sorted(jobs.items()):
        queries = pd.read_csv(root / dataset / "query.csv")
        by_day: dict[str, list[tuple[str, int]]] = {}
        for key, row in entries:
            day = parse_window(queries.loc[row, "instruction"])[0].strftime("%Y_%m_%d")
            by_day.setdefault(day, []).append((key, row))
        for day, rows in sorted(by_day.items()):
            d = root / dataset / "telemetry" / day
            spans = []
            for _, row in rows:
                start, end = parse_window(queries.loc[row, "instruction"])
                spans.append((start.timestamp() - BASELINE_S, end.timestamp()))
            data = {"metrics": load_metrics(d), "traces": load_traces(d), "logs": load_logs(d, spans)}
            for key, row in rows:
                items[key] = build_item(dataset, row, queries.loc[row].to_dict(), data, wanted[key])
            print(dataset, day, len(rows), flush=True)
    for split in SPLITS:
        path = out / f"openrca_{split}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as f:
            for key in splits[split]:
                f.write(json.dumps(items[key], ensure_ascii=False) + "\n")
        print(path, len(splits[split]))


if __name__ == "__main__":
    main(sys.argv[1:])
