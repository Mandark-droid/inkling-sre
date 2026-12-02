"""Frozen train/eval splits. Run once; the output is committed and never regenerated after training starts.

RCAEval:
- Train Ticket (tt) is the held-out system: none of its cases is trained on. A stratified subset forms the
  `eval_heldout_system` split; the rest of tt is unused.
- Online Boutique (ob) and Sock Shop (ss) are split by group, a group being every case with the same
  (system, root-cause service, fault) across RE1-RE3, so repetitions of one fault never straddle the split.
  About one group in six goes to `eval_in_dist`, chosen by a stable hash, keeping at least one group of each
  (system, fault) in `train`.

OpenRCA:
- Market (both cloudbeds) is the held-out system: a task-stratified subset of its queries forms
  `eval_heldout_system`; the rest is unused.
- Telecom and Bank queries are grouped by the failures they cover (record.csv rows inside the query's window); queries
  that share a failure, directly or through another query, form one group, so no failure is both trained on and
  evaluated. About one group in six per system goes to `eval_in_dist`, by stable hash.

Usage: python -m inkling_sre.splits rcaeval <path to RCAEval cases.parquet> <out.json>
       python -m inkling_sre.splits openrca <OpenRCA data dir> <out.json>
"""

import hashlib
import json
import sys

HELDOUT_SYSTEM = "tt"
EVAL_GROUP_FRACTION = 1 / 6
HELDOUT_EVAL_CASES = 80
OPENRCA_HELDOUT = "market"
OPENRCA_HELDOUT_EVAL = 80
SALT = "inkling-sre-2026-12-02"


def _rank(key: str) -> str:
    return hashlib.sha256(f"{SALT}:{key}".encode()).hexdigest()


def split_rcaeval(cases: list[dict]) -> dict:
    groups: dict[tuple, list[str]] = {}
    heldout: list[dict] = []
    for c in cases:
        if c["system"] == HELDOUT_SYSTEM:
            heldout.append(c)
        else:
            groups.setdefault((c["system"], c["root_cause_service"], c["fault"]), []).append(c["case"])

    by_system_fault: dict[tuple, list[tuple]] = {}
    for key in groups:
        by_system_fault.setdefault((key[0], key[2]), []).append(key)

    eval_groups = set()
    for keys in by_system_fault.values():
        keys = sorted(keys, key=lambda k: _rank("/".join(k)))
        n_eval = min(round(len(keys) * EVAL_GROUP_FRACTION), len(keys) - 1)
        eval_groups.update(keys[:n_eval])

    train = sorted(c for k, v in groups.items() if k not in eval_groups for c in v)
    eval_in = sorted(c for k, v in groups.items() if k in eval_groups for c in v)

    # Held-out system: stratified by fault, proportional, chosen by stable hash.
    by_fault: dict[str, list[str]] = {}
    for c in heldout:
        by_fault.setdefault(c["fault"], []).append(c["case"])
    eval_held = []
    for fault, names in sorted(by_fault.items()):
        names = sorted(names, key=_rank)
        take = max(1, round(len(names) * HELDOUT_EVAL_CASES / len(heldout)))
        eval_held.extend(names[:take])

    return {
        "benchmark": "rcaeval",
        "rule": __doc__.split("Usage:")[0].strip(),
        "salt": SALT,
        "train": train,
        "eval_in_dist": eval_in,
        "eval_heldout_system": sorted(eval_held),
        "unused_heldout_system": sorted(c["case"] for c in heldout if c["case"] not in set(eval_held)),
        "eval_groups": sorted("/".join(k) for k in eval_groups),
    }


def split_openrca(queries: list[dict]) -> dict:
    """`queries`: dicts with key ("<dataset>/<row>"), system (telecom/bank/market), task, failures (ids of the
    record.csv rows in the query's window)."""
    held = [q for q in queries if q["system"] == OPENRCA_HELDOUT]
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    rest = [q for q in queries if q["system"] != OPENRCA_HELDOUT]
    for q in rest:
        for f in q["failures"]:
            parent[find("q:" + q["key"])] = find("f:" + f)
    groups: dict[str, list[dict]] = {}
    for q in rest:
        groups.setdefault(find("q:" + q["key"]), []).append(q)

    by_system: dict[str, list[str]] = {}
    for root, qs in groups.items():
        by_system.setdefault(qs[0]["system"], []).append(root)
    eval_roots = set()
    for system, roots in by_system.items():
        roots = sorted(roots, key=lambda g: _rank(min(q["key"] for q in groups[g])))
        eval_roots.update(roots[: min(round(len(roots) * EVAL_GROUP_FRACTION), len(roots) - 1)])

    by_task: dict[str, list[str]] = {}
    for q in held:
        by_task.setdefault(q["task"], []).append(q["key"])
    eval_held = []
    for task, keys in sorted(by_task.items()):
        keys = sorted(keys, key=_rank)
        eval_held += keys[: max(1, round(len(keys) * OPENRCA_HELDOUT_EVAL / max(len(held), 1)))]

    return {
        "benchmark": "openrca",
        "rule": "see the OpenRCA paragraph of inkling_sre/splits.py",
        "salt": SALT,
        "train": sorted(q["key"] for g, qs in groups.items() if g not in eval_roots for q in qs),
        "eval_in_dist": sorted(q["key"] for g in eval_roots for q in groups[g]),
        "eval_heldout_system": sorted(eval_held),
        "unused_heldout_system": sorted(set(q["key"] for q in held) - set(eval_held)),
    }


def openrca_queries(root) -> list[dict]:
    """Every query.csv under the OpenRCA data dir, with the record.csv failures inside each query's window."""
    from pathlib import Path

    import pandas as pd

    from inkling_sre.adapters.openrca import parse_window, system_key

    out = []
    for qfile in sorted(Path(root).rglob("query.csv")):
        dataset = qfile.parent.relative_to(root).as_posix()
        rec = pd.read_csv(qfile.parent / "record.csv")
        for i, row in pd.read_csv(qfile).iterrows():
            start, end = parse_window(row["instruction"])
            inside = rec[(rec["timestamp"] >= start.timestamp()) & (rec["timestamp"] < end.timestamp())]
            out.append({"key": f"{dataset}/{i}", "system": system_key(dataset), "task": row["task_index"],
                        "failures": [f"{dataset}/{t}" for t in inside["timestamp"]]})
    return out


def main(argv: list[str]) -> None:
    benchmark, src, out = argv
    if benchmark == "rcaeval":
        import pandas as pd  # build-time only; the eval does not import this module

        cases = pd.read_parquet(src)[["case", "system", "root_cause_service", "fault"]].to_dict("records")
        result = split_rcaeval(cases)
    elif benchmark == "openrca":
        result = split_openrca(openrca_queries(src))
    else:
        raise SystemExit(f"unknown benchmark {benchmark}")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=1)
        f.write("\n")
    for k in ("train", "eval_in_dist", "eval_heldout_system", "unused_heldout_system"):
        print(k, len(result[k]))


if __name__ == "__main__":
    main(sys.argv[1:])
