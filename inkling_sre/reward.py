"""Deterministic scorer, used both as the GRPO reward and by the eval. Standard library only, no model calls, so
the judges' rerun needs no token.

An item is {"benchmark": "rcaeval" | "orcabench" | "openrca", "gold": [{"component": ..., "reason": ..., "time": ...}, ...]};
gold entries carry only the fields the task asks for.

- RCAEval: 1.0 for the right service and fault type, 0.5 for the right service only, 0 otherwise.
- ORCA-bench (training only): as RCAEval; gold "component" may be a list (any one counts), fault = feature flag.
- OpenRCA: the fraction of scoring points met, as microsoft/OpenRCA main/evaluate.py computes it (component and
  reason exact after normalisation, time within 60 s, best permutation of predicted entries, zero when the number
  of predicted entries differs from the gold count).
- Both: MALFORMED when the answer block is missing or lacks a required field.
"""

import itertools
import re
from datetime import datetime

from inkling_sre.answer import normalize, parse_answer

MALFORMED = -0.2
TIME_FORMAT = "%Y-%m-%d %H:%M:%S"


_DATETIME = re.compile(r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}")


def _within_a_minute(gold: str, predicted: str) -> bool:
    """The first YYYY-MM-DD HH:MM:SS in the prediction counts, so a trailing zone note ("..., UTC+8") does not void a
    correct time; OpenRCA's evaluator reads the same field."""
    m = _DATETIME.search(predicted or "")
    if not m:
        return False
    try:
        delta = datetime.strptime(gold, TIME_FORMAT) - datetime.strptime(m.group(0).replace("T", " "), TIME_FORMAT)
    except ValueError:
        return False
    return abs(delta.total_seconds()) <= 60


def _result(value: float, format_ok: bool) -> dict:
    return {"score": value, "strict": value == 1.0, "format_ok": format_ok}


def _score_rcaeval(gold: list[dict], entries: list[dict]) -> dict:
    if not entries or "component" not in entries[0] or "reason" not in entries[0]:
        return _result(MALFORMED, False)
    first, truth = entries[0], gold[0]
    allowed = truth["component"] if isinstance(truth["component"], list) else [truth["component"]]
    if first["component"] not in {normalize(c) for c in allowed}:
        return _result(0.0, True)
    return _result(1.0 if first["reason"] == normalize(truth["reason"]) else 0.5, True)


def _score_openrca(gold: list[dict], entries: list[dict]) -> dict:
    if not entries:
        return _result(MALFORMED, False)
    points = sum(len(g) for g in gold)
    if len(entries) != len(gold):
        return _result(0.0, True)
    best = 0
    for perm in itertools.permutations(entries):
        hits = 0
        for truth, pred in zip(gold, perm):
            for field, value in truth.items():
                if field == "time":
                    hits += _within_a_minute(value, pred.get("time", ""))
                else:
                    hits += pred.get(field) == normalize(value)
        best = max(best, hits)
    return _result(best / points, True)


SCORERS = {"rcaeval": _score_rcaeval, "orcabench": _score_rcaeval, "openrca": _score_openrca}


def score(item: dict, completion: str) -> dict:
    return SCORERS[item["benchmark"]](item["gold"], parse_answer(completion))
