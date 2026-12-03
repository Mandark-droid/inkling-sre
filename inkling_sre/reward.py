"""Deterministic scorer, used both as the GRPO reward and by the eval. Standard library only, no model calls, so
the judges' rerun needs no token.

An item is {"benchmark": "rcaeval" | "orcabench" | "cloudopsbench" | "openrca", "gold": [{"component": ..., "reason": ..., "time": ...}, ...]};
gold entries carry only the fields the task asks for.

- RCAEval: 1.0 for the right service and fault type, 0.5 for the right service only, 0 otherwise. The fault may be
  given as the label (`cpu`), its description (`CPU stress`) or both as the prompt shows them (`cpu (CPU stress)`).
  Exactly one answer is scored: several blocks that disagree score 0 (hedging is not rewarded); repeats of the
  same answer count once. MALFORMED when there is no block or it lacks the component or the fault.
- ORCA-bench (training only): as RCAEval; gold "component" may be a list (any one counts), fault = feature flag.
- Cloud-OpsBench (training only): as RCAEval; component = fault object (`app/<service>`, `namespace/<ns>`,
  `node/<name>`), fault = the benchmark's root-cause label.
- GenAI-ops (synthetic, `inkling_sre/genaiops`): as RCAEval; component = `<kind>/<name>` or `none`, fault = one
  of the generator's labels or `none`.
- OpenRCA: the fraction of scoring points met, as microsoft/OpenRCA main/evaluate.py computes it: best permutation
  of predicted entries, zero when their number differs from the gold count, time within 60 s. MALFORMED only when no
  answer line is found; a block missing a field just earns no point for it (as in evaluate.py). Deliberate,
  formatting-only differences from evaluate.py: values compare case-insensitively after stripping markup, quotes and
  a trailing period (normalize), and the time is the first YYYY-MM-DD HH:MM:SS in its field. On the current prompts
  the two agree on every one of 110 local completions (audit, 2026-12-02).
"""

import itertools
import re
from datetime import datetime

from inkling_sre.answer import normalize, parse_answer
from inkling_sre.labels import rcaeval_aliases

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


_ALIASES = rcaeval_aliases(normalize)


def _reason(value: str) -> str:
    return _ALIASES.get(value, value)


def _score_rcaeval(gold: list[dict], entries: list[dict]) -> dict:
    if not entries or any("component" not in e or "reason" not in e for e in entries):
        return _result(MALFORMED, False)
    answers = {(e["component"], _reason(e["reason"])) for e in entries}
    if len(answers) > 1:
        return _result(0.0, True)
    (component, reason), truth = answers.pop(), gold[0]
    allowed = truth["component"] if isinstance(truth["component"], list) else [truth["component"]]
    if component not in {normalize(c) for c in allowed}:
        return _result(0.0, True)
    return _result(1.0 if reason == _reason(normalize(truth["reason"])) else 0.5, True)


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


SCORERS = {"rcaeval": _score_rcaeval, "orcabench": _score_rcaeval, "cloudopsbench": _score_rcaeval,
           "genaiops": _score_rcaeval, "openrca": _score_openrca}


def score(item: dict, completion: str) -> dict:
    if item["benchmark"] == "itbench":  # free-text answer: key terms of the reference (itbench_teacher.py)
        from inkling_sre.itbench_teacher import score_itbench
        return score_itbench(item["gold"], completion)
    return SCORERS[item["benchmark"]](item["gold"], parse_answer(completion))
