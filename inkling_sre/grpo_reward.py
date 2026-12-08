"""The offline GRPO reward of pipeline v2, computed once per sampled completion and
written into the rows Halo trains on. Standard library only.

    reward = outcome_after_length + format + grounding + wc_weight * process

- outcome: the exact per-field score (inkling_sre/reward.py): 1 strict, 0.5 right component only (RCAEval rule),
  OpenRCA partial credit; MALFORMED (-0.2) when there is no answer block.
- length (DLER-style truncation): a completion longer than the item's cap earns no outcome credit. The cap is
  SHORT_CAP tokens on items the student already solves more than half the time and LONG_CAP otherwise, so easy items
  push for brevity and hard ones leave room to think.
- format: FORMAT_PENALTY when the answer block is not last or there are more blocks than root causes (quality.answer_rules).
- grounding: GROUNDING_PENALTY when the visible answer cites evidence that is not in the prompt (quality.grounding_failures:
  an unknown component, 3+ numbers matching no prompt value, a time outside the window); such an answer also earns no
  process credit. Free and deterministic, so it backs the White Circle grounding policy on every sample. Only the
  visible answer is checked: penalising thinking would teach the policy to hide it.
- process (White Circle): the fraction of the group's active policies the completion does not violate, only for
  completions that are strict-correct after the length rule, so a well-written wrong answer earns nothing. Rubric
  dropout: per group (item) a fixed-seed draw leaves out DROPOUT of the policies, so no single policy can be gamed
  across the whole set.
"""

from __future__ import annotations

import hashlib
import random

from inkling_sre import quality
from inkling_sre.reward import MALFORMED, score

SHORT_CAP = 1500
LONG_CAP = 4000
EASY_PASS_RATE = 0.5
FORMAT_PENALTY = -0.2
GROUNDING_PENALTY = -0.1
WC_WEIGHT = 0.2
DROPOUT = 0.4


def length_cap(student_pass_rate: float | None) -> int:
    return SHORT_CAP if student_pass_rate is not None and student_pass_rate > EASY_PASS_RATE else LONG_CAP


def active_policies(group_id: str, policies: list[str], dropout: float = DROPOUT, seed: int = 0) -> list[str]:
    """The policies a group is graded on: a fixed draw per group (and seed) that leaves out round(dropout * n), at
    least one kept."""
    if not policies:
        return []
    n_drop = min(round(dropout * len(policies)), len(policies) - 1)
    rng = random.Random(int(hashlib.sha256(f"{seed}|{group_id}".encode()).hexdigest()[:16], 16))
    dropped = set(rng.sample(sorted(policies), n_drop))
    return [p for p in policies if p not in dropped]


def completion_reward(item: dict, completion: str, n_tokens: int, student_pass_rate: float | None = None,
                      wc_flags: dict[str, bool] | None = None, active: list[str] | None = None,
                      wc_weight: float = WC_WEIGHT, vocabulary: set[str] | None = None) -> dict:
    """`wc_flags`: policy id -> violated, as White Circle returned them (None: not graded). `active`: the group's
    policies after dropout (default: every policy in wc_flags)."""
    result = score(item, completion)
    outcome = result["score"]
    cap = length_cap(student_pass_rate)
    over = n_tokens > cap
    if over and outcome > 0:
        outcome = 0.0
    fmt = 0.0
    if outcome != MALFORMED and {"answer_block_not_last", "multiple_answer_blocks"} & set(
            quality.answer_rules(completion, expected_blocks=len(item["gold"]))):
        fmt = FORMAT_PENALTY
    ungrounded = quality.grounding_failures(item, completion, "", vocabulary or set()) if "prompt" in item else []
    grounding = GROUNDING_PENALTY if ungrounded else 0.0
    process = None
    if wc_flags is not None and outcome == 1.0 and not ungrounded:
        policies = [p for p in (active if active is not None else list(wc_flags)) if p in wc_flags]
        if policies:
            process = 1.0 - sum(wc_flags[p] for p in policies) / len(policies)
    total = outcome + fmt + grounding + (wc_weight * process if process is not None else 0.0)
    return {"reward": total, "outcome": outcome, "raw_outcome": result["score"], "strict": result["strict"],
            "over_cap": over, "cap": cap, "format": fmt, "grounding": ungrounded, "process": process}


def group_rewards(item: dict, completions: list[str], n_tokens: list[int], student_pass_rate: float | None,
                  wc_flags: list[dict[str, bool] | None] | None = None, policies: list[str] | None = None,
                  wc_weight: float = WC_WEIGHT, dropout: float = DROPOUT, seed: int = 0,
                  vocabulary: set[str] | None = None) -> list[dict]:
    active = active_policies(item["id"], policies or [], dropout, seed) if policies else None
    flags = wc_flags or [None] * len(completions)
    return [completion_reward(item, c, n, student_pass_rate, f, active, wc_weight, vocabulary)
            for c, n, f in zip(completions, n_tokens, flags)]
