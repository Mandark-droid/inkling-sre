"""Tests for the pipeline-v2 GRPO reward."""

from inkling_sre import grpo_reward as g

ITEM = {"id": "rcaeval-x", "benchmark": "rcaeval", "gold": [{"component": "cart", "reason": "cpu"}]}
RIGHT = "cart CPU rose.\nROOT_CAUSE_COMPONENT: cart\nFAULT_TYPE: cpu"
HALF = "cart memory rose.\nROOT_CAUSE_COMPONENT: cart\nFAULT_TYPE: mem"
WRONG = "front errors.\nROOT_CAUSE_COMPONENT: front\nFAULT_TYPE: cpu"
FLAGS = {"p1": False, "p2": True, "p3": False, "p4": False, "p5": False}


def test_outcome_is_the_exact_score():
    assert g.completion_reward(ITEM, RIGHT, 100)["reward"] == 1.0
    assert g.completion_reward(ITEM, HALF, 100)["reward"] == 0.5
    assert g.completion_reward(ITEM, WRONG, 100)["reward"] == 0.0
    assert g.completion_reward(ITEM, "no answer", 100)["reward"] == -0.2


def test_length_cap_depends_on_how_often_the_student_solves_the_item():
    assert g.completion_reward(ITEM, RIGHT, 2000, student_pass_rate=0.8)["reward"] == 0.0   # easy: cap 1500
    assert g.completion_reward(ITEM, RIGHT, 2000, student_pass_rate=0.3)["reward"] == 1.0   # hard: cap 4000
    assert g.completion_reward(ITEM, RIGHT, 4100, student_pass_rate=None)["reward"] == 0.0


def test_format_penalty_for_prose_after_the_block():
    r = g.completion_reward(ITEM, RIGHT + "\nRestart the pod.", 100)
    assert r["format"] == -0.2 and abs(r["reward"] - 0.8) < 1e-9


def test_process_term_only_on_strict_correct_and_over_active_policies():
    r = g.completion_reward(ITEM, RIGHT, 100, wc_flags=FLAGS)
    assert abs(r["reward"] - (1.0 + 0.2 * 0.8)) < 1e-9
    assert g.completion_reward(ITEM, HALF, 100, wc_flags=FLAGS)["process"] is None
    r = g.completion_reward(ITEM, RIGHT, 100, wc_flags=FLAGS, active=["p1", "p3"])
    assert r["process"] == 1.0


def test_dropout_is_fixed_per_group_and_keeps_at_least_one():
    pol = list(FLAGS)
    a = g.active_policies("item-1", pol)
    assert a == g.active_policies("item-1", pol) and len(a) == 3
    assert any(g.active_policies(f"item-{i}", pol) != a for i in range(2, 20))
    assert len(g.active_policies("x", ["only"], dropout=0.9)) == 1


def test_group_rewards_share_one_draw():
    rows = g.group_rewards(ITEM, [RIGHT, WRONG], [100, 100], 0.5, [FLAGS, FLAGS], policies=list(FLAGS))
    assert rows[1]["reward"] == 0.0 and rows[0]["process"] is not None


def test_grounding_penalty_and_no_process_credit_for_invented_evidence():
    item = {**ITEM, "prompt": "- cart_cpu: 12.34 -> 98.76 (z 41.2)", "candidates": ["cart", "front"]}
    clean = "cart CPU 12.34 -> 98.76.\nROOT_CAUSE_COMPONENT: cart\nFAULT_TYPE: cpu"
    invented = "cart CPU 1234.5, 6789.1 and 2468.3 req/s.\nROOT_CAUSE_COMPONENT: cart\nFAULT_TYPE: cpu"
    ok = g.completion_reward(item, clean, 100, wc_flags=FLAGS)
    assert ok["grounding"] == [] and ok["process"] is not None
    bad = g.completion_reward(item, invented, 100, wc_flags=FLAGS)
    assert bad["grounding"] == ["unsupported_number"] and bad["process"] is None
    assert abs(bad["reward"] - 0.9) < 1e-9
    # invented evidence only in the thinking is not checked (the completion here is the visible answer)
