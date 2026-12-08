"""Tests for the answer rules and the grounding check."""

from inkling_sre import quality as q

ITEM = {"benchmark": "rcaeval", "candidates": ["cartservice", "frontend"], "gold": [{"component": "cartservice"}],
        "prompt": "- cartservice_cpu: 12.34 -> 98.76 (z 41.2)\n- frontend_latency: 0.2319 -> 0.4512 (z 9.1)\n"
                  "p90 37501 -> 407938"}
VOCAB = {"cartservice", "frontend", "paymentservice", "ts-order-service"}
BLOCK = "\nROOT_CAUSE_COMPONENT: cartservice\nFAULT_TYPE: cpu"


def test_rules_pass_a_clean_answer():
    assert q.answer_rules("cartservice CPU went from 12.34 to 98.76." + BLOCK) == []


def test_rules_name_each_failure():
    assert q.answer_rules("no block here") == ["no_answer_block"]
    assert q.answer_rules("x" + BLOCK + "\nThen restart it.") == ["answer_block_not_last"]
    assert q.answer_rules("x" + BLOCK + BLOCK) == ["multiple_answer_blocks"]
    loop = "\n".join(["The cart service CPU rose sharply after the report."] * 5)
    assert q.answer_rules("ok" + BLOCK, reasoning=loop) == ["repetition_loop"]


def test_grounding_accepts_cited_rounded_converted_and_derived_numbers():
    text = "CPU 12.34 -> 98.8; p90 rose to 407.9 ms; delta 86.42; ratio 8.003." + BLOCK
    assert q.grounding_failures(ITEM, text, "", VOCAB) == []


def test_grounding_flags_invented_numbers_and_components():
    text = "Latencies 1234.5, 6789.1 and 2468.3 ms appeared." + BLOCK
    assert q.grounding_failures(ITEM, text, "", VOCAB) == ["unsupported_number"]
    assert q.grounding_failures(ITEM, "paymentservice failed first." + BLOCK, "", VOCAB) == ["unknown_component"]
    assert q.grounding_failures(ITEM, "the user saw errors." + BLOCK, "", VOCAB | {"user"}) == []  # a plain word


def test_openrca_answer_times_must_sit_in_the_window():
    item = {"benchmark": "openrca", "candidates": [], "gold": [{}],
            "prompt": "between 18:00 and 18:30\n- x: first moves 18:05:00"}
    assert q.grounding_failures(item, "onset 18:06.\nROOT_CAUSE_TIME: 2021-03-04 18:06:00", "", set()) == []
    assert q.grounding_failures(item, "onset 21:40.\nROOT_CAUSE_TIME: 2021-03-04 21:40:00", "", set()) == ["unknown_time"]
