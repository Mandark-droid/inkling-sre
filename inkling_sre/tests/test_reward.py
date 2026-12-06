"""Tests for the answer parser and the scorer shared by the GRPO reward and the eval."""

from inkling_sre.answer import parse_answer
from inkling_sre.reward import MALFORMED, score

RCAEVAL_ITEM = {
    "benchmark": "rcaeval",
    "gold": [{"component": "ts-order-service", "reason": "cpu"}],
}


def block(component=None, fault=None, time=None):
    lines = ["Some reasoning about the telemetry.", ""]
    if component is not None:
        lines.append(f"ROOT_CAUSE_COMPONENT: {component}")
    if fault is not None:
        lines.append(f"FAULT_TYPE: {fault}")
    if time is not None:
        lines.append(f"ROOT_CAUSE_TIME: {time}")
    return "\n".join(lines)


# ---------- parser ----------


def test_parse_single_entry():
    entries = parse_answer(block("ts-order-service", "cpu"))
    assert entries == [{"component": "ts-order-service", "reason": "cpu"}]


def test_parse_ignores_thinking_segment():
    text = "<think>ROOT_CAUSE_COMPONENT: wrong</think>\n" + block("adservice", "mem")
    assert parse_answer(text) == [{"component": "adservice", "reason": "mem"}]


def test_parse_multiple_entries_each_component_starts_one():
    text = block("a", "cpu") + "\n" + block("b", "mem")
    assert parse_answer(text) == [
        {"component": "a", "reason": "cpu"},
        {"component": "b", "reason": "mem"},
    ]


def test_parse_normalizes_case_quotes_and_markup():
    text = "**ROOT_CAUSE_COMPONENT:** `TS-Order-Service`\nfault_type:  \"CPU\" "
    assert parse_answer(text) == [{"component": "ts-order-service", "reason": "cpu"}]


def test_parse_nothing():
    assert parse_answer("I think it is the order service.") == []


# ---------- RCAEval ----------


def test_rcaeval_both_correct():
    r = score(RCAEVAL_ITEM, block("ts-order-service", "cpu"))
    assert r["score"] == 1.0 and r["strict"] and r["format_ok"]


def test_rcaeval_service_only():
    r = score(RCAEVAL_ITEM, block("ts-order-service", "mem"))
    assert r["score"] == 0.5 and not r["strict"]


def test_rcaeval_fault_only_earns_nothing():
    r = score(RCAEVAL_ITEM, block("ts-user-service", "cpu"))
    assert r["score"] == 0.0


def test_rcaeval_malformed():
    r = score(RCAEVAL_ITEM, "It is the order service, cpu.")
    assert r["score"] == MALFORMED and not r["format_ok"]


def test_rcaeval_fault_missing_is_malformed():
    r = score(RCAEVAL_ITEM, block("ts-order-service"))
    assert r["score"] == MALFORMED and not r["format_ok"]


def test_rcaeval_disagreeing_answers_score_zero():
    # Hedging (two different answers) must not earn credit, or GRPO learns to list several.
    text = block("ts-order-service", "cpu") + "\n" + block("ts-user-service", "mem")
    assert score(RCAEVAL_ITEM, text) == {"score": 0.0, "strict": False, "format_ok": True}


def test_rcaeval_repeated_same_answer_counts_once():
    text = block("ts-order-service", "cpu") + "\n" + block("ts-order-service", "cpu (CPU stress)")
    assert score(RCAEVAL_ITEM, text)["score"] == 1.0


def test_rcaeval_fault_as_displayed_in_prompt():
    # Seen in a local run: the model copied the label with its description, as the prompt lists it.
    for fault in ("cpu (CPU stress)", "CPU stress", "**cpu**.", "CPU"):
        assert score(RCAEVAL_ITEM, block("ts-order-service", fault))["score"] == 1.0, fault
    assert score(RCAEVAL_ITEM, block("ts-order-service", "mem (memory stress)"))["score"] == 0.5


def test_rcaeval_block_missing_fault_is_malformed_even_after_a_good_one():
    text = block("ts-order-service", "cpu") + "\nROOT_CAUSE_COMPONENT: ts-user-service"
    assert score(RCAEVAL_ITEM, text)["format_ok"] is False


def test_trailing_period_does_not_count():
    assert score(RCAEVAL_ITEM, block("ts-order-service.", "cpu."))["score"] == 1.0


# ---------- OpenRCA (mirrors microsoft/OpenRCA main/evaluate.py) ----------

OPENRCA_ONE = {
    "benchmark": "openrca",
    "gold": [{"component": "Tomcat01", "reason": "high CPU usage", "time": "2021-03-04 14:57:00"}],
}


def test_openrca_all_three():
    r = score(OPENRCA_ONE, block("Tomcat01", "high CPU usage", "2021-03-04 14:57:30"))
    assert r["score"] == 1.0 and r["strict"]


def test_openrca_time_outside_one_minute():
    r = score(OPENRCA_ONE, block("Tomcat01", "high CPU usage", "2021-03-04 14:58:01"))
    assert abs(r["score"] - 2 / 3) < 1e-9 and not r["strict"]


def test_openrca_only_scores_the_fields_gold_asks_for():
    item = {"benchmark": "openrca", "gold": [{"component": "Tomcat01"}]}
    assert score(item, block("tomcat01"))["score"] == 1.0


def test_openrca_count_mismatch_scores_zero():
    item = {"benchmark": "openrca", "gold": [{"component": "a"}, {"component": "b"}]}
    assert score(item, block("a"))["score"] == 0.0


def test_openrca_best_permutation():
    item = {"benchmark": "openrca", "gold": [{"component": "a", "reason": "x"}, {"component": "b", "reason": "y"}]}
    text = block("b", "y") + "\n" + block("a", "x")
    assert score(item, text)["score"] == 1.0


def test_openrca_bad_time_format_fails_that_point():
    r = score(OPENRCA_ONE, block("Tomcat01", "high CPU usage", "yesterday"))
    assert abs(r["score"] - 2 / 3) < 1e-9


def test_openrca_malformed():
    assert score(OPENRCA_ONE, "no block here")["score"] == MALFORMED


# ---------- ORCA-bench (training only): any listed root-cause component, feature flag as fault ----------

ORCA_ITEM = {"benchmark": "orcabench", "gold": [{"component": ["checkout", "fraud-detection"],
                                                 "reason": "kafkaQueueProblems"}]}


def test_orcabench_any_component_and_flag():
    assert score(ORCA_ITEM, block("fraud-detection", "kafkaQueueProblems"))["score"] == 1.0
    assert score(ORCA_ITEM, block("checkout", "adFailure"))["score"] == 0.5
    assert score(ORCA_ITEM, block("cart", "kafkaQueueProblems"))["score"] == 0.0


def test_parse_repeated_field_starts_new_entry_any_order():
    text = ("ROOT_CAUSE_TIME: 2021-03-04 14:57:00\nROOT_CAUSE_COMPONENT: a\n"
            "ROOT_CAUSE_TIME: 2021-03-04 15:10:00\nROOT_CAUSE_COMPONENT: b")
    assert parse_answer(text) == [{"time": "2021-03-04 14:57:00", "component": "a"},
                                  {"time": "2021-03-04 15:10:00", "component": "b"}]


def test_openrca_two_failures_time_only():
    item = {"benchmark": "openrca", "gold": [{"time": "2021-03-04 14:57:00"}, {"time": "2021-03-04 15:10:00"}]}
    text = "ROOT_CAUSE_TIME: 2021-03-04 15:10:20\nROOT_CAUSE_TIME: 2021-03-04 14:56:30"
    assert score(item, text)["score"] == 1.0


def test_parse_reads_only_final_inkling_text_segment():
    raw = ("<|message_model|><|content_thinking|>Draft: ROOT_CAUSE_COMPONENT: wrong\nFAULT_TYPE: mem<|end_message|>"
           "<|message_model|><|content_text|>Final.\nROOT_CAUSE_COMPONENT: cartservice\nFAULT_TYPE: delay"
           "<|end_message|><|content_model_end_sampling|>")
    assert parse_answer(raw) == [{"component": "cartservice", "reason": "delay"}]


def test_parse_thinking_only_has_no_answer():
    raw = "<|content_thinking|>ROOT_CAUSE_COMPONENT: x\nFAULT_TYPE: cpu"
    assert parse_answer(raw) == []


def test_openrca_time_tolerates_zone_suffix():
    item = {"benchmark": "openrca", "gold": [{"time": "2021-03-25 22:01:00", "reason": "network packet loss"}]}
    out = score(item, "ROOT_CAUSE_TIME: 2021-03-25 22:02:00, UTC+8\nFAULT_TYPE: network packet loss")
    assert out["score"] == 1.0
    out = score(item, "ROOT_CAUSE_TIME: 2021-03-25 22:03:00\nFAULT_TYPE: network packet loss")
    assert out["score"] == 0.5


# The layout below is what Inkling 2's chat template writes for {"content": C, "reasoning_content": T}, rendered
# from the hub template (2026-12-02): offline GRPO's completion text after the prompt.
TURN = ("<|message_model|><|content_thinking|>THINK<|end_message|>"
        "<|message_model|><|content_text|>ANSWER<|end_message|><|content_model_end_sampling|>")


def test_split_turn_inverts_the_template():
    from inkling_sre.answer import split_turn

    assert split_turn(TURN) == ("THINK", "ANSWER")
    assert split_turn(TURN.removesuffix("<|content_model_end_sampling|>")) == ("THINK", "ANSWER")
    assert split_turn("<|message_model|><|content_text|>A\nB<|end_message|>") == ("", "A\nB")


def test_split_turn_refuses_what_the_template_would_not_write():
    from inkling_sre.answer import split_turn

    assert split_turn("<|message_model|><|content_thinking|>still thinking") is None  # truncated
    assert split_turn("<|message_model|><|content_thinking|><|end_message|>"
                      "<|message_model|><|content_text|>A<|end_message|>") is None  # empty thinking segment
    assert split_turn(TURN.replace("ANSWER<|end_message|>", "A<|end_message|><|message_model|><|content_text|>B"
                                   "<|end_message|>")) is None  # two text segments
    assert split_turn("THINK ANSWER") is None  # special tokens stripped by the server


def test_split_turn_chatml():
    from inkling_sre.answer import split_turn

    assert split_turn("A\nB<|im_end|>", chatml=True) == ("", "A\nB")  # thinking off
    assert split_turn("A\nB", chatml=True) == ("", "A\nB")  # stop token dropped by the server
    assert split_turn("T\n</think>\n\nC<|im_end|>", chatml=True, thinking_on=True) == ("T", "C")
    # thinking off: the template closed the think block in the prompt, so a second </think> cannot render back
    assert split_turn("T\n</think>\n\nC<|im_end|>", chatml=True) is None
    assert split_turn("still thinking", chatml=True, thinking_on=True) is None  # cut before </think>
    assert split_turn("A<|im_end|>") is None  # without chatml it is not an Inkling turn
    assert split_turn("C\n<|im_end|>", chatml=True) is None  # the template trims C: would not render back
    assert split_turn("T</think>\n\nC", chatml=True, thinking_on=True) is None
    assert split_turn("\n</think>\n\nC", chatml=True, thinking_on=True) is None  # empty thinking
    assert split_turn("A<|im_end|><|im_start|>user", chatml=True) is None


def test_cloudopsbench_scored_like_rcaeval():
    item = {"benchmark": "cloudopsbench", "gold": [{"component": "node/worker-01", "reason": "containerd_unavailable"}]}
    assert score(item, block("node/worker-01", "containerd_unavailable"))["score"] == 1.0
    assert score(item, block("node/worker-01", "kubelet_unavailable"))["score"] == 0.5
    assert score(item, block("app/frontend", "containerd_unavailable"))["score"] == 0.0
