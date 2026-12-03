"""Tests for ITBench teacher rows."""

from inkling_sre import itbench_teacher as t
from inkling_sre.reward import score

REF = "**Fault category:** Configuration Setting, Resource Unavailable. **Mechanism:** custom(flagd). " \
      "**Root-cause entity:** the `flagd-config` ConfigMap."


def test_key_terms_take_entities_and_bold_values():
    assert t.key_terms(REF) == ["Configuration Setting", "Resource Unavailable", "custom(flagd)", "flagd-config"]
    assert t.key_terms("Alerts: **HighRequestErrorRate** on the `frontend` Service.") == ["HighRequestErrorRate",
                                                                                      "frontend"]
    assert "frontend-block-all-ports" in t.key_terms("the 'frontend-block-all-ports' NetworkPolicy")


def test_score_needs_every_term_in_the_visible_answer():
    item = {"benchmark": "itbench", "gold": t.key_terms(REF)}
    full = "Configuration setting / resource unavailable via custom(flagd); root cause: flagd-config ConfigMap."
    assert score(item, full)["strict"]
    part = score(item, "The flagd_config ConfigMap is misconfigured.")
    assert not part["strict"] and part["score"] == 0.25


def test_rows_keep_the_question_and_take_the_shortest_correct_thinking():
    row = {"item_id": "itbench-x", "source": "ITBench (augment:llama3.1:8b<-IBM/ITBench)",
           "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "q"},
                        {"role": "assistant", "content": REF}]}
    items, skipped = t.make_items([row])
    assert skipped == 0 and items[0]["prompt"] == "sys\n\nq"
    s = {"item_id": "itbench-x", "strict": True, "finish_reason": "stop", "provider": "mistral", "model": "m",
         "completion": "short", "reasoning": "think", "usage": {"completion_tokens": 50}}
    rows, info = t.make_rows(items, [s, {**s, "completion": "long", "usage": {"completion_tokens": 90}},
                                     {**s, "strict": False, "completion": "wrong", "usage": {"completion_tokens": 5}}])
    assert info["with_correct_sample"] == 1
    m = rows[0]["messages"]
    assert [x["role"] for x in m] == ["system", "user", "assistant"]
    assert m[-1] == {"role": "assistant", "content": "short", "reasoning_content": "think"}
    assert rows[0]["source"] == "augment:llama3.1:8b<-IBM/ITBench / teacher mistral: m"
