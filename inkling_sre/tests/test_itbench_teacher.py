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


def test_hinted_items_and_leaky_thinking_is_dropped():
    row = {"item_id": "itbench-y", "source": "ITBench (IBM/ITBench)",
           "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "q"},
                        {"role": "assistant", "content": REF}]}
    items, _ = t.make_items([row])
    hinted = t.hinted_items(items, [])
    assert hinted[0]["hinted"] and REF in hinted[0]["prompt"] and hinted[0]["messages"][-1]["content"] == "q"
    assert t.hinted_items(items, [{"item_id": "itbench-y", "strict": True}]) == []
    s = {"item_id": "itbench-y", "strict": True, "finish_reason": "stop", "provider": "p", "model": "m",
         "completion": "flagd-config", "reasoning": "The confirmed answer says flagd.", "usage": {"completion_tokens": 9}}
    assert t.make_rows(hinted, [s])[1]["with_correct_sample"] == 0
    rows, _ = t.make_rows(hinted, [{**s, "reasoning": "Errors start at flagd, so its ConfigMap is the cause."}])
    assert rows[0]["hinted"] and rows[0]["messages"][1]["content"] == "q"


def test_two_pass_assembly_prefers_a_graded_unaided_answer():
    rows = [{"item_id": i, "source": "ITBench (IBM/ITBench)", "messages": [{"role": "system", "content": "s"},
             {"role": "user", "content": "q"}, {"role": "assistant", "content": REF}]} for i in ("itbench-a", "itbench-b")]
    items, _ = t.make_items(rows)
    s = {"strict": False, "finish_reason": "stop", "provider": "p", "model": "m", "reasoning": "think"}
    samples = [{**s, "item_id": "itbench-a", "sample": 0, "completion": "long one", "usage": {"completion_tokens": 90}},
               {**s, "item_id": "itbench-a", "sample": 1, "completion": "short", "usage": {"completion_tokens": 20}},
               {**s, "item_id": "itbench-b", "sample": 0, "completion": "wrong", "usage": {"completion_tokens": 10}}]
    cands = t.candidate_rows(items, samples)
    assert [c["item_id"] for c in cands] == ["itbench-a#s0", "itbench-a#s1", "itbench-b#s0"]
    match = [{"id": "itbench-a#s0", "ok": True}, {"id": "itbench-a#s1", "ok": True}, {"id": "itbench-b#s0", "ok": False}]
    hinted_items = t.hinted_items(items, [])
    hint = {**s, "strict": True, "completion": "flagd-config", "reasoning": "flagd errors first",
            "usage": {"completion_tokens": 5}}
    hinted_rows, _ = t.make_rows(hinted_items, [{**hint, "item_id": "itbench-a"}, {**hint, "item_id": "itbench-b"}])
    out, info = t.assemble(cands, match, hinted_rows, [{"id": "itbench-a", "ok": True}, {"id": "itbench-b", "ok": True}])
    assert info == {"pass1": 1, "pass2": 1}
    by = {r["id"]: r for r in out}
    assert by["itbench-a"]["messages"][-1]["content"] == "short" and by["itbench-a"]["pass"] == 1
    assert by["itbench-b"]["pass"] == 2 and by["itbench-b"]["item_id"] == "itbench-b"
    out, info = t.assemble(cands, match, hinted_rows, [{"id": "itbench-b", "ok": False}])
    assert info == {"pass1": 1, "pass2": 0}
