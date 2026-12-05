import json

from inkling_sre.gen_teacher import run

ITEMS = [{"id": "a", "benchmark": "rcaeval", "split": "train", "prompt": "p",
          "gold": [{"component": "x", "reason": "cpu"}]}]


def fake_call(prompt, seed):
    content = "ROOT_CAUSE_COMPONENT: x\nFAULT_TYPE: cpu" if seed % 2 == 0 else "ROOT_CAUSE_COMPONENT: y\nFAULT_TYPE: cpu"
    return {"content": content, "reasoning": "", "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            "finish_reason": "stop"}


def test_scores_and_resumes(tmp_path):
    out = tmp_path / "s.jsonl"
    stats = run(ITEMS, out, fake_call, samples=4, workers=2, meta={"provider": "t", "model": "m"})
    assert stats["ok"] == 4 and stats["strict"] == 2 and stats["prompt_tokens"] == 40
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    assert {r["sample"] for r in rows} == {0, 1, 2, 3} and all(r["provider"] == "t" for r in rows)
    again = run(ITEMS, out, fake_call, samples=4, workers=2, meta={"provider": "t", "model": "m"})
    assert again["jobs"] == 0


def test_errors_are_counted_not_written(tmp_path):
    out = tmp_path / "s.jsonl"
    stats = run(ITEMS, out, lambda p, s: {"error": "boom"}, samples=2, workers=1, meta={})
    assert stats["errors"] == 2 and not out.exists()


def test_budget_caps_total_across_runs(tmp_path):
    from inkling_sre.gen_teacher import Budget
    ledger = tmp_path / "ledger.json"
    # worst case per call: (1/2 + 200) prompt tokens at $1/M + 100 completion at $10/M ~= $0.0012; actual $0.00006
    b1 = Budget(1.0, 10.0, cap=0.0030, max_tokens=100, ledger=ledger)
    s1 = run(ITEMS, tmp_path / "a.jsonl", fake_call, samples=4, workers=1, meta={}, budget=b1)
    assert s1["ok"] == 4 and abs(s1["spent_usd"] - 4 * 6e-5) < 1e-6
    rows = [json.loads(l) for l in (tmp_path / "a.jsonl").read_text().splitlines()]
    assert all(abs(r["cost_usd"] - 6e-5) < 1e-12 for r in rows)
    b2 = Budget(1.0, 10.0, cap=0.0030, max_tokens=100, ledger=ledger)  # a second model, same ledger
    assert abs(b2.spent - 4 * 6e-5) < 1e-9
    tight = Budget(1.0, 10.0, cap=b2.spent + 0.001, max_tokens=100, ledger=ledger)
    s2 = run(ITEMS, tmp_path / "b.jsonl", fake_call, samples=4, workers=1, meta={}, budget=tight)
    assert s2["skipped_for_budget"] == 4 and s2["ok"] == 0  # one worst case would pass the cap


def test_split_chunks_reads_mistral_thinking():
    from inkling_sre.gen_teacher import split_chunks
    c = [{"type": "thinking", "thinking": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]},
         {"type": "text", "text": "ANSWER"}]
    assert split_chunks(c) == ("ANSWER", "ab") and split_chunks("plain") == ("plain", "") and split_chunks(None) == ("", "")


def test_native_request_keeps_special_tokens_and_response_splits_the_turn():
    from inkling_sre.gen_teacher import native_body, parse_native
    body = native_body([1, 2, 3], 0.6, 4096, 0.95)
    assert body["input_ids"] == [1, 2, 3]
    assert body["sampling_params"] == {"temperature": 0.6, "top_p": 0.95, "max_new_tokens": 4096,
                                       "skip_special_tokens": False}
    turn = ("<|message_model|><|content_thinking|>cart CPU rose<|end_message|>"
            "<|message_model|><|content_text|>ROOT_CAUSE_COMPONENT: cart<|end_message|>")
    r = parse_native({"text": turn + "<|content_model_end_sampling|>",
                      "meta_info": {"finish_reason": {"type": "stop"}, "prompt_tokens": 9, "completion_tokens": 20}})
    assert r["turn_ok"] and r["reasoning"] == "cart CPU rose" and r["content"] == "ROOT_CAUSE_COMPONENT: cart"
    assert r["finish_reason"] == "stop" and r["usage"] == {"prompt_tokens": 9, "completion_tokens": 20}
    cut = parse_native({"text": "<|message_model|><|content_thinking|>still think",
                        "meta_info": {"finish_reason": {"type": "length"}, "completion_tokens": 4096}})
    assert not cut["turn_ok"] and cut["finish_reason"] == "length"


def test_completions_request_keeps_special_tokens_and_response_splits_the_turn():
    from inkling_sre.gen_teacher import completions_body, parse_completions
    body = completions_body("m", [1, 2], 0.6, 4096, 0.95, 7)
    assert body["prompt"] == [1, 2] and body["skip_special_tokens"] is False and body["seed"] == 7
    turn = ("<|message_model|><|content_thinking|>think<|end_message|>"
            "<|message_model|><|content_text|>ROOT_CAUSE_COMPONENT: a<|end_message|>")
    r = parse_completions({"choices": [{"text": turn, "finish_reason": "stop"}], "usage": {"completion_tokens": 9}})
    assert r["turn_ok"] and r["reasoning"] == "think" and r["content"] == "ROOT_CAUSE_COMPONENT: a"
    cut = parse_completions({"choices": [{"text": "<|message_model|><|content_thinking|>still", "finish_reason": "length"}]})
    assert not cut["turn_ok"] and cut["reasoning"] == "" and cut["finish_reason"] == "length"


def test_guide_goes_in_the_sent_prompt_only(tmp_path):
    import json
    from inkling_sre.gen_teacher import add_guide, run
    assert add_guide("digest\n\nYou are an SRE on call.", " G \n", "You are an SRE") == \
        "digest\n\nG\n\nYou are an SRE on call."
    import pytest
    with pytest.raises(ValueError):
        add_guide("no marker", "G", "You are an SRE")
    item = {"id": "x", "prompt": "d\nYou are an SRE on call.", "benchmark": "rcaeval", "split": "train",
            "gold": [{"component": "a", "reason": "cpu"}]}
    sent = []

    def call(p, s):
        sent.append(p)
        return {"content": "ROOT_CAUSE_COMPONENT: a\nFAULT_TYPE: cpu", "reasoning": "r", "usage": {},
                "finish_reason": "stop"}
    out = tmp_path / "o.jsonl"
    run([item], out, call, 1, 1, {"guide": "g.txt"}, transform=lambda p: add_guide(p, "G", "You are an SRE"))
    assert sent == ["d\nG\n\nYou are an SRE on call."]
    row = json.loads(out.read_text())
    assert row["guide"] == "g.txt" and "G\n" not in json.dumps(row.get("prompt", ""))
