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
