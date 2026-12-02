from inkling_sre.build_training import drop_flagged, label_key
from inkling_sre.label import fill, parse, run


def row(item, answer, thinking="T"):
    return {"item_id": item, "messages": [{"role": "user", "content": "Q"},
                                          {"role": "assistant", "content": answer, "reasoning_content": thinking}]}


def test_parse_accepts_json_only_with_bool_ok():
    assert parse('{"ok": false, "reason": "guess"}') == (False, "guess")
    assert parse('sure: {"ok": true, "reason": "x"} done') == (True, "x")
    assert parse('{"ok": "yes"}')[0] is None and parse("no json")[0] is None


def test_label_keys_follow_answers_and_flags_drop_only_false():
    a, b, it = row("i1", "A"), row("i1", "B"), {"item_id": "itbench-7", "messages": [
        {"role": "user", "content": "q"}, {"role": "assistant", "content": "x"}]}
    assert label_key(a) != label_key(b) and label_key(it) == "itbench-7"
    labels = [{"id": label_key(a), "ok": False}, {"id": label_key(b), "ok": None}, {"id": "itbench-7", "ok": True}]
    kept, n = drop_flagged([a, b, it], labels)
    assert n == 1 and kept == [b, it]


def test_run_writes_labels_and_resumes(tmp_path):
    rows = [row("i1", "A"), row("i2", "B")]
    assert "THINKING:" + chr(10) + "T" in fill("teacher", rows[0])
    call = lambda p, s: {"content": '{"ok": true, "reason": "fine"}', "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
    out = tmp_path / "l.jsonl"
    st = run("teacher", rows, out, call, 2, {"model": "m"}, None)
    assert st["ok"] == 2 and run("teacher", rows, out, call, 2, {}, None)["jobs"] == 0
