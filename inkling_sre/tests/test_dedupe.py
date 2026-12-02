from inkling_sre.dedupe import check

LONG = " ".join(f"metric{i} value {i * 3} rises after the report" for i in range(40))


def test_clean():
    ev = [{"id": "e1", "prompt": LONG}]
    tr = [{"id": "t1", "prompt": "completely different text about logs " * 20}]
    assert check(ev, tr, 0.6) == []


def test_id_overlap():
    assert check([{"id": "x", "prompt": "a"}], [{"id": "x", "prompt": "b"}], 0.6)


def test_near_duplicate_text_in_messages():
    ev = [{"id": "e1", "prompt": LONG}]
    tr = [{"id": "t1", "messages": [{"role": "user", "content": LONG + " extra"}, {"role": "assistant",
                                                                                  "content": "x"}]}]
    problems = check(ev, tr, 0.6)
    assert problems and "t1" in problems[0]


def test_teacher_rows_use_item_id():
    assert check([{"id": "x", "prompt": "a"}], [{"item_id": "x", "completion": "b"}], 0.6)
