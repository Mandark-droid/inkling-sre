from collections import Counter

from inkling_sre.selfdistill import build_rows, dev_split, mentions_guide, shingles

GUIDE = "Look at its memory: under CPU stress memory also creeps up while disk keeps it flat."


def item(i, reason="cpu", comp="cart", bench="rcaeval"):
    return {"id": f"x{i}", "benchmark": bench, "source": "RCAEval RE1-OB", "system": "ob", "split": "train",
            "prompt": f"digest {i}\nYou are an SRE on call.", "gold": [{"component": comp, "reason": reason}]}


def sample(i, k, strict=True, thinking="cart cpu up 20x, memory up 1.4x", answer="ROOT_CAUSE_COMPONENT: cart",
           tokens=300, guide="g.txt", turn_ok=True):
    return {"item_id": f"x{i}", "sample": k, "strict": strict, "turn_ok": turn_ok, "finish_reason": "stop",
            "reasoning": thinking, "completion": answer, "usage": {"completion_tokens": tokens}, "guide": guide}


def test_dev_split_is_stratified_and_stable():
    its = [item(i) for i in range(10)] + [item(100 + i, "loss") for i in range(5)]
    a = dev_split(its, 0.2, {"rcaeval:cpu": 0.4})
    assert a == dev_split(list(reversed(its)), 0.2, {"rcaeval:cpu": 0.4})
    assert sum(x.startswith("x1") and len(x) == 4 for x in a) == 1  # one of the five loss items
    assert len(a) == 4 + 1


def test_rows_keep_the_shortest_passing_sample_and_need_two_correct():
    its = [item(1), item(2)]
    ss = [sample(1, 0, tokens=500), sample(1, 1, tokens=200), sample(2, 0), sample(2, 1, strict=False)]
    drops = Counter()
    rows = build_rows(its, ss, guides=[GUIDE], drops=drops)
    assert [r["item_id"] for r in rows] == ["x1"]
    assert rows[0]["messages"][0]["content"] == "digest 1\nYou are an SRE on call."  # no guide in the row
    assert drops["item_below_min_correct"] == 1 and drops["not_selected"] == 1


def test_rows_drop_guide_mentions_missing_evidence_style_and_cut_turns():
    its = [item(i) for i in range(6)]
    ss = []
    for i, kw in enumerate([dict(thinking="as the guide says, cart cpu and memory"),
                            dict(thinking="cart cpu: under CPU stress memory also creeps up while disk"),
                            dict(thinking="cart cpu up a lot"),
                            dict(answer="## Root cause\n**cart**"),
                            dict(turn_ok=False),
                            dict()]):
        ss += [sample(i, 0, **kw), sample(i, 1, **kw)]
    drops = Counter()
    rows = build_rows(its, ss, guides=[GUIDE], drops=drops)
    assert [r["item_id"] for r in rows] == ["x5"]
    assert drops["mentions_guide"] == 4 and drops["no_evidence"] == 2 and drops["answer_style"] == 2
    assert drops["turn_not_exact"] == 2


def test_guide_overlap_ignores_runs_the_prompt_already_has():
    g = shingles("the service whose own metrics moved most")
    assert not mentions_guide("the service whose own metrics moved most is cart", g,
                              "find the service whose own metrics moved most")
    assert mentions_guide("the service whose own metrics moved most is cart", g, "digest")


def test_class_cap_keeps_a_fixed_subset():
    its = [item(i) for i in range(5)]
    ss = [sample(i, k) for i in range(5) for k in range(2)]
    drops = Counter()
    rows = build_rows(its, ss, per_class_cap=3, drops=drops)
    assert len(rows) == 3 and drops["over_class_cap"] == 2
    assert rows == build_rows(its, list(reversed(ss)), per_class_cap=3)


def test_dev_split_benchmark_wildcard():
    its = [item(i, "rate_limit", bench="genaiops") for i in range(20)] + [item(50 + i, "none", bench="genaiops")
                                                                          for i in range(10)]
    a = dev_split(its, 0.2, {"genaiops:*": 0.05, "genaiops:none": 0.2})
    assert len(a) == 1 + 2


def test_scrub_strips_references_and_keeps_the_rule():
    from inkling_sre.selfdistill import scrub_refs, GUIDE_WORDS
    t = "Hmm. Field notes: cpu or disk both raise CPU. But field notes say BadRequestError is the call site's."
    out = scrub_refs(t)
    assert out == "Hmm. Cpu or disk both raise CPU. But BadRequestError is the call site's."
    assert not GUIDE_WORDS.search(out)
    its = [item(1)]
    ss = [sample(1, k, thinking="Field notes: cart cpu up, memory up 1.4x") for k in range(2)]
    rows = build_rows(its, ss, guides=[GUIDE], scrub=True, copy_check=False)
    assert rows[0]["messages"][1]["reasoning_content"] == "Cart cpu up, memory up 1.4x"


def test_copy_check_off_keeps_restated_rules():
    its = [item(1)]
    t = "cart cpu: under CPU stress memory also creeps up while disk keeps it flat"
    ss = [sample(1, k, thinking=t) for k in range(2)]
    assert build_rows(its, ss, guides=[GUIDE]) == []
    assert len(build_rows(its, ss, guides=[GUIDE], copy_check=False)) == 1
