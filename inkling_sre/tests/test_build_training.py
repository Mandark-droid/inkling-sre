import pytest

from inkling_sre.build_training import build_grpo, build_sft, merge_whitecircle, select_itbench

ITEMS = [
    {"id": "a", "split": "train", "source": "RCAEval RE1-OB", "prompt": "PA"},
    {"id": "b", "split": "train", "source": "RCAEval RE1-OB", "prompt": "PB"},
    {"id": "e", "split": "eval_in_dist", "source": "RCAEval RE1-OB", "prompt": "PE"},
]


def s(item, i, score, text=None, finish="stop"):
    return {"item_id": item, "sample": i, "score": score, "strict": score == 1.0, "finish_reason": finish,
            "completion": text or f"{item}-{i}", "provider": "p", "model": "m"}


def policy(item, i, score, thinking="T", finish="stop", turn_ok=True):
    return {**s(item, i, score, finish=finish), "reasoning": thinking, "raw": "<raw>", "turn_ok": turn_ok}


def test_sft_keeps_strict_distinct_capped_and_never_eval():
    samples = [s("a", 0, 1.0, "same"), s("a", 1, 1.0, "same"), s("a", 2, 1.0), s("a", 3, 1.0),
               s("b", 0, 0.5), s("b", 1, 1.0, finish="length"), s("e", 0, 1.0)]
    rows = build_sft(ITEMS, samples, [], per_item=2, thinking=False)
    assert [r["item_id"] for r in rows] == ["a", "a"]
    assert rows[0]["messages"] == [{"role": "user", "content": "PA"}, {"role": "assistant", "content": "same"}]
    assert rows[1]["messages"][1]["content"] == "a-2"


def test_sft_trains_teacher_thinking_and_skips_samples_without_it():
    samples = [{**s("a", 0, 1.0), "reasoning": ""}, {**s("a", 1, 1.0), "reasoning": " why "},
               {**s("b", 0, 1.0), "reasoning": "because"}]
    rows = build_sft(ITEMS, samples, [], per_item=2)
    assert [r["item_id"] for r in rows] == ["a", "b"]
    assert rows[0]["messages"][1] == {"role": "assistant", "content": "a-1", "reasoning_content": "why"}
    long = {**samples[2], "usage": {"prompt_tokens": 2000, "completion_tokens": 6000}}
    assert [r["item_id"] for r in build_sft(ITEMS, [samples[1], long], [], 2, max_total_tokens=7400)] == ["a"]


def test_select_itbench_filters_types_and_caps_deterministically():
    rows = [{"id": f"r{i}", "task_type": ("fault_symptoms", "blast_radius")[i % 2]} for i in range(20)]
    a = select_itbench(rows, {"fault_symptoms"}, cap=4)
    assert a == select_itbench(list(reversed(rows)), {"fault_symptoms"}, cap=4)
    assert len(a) == 4 and all(r["task_type"] == "fault_symptoms" for r in a)
    assert len(select_itbench(rows, {"fault_symptoms"}, cap=400)) == 10


def test_sft_appends_itbench():
    it = [{"id": "itbench-x", "messages": [{"role": "user", "content": "q"}], "source": "IBM/ITBench"}]
    rows = build_sft(ITEMS, [], it, per_item=2)
    assert rows[0]["item_id"] == "itbench-x" and rows[0]["source"].startswith("ITBench")


def test_grpo_groups_drop_flat_and_eval():
    samples = [policy("a", 1, 0.5, thinking=""), policy("a", 0, 1.0), policy("b", 0, 0.0), policy("b", 1, 0.0),
               policy("e", 0, 1.0), policy("e", 1, 0.0)]
    rows = build_grpo(ITEMS, samples, keep_flat=False)
    assert [r["id"] for r in rows] == ["a"]
    assert rows[0]["rewards"] == [1.0, 0.5]
    # the whole sampled turn: thinking beside the answer, and no empty thinking segment the model did not write
    assert rows[0]["completions"][0] == [{"role": "assistant", "content": "a-0", "reasoning_content": "T"}]
    assert rows[0]["completions"][1] == [{"role": "assistant", "content": "a-1"}]
    assert rows[0]["prompt"] == [{"role": "user", "content": "PA"}]
    assert len(build_grpo(ITEMS, samples, keep_flat=True)) == 2


def test_grpo_drops_unrenderable_and_refuses_non_raw():
    samples = [policy("a", 0, 1.0), policy("a", 1, 0.0, finish="length"), policy("a", 2, 0.0, turn_ok=False),
               policy("a", 3, 0.5)]
    rows = build_grpo(ITEMS, samples, keep_flat=False)
    assert rows[0]["rewards"] == [1.0, 0.5]
    with pytest.raises(ValueError, match="--raw"):
        build_grpo(ITEMS, [s("a", 0, 1.0), s("a", 1, 0.0)], keep_flat=False)


def test_merge_whitecircle():
    rows = build_grpo(ITEMS, [policy("a", 0, 1.0), policy("a", 1, 0.0)], keep_flat=False)
    scored = [{"completions": rows[0]["completions"], "rewards": [0.0, 1.0]}]
    merged = merge_whitecircle(rows, scored, 0.25)
    assert merged[0]["rewards"] == [1.0, 0.25] and merged[0]["task_rewards"] == [1.0, 0.0]


def test_merge_rejects_mismatch():
    rows = build_grpo(ITEMS, [policy("a", 0, 1.0), policy("a", 1, 0.0)], keep_flat=False)
    with pytest.raises(ValueError):
        merge_whitecircle(rows, [{"completions": [], "rewards": [0, 0]}], 0.25)


def test_flagged_answer_is_replaced_by_the_next_one():
    from inkling_sre.build_training import label_key
    samples = [{**s("a", i, 1.0), "reasoning": "r"} for i in range(3)]
    first = build_sft(ITEMS, samples, [], per_item=1)
    again = build_sft(ITEMS, samples, [], per_item=1, flagged={label_key(first[0])})
    assert len(again) == 1 and label_key(again[0]) != label_key(first[0])


def test_sft_drops_answers_over_the_completion_limit_and_takes_the_next():
    words = lambda t: len(t.split())
    samples = [{**s("a", 0, 1.0, "x " * 5), "reasoning": "w " * 10}, {**s("a", 1, 1.0, "short"), "reasoning": "ok"}]
    rows = build_sft(ITEMS, samples, [], per_item=1, max_completion_tokens=8, count_tokens=words)
    assert [r["messages"][1]["content"] for r in rows] == ["short"]


def test_sft_labeled_only_skips_answers_the_labeler_never_saw():
    import zlib
    samples = [{**s("a", 0, 1.0, "one"), "reasoning": "r"}, {**s("a", 1, 1.0, "two"), "reasoning": "r"}]
    seen = {f"a#{zlib.crc32(b'two'):08x}"}
    rows = build_sft(ITEMS, samples, [], per_item=2, labeled=seen)
    assert [r["messages"][1]["content"] for r in rows] == ["two"]


def test_sft_shortest_keeps_the_shortest_and_a_second_only_on_hard_items_within_the_ratio():
    words = lambda n: " ".join(["w"] * n)
    count = lambda t: len(t.split())
    easy = [s("a", i, 1.0, words(n)) for i, n in enumerate((30, 10, 12))]          # pass rate 1.0: one row
    hard = [s("b", 0, 1.0, words(20)), s("b", 1, 1.0, words(25)), s("b", 2, 0.0), s("b", 3, 0.0), s("b", 4, 0.0)]
    rows = build_sft(ITEMS, easy + hard, [], per_item=2, thinking=False, select="shortest", count_tokens=count)
    assert [(r["item_id"], count(r["messages"][1]["content"])) for r in rows] == [("a", 10), ("b", 20), ("b", 25)]
    far = hard[:1] + [s("b", 1, 1.0, words(40))] + hard[2:]                           # 40 > 1.3 x 20: dropped
    rows = build_sft(ITEMS, far, [], per_item=2, thinking=False, select="shortest", count_tokens=count)
    assert [count(r["messages"][1]["content"]) for r in rows] == [20]
    rows = build_sft(ITEMS, easy + far, [], per_item=2, thinking=False, select="shortest", count_tokens=count,
                     second_below=1.01, second_ratio=2.0)                              # every item, up to 2x
    assert [(r["item_id"], count(r["messages"][1]["content"])) for r in rows] == [("a", 10), ("a", 12), ("b", 20),
                                                                                  ("b", 40)]


def test_sft_quality_drops_answers_failing_the_rules_and_counts_why():
    from collections import Counter
    items = [{**ITEMS[0], "benchmark": "rcaeval", "candidates": ["cart"], "gold": [{"component": "cart"}]}]
    good = s("a", 0, 1.0, "cart CPU rose.\nROOT_CAUSE_COMPONENT: cart\nFAULT_TYPE: cpu")
    late = s("a", 1, 1.0, "ROOT_CAUSE_COMPONENT: cart\nFAULT_TYPE: cpu\nAlso check the cache later.")
    drops = Counter()
    rows = build_sft(items, [late, good], [], per_item=2, thinking=False, quality_vocab={}, drops=drops)
    assert [r["messages"][1]["content"] for r in rows] == [good["completion"]]
    assert drops["answer_block_not_last"] == 1


def test_grpo_reward_v2_caps_long_answers_on_items_the_policy_solves():
    item = {"id": "rcaeval-x", "split": "train", "benchmark": "rcaeval", "prompt": "cart CPU rose",
            "gold": [{"component": "cart", "reason": "cpu"}], "candidates": ["cart", "front"]}
    right = "cart CPU rose.\nROOT_CAUSE_COMPONENT: cart\nFAULT_TYPE: cpu"
    wrong = "front errors.\nROOT_CAUSE_COMPONENT: front\nFAULT_TYPE: cpu"

    def smp(i, text, strict, tokens):
        return {**policy("rcaeval-x", i, 1.0 if strict else 0.0), "completion": text, "strict": strict,
                "usage": {"completion_tokens": tokens}}
    # 3 of 4 right: the item is easy (rate 0.75 > 0.5), so the 1,500-token cap applies and the long right answer
    # earns nothing
    samples = [smp(0, right, True, 400), smp(1, right, True, 2000), smp(2, right, True, 500), smp(3, wrong, False, 300)]
    row = build_grpo([item], samples, keep_flat=False, reward="v2")[0]
    assert row["rewards"] == [1.0, 0.0, 1.0, 0.0]
    assert build_grpo([item], samples, keep_flat=False)[0]["rewards"] == [1.0, 1.0, 1.0, 0.0]


def dpo_sample(item, i, strict, tokens, finish="stop", turn_ok=True, prompt_tokens=100):
    return {**policy(item, i, 1.0 if strict else 0.0, finish=finish, turn_ok=turn_ok), "strict": strict,
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": tokens}}


def test_dpo_pairs_shortest_right_against_longest_wrong_and_long_right():
    from inkling_sre.build_training import build_dpo
    samples = [dpo_sample("a", 0, True, 900), dpo_sample("a", 1, True, 300), dpo_sample("a", 2, False, 500),
               dpo_sample("a", 3, False, 700),
               # b: right answers of similar length, no wrong one -> no pair
               dpo_sample("b", 0, True, 300), dpo_sample("b", 1, True, 400),
               # eval items never pair
               dpo_sample("e", 0, True, 100), dpo_sample("e", 1, False, 900)]
    rows, meta = build_dpo(ITEMS, samples, max_total_tokens=7000)
    assert [(m["kind"], m["chosen_sample"], m["rejected_sample"]) for m in meta] == [
        ("right_vs_wrong", 1, 3), ("short_vs_long", 1, 0)]
    assert rows[0]["prompt"] == [{"role": "user", "content": "PA"}]
    assert rows[0]["chosen"] == [{"role": "assistant", "content": "a-1", "reasoning_content": "T"}]
    assert rows[0]["rejected"][0]["content"] == "a-3"
    assert set(rows[0]) == {"prompt", "chosen", "rejected", "reasoning_effort"}


def test_dpo_never_uses_cut_or_unsplit_turns_and_drops_over_long_pairs():
    from collections import Counter

    from inkling_sre.build_training import build_dpo
    samples = [dpo_sample("a", 0, True, 300), dpo_sample("a", 1, False, 4096, finish="length"),
               dpo_sample("a", 2, False, 800, turn_ok=False),
               dpo_sample("b", 0, True, 300), dpo_sample("b", 1, False, 6000)]
    drops = Counter()
    rows, meta = build_dpo(ITEMS, samples, max_total_tokens=5000, drops=drops)
    assert rows == [] and meta == []
    assert drops["unfinished or unsplit turn"] == 2 and drops["pair over max_total_tokens"] == 1
    with pytest.raises(ValueError, match="--raw"):
        build_dpo(ITEMS, [s("a", 0, 1.0)], 7000)


def test_pick_items_caps_per_benchmark_mixed_first_train_only():
    from inkling_sre.build_training import pick_items
    items = [{"id": f"r{i}", "benchmark": "rcaeval", "split": "train"} for i in range(5)] + \
            [{"id": "o1", "benchmark": "openrca", "split": "train"}, {"id": "o2", "benchmark": "openrca", "split": "eval"}]
    samples = [{"item_id": "r3", "strict": True}, {"item_id": "r3", "strict": False},
               {"item_id": "r1", "strict": True}, {"item_id": "r1", "strict": True}]
    out = pick_items(items, samples, {"rcaeval": 2})
    assert [it["id"] for it in out if it["benchmark"] == "rcaeval"][0] == "r3"
    assert len([it for it in out if it["benchmark"] == "rcaeval"]) == 2
    assert [it["id"] for it in out if it["benchmark"] == "openrca"] == ["o1"]
    assert out == pick_items(list(reversed(items)), samples, {"rcaeval": 2})


def test_grpo_v2_white_circle_term_splits_an_all_correct_group_and_needs_every_verdict():
    from collections import Counter

    from inkling_sre.build_training import wc_key
    item = {"id": "rcaeval-x", "split": "train", "benchmark": "rcaeval", "prompt": "cart CPU rose",
            "gold": [{"component": "cart", "reason": "cpu"}], "candidates": ["cart", "front"]}
    right = "cart CPU rose.\nROOT_CAUSE_COMPONENT: cart\nFAULT_TYPE: cpu"

    def smp(i):
        return {**policy("rcaeval-x", i, 1.0), "completion": right, "strict": True, "usage": {"completion_tokens": 300}}
    samples = [smp(i) for i in range(4)]
    # all four right and equally short: flat without White Circle
    assert build_grpo([item], samples, keep_flat=False, reward="v2") == []
    pols = ["p1", "p2", "p3", "p4", "p5"]
    clean, padded = {p: False for p in pols}, {**{p: False for p in pols}, **{p: True for p in pols[:3]}}
    wc = {wc_key(samples[0]): clean, wc_key(samples[1]): padded, wc_key(samples[2]): clean, wc_key(samples[3]): clean}
    rows = build_grpo([item], samples, keep_flat=False, reward="v2", wc=wc, wc_policies=pols)
    assert len(rows) == 1
    r = rows[0]["rewards"]
    assert r[0] == r[2] == r[3] > r[1]
    drops = Counter()
    del wc[wc_key(samples[3])]
    assert build_grpo([item], samples, keep_flat=False, reward="v2", wc=wc, wc_policies=pols, drops=drops) == []
    assert drops["strict sample without a White Circle verdict"] == 1
    with pytest.raises(ValueError):
        build_grpo([item], samples, keep_flat=False, reward="score", wc=wc, wc_policies=pols)


def test_grpo_guided_turns_join_the_plain_group_scrubbed_or_dropped():
    from collections import Counter
    g = lambda i, score, thinking: {**policy("b", i, score, thinking=thinking), "guide": "g.txt"}
    samples = [policy("b", 0, 0.5), policy("b", 1, 0.5),
               g(10, 1.0, "Field notes: disk I/O rises while memory stays flat. So disk."),
               g(11, 1.0, "The guide says disk.")]
    drops = Counter()
    rows = build_grpo(ITEMS, samples, keep_flat=False, drops=drops)
    assert rows[0]["rewards"] == [0.5, 0.5, 1.0]
    assert rows[0]["completions"][2][0]["reasoning_content"] == "Disk I/O rises while memory stays flat. So disk."
    assert rows[0]["prompt"] == [{"role": "user", "content": "PB"}]
    assert drops["guided turn names the guide"] == 1
