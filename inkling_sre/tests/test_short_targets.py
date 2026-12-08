from inkling_sre.short_targets import balance, build, evidence, genaiops_items, label_row

PROMPT = ("# Incident\n## Metrics (median before -> median after)\n- adservice_latency-90: 0.004 -> 0.168 (z 999.0)\n"
          "- frontend-external_latency-90: 0.04 -> 0.27 (z 238.4)\n- adservice_mem: 4.14e+07 -> 4.29e+07 (z 2.4)\n"
          "- frontend_cpu: 1 -> 2 (z 1.0)\nLargest shift per component: adservice 999.0\n")


def item(i, reason="loss", component="adservice"):
    return {"id": i, "benchmark": "rcaeval", "prompt": PROMPT, "gold": [{"component": component, "reason": reason}]}


def test_evidence_quotes_only_that_components_lines():
    assert evidence(PROMPT, "adservice") == ("Largest shifts on adservice: latency-90 0.004 -> 0.168 (z 999.0); "
                                             "mem 4.14e+07 -> 4.29e+07 (z 2.4).")
    assert evidence(PROMPT, "frontend") == "Largest shifts on frontend: cpu 1 -> 2 (z 1.0)."
    assert evidence(PROMPT, "redis") == "None of redis's metrics is among the largest shifts."


def test_label_row_ends_with_the_benchmark_answer():
    messages = label_row(item("x"))["messages"]
    assert messages[0] == {"role": "user", "content": PROMPT}
    assert messages[1]["content"].startswith("Largest shifts on adservice:")
    assert messages[1]["content"].endswith("\n\nROOT_CAUSE_COMPONENT: adservice\nFAULT_TYPE: loss")


def test_balance_lifts_small_classes_up_to_three_copies_and_drops_nothing():
    items = [item(f"a{i}", "a") for i in range(9)] + [item("b0", "b"), item("b1", "b")]
    out = [i["id"] for i in balance(items, target=9, classes=("a", "b"))]
    assert sorted(out) == sorted([f"a{i}" for i in range(9)] + ["b0"] * 3 + ["b1"] * 3)
    assert [i["id"] for i in balance(items, target=9, classes=("a",))].count("b0") == 1


def test_generated_incidents_are_the_same_every_time():
    first = genaiops_items(healthy=3, faulty=3)
    again = genaiops_items(healthy=3, faulty=3)
    assert [i["prompt"] for i in first] == [i["prompt"] for i in again]
    assert [i["gold"][0]["reason"] == "none" for i in first] == [True] * 3 + [False] * 3


def test_build_orders_metric_rows_then_generated_then_worked_turns():
    generated = {"g1": {"id": "g1", "prompt": "healthy", "gold": [{"component": "none", "reason": "none"}]}}
    turns = [{"messages": [{"role": "user", "content": "q"},
                           {"role": "assistant", "reasoning_content": "because", "content": "ROOT_CAUSE_TIME: x"}]}]
    rows = build([item("r2"), item("r1")], generated, {"rcaeval": ["r1", "r2"], "genaiops": ["g1"]}, turns, target=2)
    assert [r["messages"][0]["content"] for r in rows] == [PROMPT, PROMPT, "healthy", "q"]
    assert rows[2]["messages"][1]["content"] == "ROOT_CAUSE_COMPONENT: none\nFAULT_TYPE: none"
    assert rows[3]["messages"][1] == {"role": "assistant", "content": "because\n\nROOT_CAUSE_TIME: x"}
