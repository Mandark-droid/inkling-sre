from datetime import datetime

import pandas as pd
import pytest

from inkling_sre.adapters.openrca import (TASK_FIELDS, TZ, build_item, instructions, load_logs, load_metrics,
                                          load_traces, parse_gold, parse_window)
from inkling_sre.reward import score
from inkling_sre.splits import split_openrca


def test_parse_window_formats():
    s, e = parse_window("During the specified time range of April 11, 2020, from 00:00 to 00:30, there was one failure.")
    assert (s, e) == (datetime(2020, 4, 11, 0, 0, tzinfo=TZ), datetime(2020, 4, 11, 0, 30, tzinfo=TZ))
    s, e = parse_window("On March 4, 2021, between 14:30 and 15:00, two failures occurred.")
    assert s.hour == 14 and e.minute == 0 and e.hour == 15
    s, e = parse_window("On May 29, 2020, from 23:30 to 00:00, one failure.")
    assert e.day == 30 and (e - s).total_seconds() == 1800


def test_parse_gold_single_and_multi():
    assert parse_gold("The only predicted root cause reason is CPU fault\n") == [{"reason": "CPU fault"}]
    sp = ("The 1-th root cause occurrence time is within 1 minutes (i.e., <=1min) of 2021-03-04 14:35:00\n"
          "The 1-th predicted root cause component is Tomcat01\n"
          "The 2-th root cause occurrence time is within 1 minutes (i.e., <=1min) of 2021-03-04 14:50:00\n"
          "The 2-th predicted root cause component is Mysql02 \n")
    assert parse_gold(sp) == [{"time": "2021-03-04 14:35:00", "component": "Tomcat01"},
                              {"time": "2021-03-04 14:50:00", "component": "Mysql02"}]


def test_instructions_ask_only_the_task_fields():
    text = instructions("telecom", "task_4", 2)
    assert "ROOT_CAUSE_TIME" in text and "FAULT_TYPE" in text and "ROOT_CAUSE_COMPONENT" not in text
    assert "2 failures" in text and "Candidate reasons" in text and "Candidate components" not in text


def _day(tmp_path):
    """Two hours of 1-minute metrics for two containers; docker_002's CPU jumps at 01:40 and holds."""
    d = tmp_path / "telemetry" / "2020_04_11"
    (d / "metric").mkdir(parents=True)
    (d / "trace").mkdir()
    t0 = int(datetime(2020, 4, 11, 0, 30, tzinfo=TZ).timestamp())
    rows, spans = [], []
    for k in range(120):
        ts = t0 + 60 * k
        for c in ("docker_001", "docker_002"):
            cpu = 95.0 if c == "docker_002" and 70 <= k < 78 else 2.0 + (k % 3)
            rows.append((1, "container_cpu_used", "x", ts * 1000, cpu, c))
        for c in ("docker_001", "docker_002"):
            slow = c == "docker_002" and 70 <= k < 78
            for j in range(5):
                spans.append(("LOCAL", ts * 1000 + j, 300.0 if slow else 10.0 + j, True, "t", "i", "p", c, "", "s"))
    pd.DataFrame(rows, columns=["itemid", "name", "bomc_id", "timestamp", "value", "cmdb_id"]).to_csv(
        d / "metric" / "metric_container.csv", index=False)
    pd.DataFrame(spans, columns=["callType", "startTime", "elapsedTime", "success", "traceId", "id", "pid", "cmdb_id",
                                 "dsName", "serviceName"]).to_csv(d / "trace" / "trace_span.csv", index=False)
    return {"metrics": load_metrics(d), "traces": load_traces(d), "logs": pd.DataFrame(columns=["ts", "cmdb_id", "tpl"])}


def test_build_item_finds_the_fault_and_scores(tmp_path):
    day = _day(tmp_path)
    q = {"task_index": "task_7",
         "instruction": "On April 11, 2020, from 01:30 to 02:00, there was one failure. Find time, component, reason.",
         "scoring_points": ("The only root cause occurrence time is within 1 minutes (i.e., <=1min) of "
                            "2020-04-11 01:40:00\nThe only predicted root cause component is docker_002\n"
                            "The only predicted root cause reason is CPU fault\n")}
    item = build_item("Telecom", 3, q, day, "train")
    assert item["benchmark"] == "openrca" and item["system"] == "telecom" and item["task"] == "task_7"
    metrics = item["prompt"].split("## Metrics")[1].split("##")[0]
    first = [l for l in metrics.splitlines() if l.startswith("- ")][0]
    assert first.startswith("- docker_002 container:container_cpu_used") and "first moves 01:40:00" in first
    assert "component docker_002: p90" in item["prompt"]
    assert "2020-04-11 01:40:00" not in item["prompt"] and "Candidate components" in item["prompt"]
    good = "ROOT_CAUSE_TIME: 2020-04-11 01:40:30\nROOT_CAUSE_COMPONENT: docker_002\nFAULT_TYPE: CPU fault"
    assert score(item, good)["score"] == 1.0
    assert score(item, good.replace("docker_002", "docker_001"))["score"] == pytest.approx(2 / 3)


def test_build_item_rejects_mismatched_task(tmp_path):
    q = {"task_index": "task_1", "instruction": "On April 11, 2020, from 01:30 to 02:00, one failure.",
         "scoring_points": "The only predicted root cause reason is CPU fault\n"}
    with pytest.raises(ValueError):
        build_item("Telecom", 0, q, {}, "train")


def test_split_openrca_keeps_shared_failures_together_and_holds_out_market():
    qs = []
    for i in range(60):  # 30 failures, each asked twice (two tasks over the same window)
        qs.append({"key": f"Telecom/{i}", "system": "telecom", "task": "task_1", "failures": [f"T/{i // 2}"]})
    qs.append({"key": "Telecom/60", "system": "telecom", "task": "task_3", "failures": ["T/0", "T/1"]})
    for i in range(100):
        qs.append({"key": f"Market/cloudbed-1/{i}", "system": "market", "task": f"task_{1 + i % 7}",
                   "failures": [f"M/{i}"]})
    out = split_openrca(qs)
    train, ev = set(out["train"]), set(out["eval_in_dist"])
    assert not train & ev and len(train) + len(ev) == 61 and ev
    assert {"Telecom/0", "Telecom/1", "Telecom/2", "Telecom/3", "Telecom/60"} <= train or \
        {"Telecom/0", "Telecom/1", "Telecom/2", "Telecom/3", "Telecom/60"} <= ev
    for i in range(0, 60, 2):
        assert (f"Telecom/{i}" in ev) == (f"Telecom/{i + 1}" in ev)
    assert all(k.startswith("Market") for k in out["eval_heldout_system"] + out["unused_heldout_system"])
    assert 75 <= len(out["eval_heldout_system"]) <= 85
    assert split_openrca(qs) == out
    assert set(TASK_FIELDS) == {f"task_{i}" for i in range(1, 8)}


def test_load_logs_keeps_only_spans_and_templates(tmp_path):
    d = tmp_path / "day"
    (d / "log").mkdir(parents=True)
    pd.DataFrame({"log_id": ["a", "b", "c"], "timestamp": [100, 200, 300], "cmdb_id": ["Tomcat01"] * 3,
                  "log_name": ["gc"] * 3, "value": ["took 12 ms", "took 15 ms", "took 99 ms"]}).to_csv(
        d / "log" / "log_service.csv", index=False)
    pd.DataFrame({"timestamp": [150], "cmdb_id": ["x"], "value": ["proxy"]}).to_csv(d / "log" / "log_proxy.csv",
                                                                                    index=False)
    logs = load_logs(d, [(150, 250)])
    assert logs["ts"].tolist() == [200] and logs["tpl"].tolist() == ["took <n> ms"]
    assert len(load_logs(d)) == 3


def test_build_scripts_import():
    import inkling_sre.build_openrca  # noqa: F401
    import inkling_sre.build_rcaeval  # noqa: F401
