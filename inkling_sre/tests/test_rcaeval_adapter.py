import numpy as np
import pandas as pd
import pytest

from inkling_sre.adapters.rcaeval import build_item, template

T0 = 1_700_000_600


@pytest.fixture
def case_dir(tmp_path):
    d = tmp_path / "re2ob_cartservice_cpu_1"
    d.mkdir()
    (d / "inject_time.txt").write_text(str(T0))
    rng = np.random.default_rng(0)
    time = np.arange(T0 - 600, T0 + 600)
    cols = {"time": time}
    for svc in ("adservice", "cartservice", "frontend"):
        for m in ("cpu", "mem"):
            cols[f"{svc}_{m}"] = rng.normal(1.0, 0.05, len(time))
    cols["cartservice_cpu"] = np.where(time >= T0, 5.0, 1.0) + rng.normal(0, 0.05, len(time))
    pd.DataFrame(cols).to_parquet(d / "metrics.parquet")
    logs = pd.DataFrame({
        "timestamp": np.concatenate([time[::10], time[time >= T0][::5]]),
        "container_name": ["frontend"] * len(time[::10]) + ["cartservice"] * len(time[time >= T0][::5]),
        "message": ["request started"] * len(time[::10]) + ["timeout after 1234 ms"] * len(time[time >= T0][::5]),
    })
    logs.to_parquet(d / "logs.parquet")
    return d


ROW = {"case": "re2ob_cartservice_cpu_1", "dataset": "RE2-OB", "suite": "RE2", "system": "ob",
       "root_cause_service": "cartservice", "fault": "cpu"}


def test_item_shape_and_gold(case_dir):
    item = build_item(case_dir, ROW, "train")
    assert item["gold"] == [{"component": "cartservice", "reason": "cpu"}]
    assert item["benchmark"] == "rcaeval" and item["split"] == "train"
    assert "cartservice" in item["candidates"]


def test_case_name_never_leaks(case_dir):
    item = build_item(case_dir, ROW, "train")
    assert ROW["case"] not in item["prompt"] and ROW["case"] not in item["id"]


def test_shifted_metric_ranks_first(case_dir):
    prompt = build_item(case_dir, ROW, "train")["prompt"]
    metric_lines = [l for l in prompt.splitlines() if l.startswith("- ") and "->" in l and "z " in l]
    assert metric_lines[0].startswith("- cartservice_cpu")


def test_logs_new_template_shown(case_dir):
    prompt = build_item(case_dir, ROW, "train")["prompt"]
    assert "timeout after <n> ms" in prompt


def test_instructions_list_faults_and_block(case_dir):
    prompt = build_item(case_dir, ROW, "train")["prompt"]
    assert "ROOT_CAUSE_COMPONENT:" in prompt and "FAULT_TYPE:" in prompt and "socket" in prompt


def test_template_masks_numbers_and_ids():
    assert template("user 42 id 3f2a9c1e4b5d6a7f8e9d took 1.5s") == "user <n> id <hex> took <n>s"


def test_template_masks_mixed_ids():
    assert template("product_ids=['1YMWWN1N4O', 'OLJCESPC7Z']") == "product_ids=['<id>', '<id>']"
