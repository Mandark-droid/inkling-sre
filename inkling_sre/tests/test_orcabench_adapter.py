import json

from inkling_sre.adapters.orcabench import build_items, gold_components

INCIDENT = {
    "incident_time": "2026-04-19T23:34:36+00:00",
    "feature_flag": "adHighCpu",
    "description": "SECRET-DESCRIPTION",
    "mechanism": "CPULoad spawns threads",
    "symptoms": {
        "metrics": [
            {"metric_family": "container_cpu", "signal_layer": "root_cause",
             "defining_labels": {"container_name": "ad"},
             "variants": [{"type": "spiked", "query": "container_cpu{container_name=\"ad\"}",
                           "onset_utc": "2026-04-19 23:35:00 UTC", "description": "SECRET-VARIANT"}]},
            {"metric_family": "latency", "signal_layer": "propagation",
             "defining_labels": {"service_name": "frontend"},
             "variants": [{"type": "spiked", "query": "latency{service_name=\"frontend\"}",
                           "onset_utc": "2026-04-19 23:36:00 UTC"}]},
        ],
        "logs": [{"name": "ad: adHighCpu enabled", "source": "ad", "description": "SECRET-LOG", "cause": "x"}],
        "traces": [],
        "frontend": [{"symptom_type": "slow_response", "route": "GET /api/data", "description": "SECRET-FE"}],
    },
}


def items(tmp_path):
    p = tmp_path / "d1-c1-adHighCpu-on.json"
    p.write_text(json.dumps(INCIDENT))
    return build_items(p)


def test_gold_and_variants(tmp_path):
    its = items(tmp_path)
    assert len(its) == 4 and len({i["id"] for i in its}) == 4
    assert its[0]["gold"] == [{"component": ["ad"], "reason": "adHighCpu"}]
    assert all(i["split"] == "train" and i["benchmark"] == "orcabench" for i in its)


def test_no_explanations_or_flag_name_in_observations(tmp_path):
    for it in items(tmp_path):
        observed = it["prompt"].split("## Observed signals")[1].split("You are an SRE")[0]
        assert "SECRET" not in it["prompt"]
        assert "adhighcpu" not in observed.lower() and "<flag>" in observed


def test_every_variant_keeps_a_root_cause_signal(tmp_path):
    for it in items(tmp_path):
        assert "container_cpu" in it["prompt"]


def test_gold_components_from_labels_and_flag():
    inc = dict(INCIDENT, feature_flag="kafkaQueueProblems")
    inc["symptoms"] = {"metrics": [{"metric_family": "lag", "signal_layer": "root_cause",
                                    "defining_labels": {"service_name": "fraud-detection"}, "variants": []}]}
    assert gold_components(inc) == ["checkout", "fraud-detection"]
