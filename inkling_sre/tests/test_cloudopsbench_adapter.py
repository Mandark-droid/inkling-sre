"""Tests for the Cloud-OpsBench adapter: an answer-blind digest from a Kubernetes snapshot."""

from inkling_sre.adapters import cloudopsbench as cob

NS = "boutique"
PODS = ("NAME                         READY   STATUS    RESTARTS   AGE\n"
        "cartservice-79b49f5555-h95zb  1/1     Running   0          93s\n"
        "frontend-657dd795f-sxzfc      {fr}     {st}   0          93s\n")


def deploy(addr="redis-cart:6379"):
    return f"Name: cartservice\nReplicas: 1 desired | 1 updated\n    Environment:\n      REDIS_ADDR:  {addr}\n"


def snapshot(addr="redis-cart:6379", frontend="1/1", status="Running", node="Taints: <none>"):
    return {
        f"kubectl get pods -n {NS}": PODS.format(fr=frontend, st=status),
        f"kubectl get deployments -n {NS}": "NAME READY\ncartservice 1/1\nfrontend 1/1\n",
        f"kubectl describe deployments cartservice -n {NS}": deploy(addr),
        f"kubectl describe nodes worker-01 -n {NS}": f"Name: worker-01\n{node}\n",
        f"kubectl describe pods frontend-657dd795f-sxzfc -n {NS}":
            "Status: Pending\nEvents:\n  Type  Reason  Age  From  Message\n  ----  ----  ----  ----  ----\n"
            "  Warning  FailedScheduling  70s  default-scheduler  0/4 nodes are available",
    }


def case(states, fault_object="app/cartservice", root_cause="service_env_var_address_mismatch"):
    return {"metadata": {"namespace": NS, "query": "Partial Service Unreachability.", "difficulty": "easy",
                         "result": {"fault_object": fault_object, "root_cause": root_cause, "fault_taxonomy": "x"}},
            "states": states, "logs": {"cartservice": ["Error: can't access cart storage at redis-cart"],
                                       "cartservice.previous": []},
            "alert": {}, "metrics": ""}


def baseline_with(target):
    return cob.build_baseline([snapshot() for _ in range(20)] + [target])


def test_drift_shows_the_changed_line_both_ways():
    target = snapshot(addr="redis-cart-invalid:6379")
    lines = cob.drift_section(target, baseline_with(target))
    assert "deployments cartservice:" in lines
    assert "  + REDIS_ADDR: redis-cart-invalid:6379" in lines
    assert "  - REDIS_ADDR: redis-cart:6379" in lines


def test_no_drift_on_a_usual_snapshot():
    target = snapshot()
    assert cob.drift_section(target, baseline_with(target))[-1] == "- none"


def test_unhealthy_pods_get_their_events():
    lines, unhealthy = cob.pod_section(snapshot(frontend="0/1", status="Pending"), NS)
    assert unhealthy == ["frontend-657dd795f-sxzfc"]
    details = cob.pod_details(snapshot(frontend="0/1", status="Pending"), unhealthy, NS)
    assert any("FailedScheduling" in l for l in details)


def test_item_lists_workloads_namespace_and_nodes_and_hides_the_answer():
    target = snapshot(addr="redis-cart-invalid:6379")
    item = cob.build_item("boutique/service/1", case(target), baseline_with(target), ["a_label", "b_label"])
    assert item["candidates"] == ["app/cartservice", "app/frontend", "namespace/boutique", "node/worker-01"]
    assert item["gold"] == [{"component": "app/cartservice", "reason": "service_env_var_address_mismatch"}]
    assert item["benchmark"] == "cloudopsbench" and item["id"].startswith("cloudopsbench-")
    digest = item["prompt"].split("\n\nYou are an SRE")[0]
    assert "service_env_var_address_mismatch" not in digest and "boutique/service" not in item["prompt"]
    assert "Fault labels: a_label, b_label" in item["prompt"]


def test_fault_object_missing_from_snapshot_is_an_error():
    target = snapshot()
    try:
        cob.build_item("k", case(target, fault_object="app/ghost"), baseline_with(target), ["x"])
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_info_log_lines_are_not_errors():
    lines = cob.log_section({"svc": ['{"severity":"info","message":"Stats enabled, but temporarily unavailable"}',
                                     '{"severity":"error","message":"dial tcp: connection refused"}']})
    assert any("connection refused" in l for l in lines)
    assert not any("Stats enabled" in l for l in lines)


def test_scrub_masks_addresses():
    ip, email = ".".join(["172", "20", "1", "5"]), "@".join(["a", "example.com"])  # no literal address in the repo
    assert cob.scrub(f"pod at {ip}:7070 mailed {email}") == "pod at <ip>:7070 mailed <email>"
