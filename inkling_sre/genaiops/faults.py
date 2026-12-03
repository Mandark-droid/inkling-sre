"""Faults and decoys. Each changes component parameters of the incident window's state, nothing else.

``severity`` is the share of requests (or minutes, for gauges) the fault touches. A decoy is an unrelated, weaker
change on another component that a reader must not mistake for the root cause.
"""

from inkling_sre.genaiops import catalog as cat


def _cheaper_other(prov, model):
    models = [m[0] for m in cat.PROVIDERS[prov["provider"]][2] if m[0] != model]
    return models[0]


def _priciest_other(prov, model, price):
    best = max((m for m in cat.PROVIDERS[prov["provider"]][2] if m[0] != model), key=lambda m: m[1] + m[2])
    return best[0] if best[1] + best[2] >= 3 * (price[0] + price[1]) else None


def candidates(app, fault):
    """Components the fault can be rooted at in this application."""
    kind = cat.FAULTS[fault]
    out = []
    for cid in app.of_kind(kind):
        n = app.nodes[cid]
        if n.get("standby"):
            continue  # too little traffic for a fault to show
        if fault == "expensive_model_swap":
            prov = app.nodes[n["provider"]]
            if prov["kind"] != "provider" or not _priciest_other(prov, n["model"], n["price"]):
                continue
        if fault == "prompt_cache_invalidation" and n["cache_share"] < 0.3:
            continue
        if fault in ("agent_loop", "wrong_tool_selection"):
            tools = sum(len(app.nodes[s]["tools"]) for s in n.get("servers", []))
            if not n.get("servers") or tools < 2:
                continue
        out.append(cid)
    return out


def apply_fault(app, state, fault, root, sev, rng):
    n = state[root]
    if fault == "rate_limit":
        n["errors"]["RateLimitError"] += sev * rng.uniform(0.75, 0.95)
    elif fault == "provider_outage":
        share = rng.uniform(0.3, 0.7)
        n["errors"]["InternalServerError"] += sev * share * 0.9
        n["errors"]["APIConnectionError"] = n["errors"].get("APIConnectionError", 0.0) + sev * (1 - share) * 0.9
    elif fault == "silent_model_fallback":
        sites = [c for c in app.of_kind("llm") if app.nodes[c]["provider"] == root]
        n["fallback_p"] = sev
        n["fallback_model"] = _cheaper_other(n, app.nodes[sites[0]]["model"])
    elif fault == "expensive_model_swap":
        n["swap_p"] = sev
        n["swap_model"] = _priciest_other(state[n["provider"]], n["model"], n["price"])
    elif fault == "prompt_cache_invalidation":
        n["cache_break_p"] = sev
    elif fault == "context_overflow":
        n["overflow_p"] = sev * 0.8
    elif fault == "agent_loop":
        n["loop_p"] = sev
    elif fault == "wrong_tool_selection":
        n["wrong_tool_p"] = sev
    elif fault == "retrieval_empty":
        n["empty_p"] = sev
    elif fault == "stale_index":
        n["stale_p"] = sev
    elif fault == "vector_db_latency":
        n["slow_p"] = sev
    elif fault == "embedding_mismatch":
        n["swap_p"] = sev
    elif fault == "tool_failure":
        n["err5xx"] += sev * rng.uniform(0.6, 0.85)
    elif fault == "tool_auth_expired":
        n["err401"] = sev * rng.uniform(0.8, 0.95)
    elif fault == "kv_cache_saturation":
        n["kv"] = n["kv"] + (98.5 - n["kv"]) * min(1.0, 0.45 + sev)
        n["waiting"] = n["waiting"] + rng.uniform(8, 30) * (0.4 + sev)
        n["queue_s"] = n["queue_s"] + rng.uniform(1.5, 5.0) * (0.4 + sev)
    elif fault == "gpu_oom":
        n["errors"]["OutOfMemoryError"] = sev * rng.uniform(0.4, 0.6)
        n["oom_mem"] = min(1.0, 0.35 + sev)
    elif fault == "gpu_thermal_throttle":
        n["throttle"] = min(1.0, 0.3 + sev)
    elif fault == "guardrail_false_positive":
        n["fp_p"] = sev
        n["block_new"] = rng.uniform(0.4, 0.7)
    else:
        raise ValueError(fault)


# decoy -> component kind it touches
DECOYS = {
    "traffic_up": "__global__",
    "provider_blip": "provider",
    "snapshot_alias": "provider",
    "prompt_growth": "llm",
    "usage_estimated": "llm",
    "agent_longer": "agent",
    "tool_latency_bump": "mcp",
    "tool_errors_minor": "mcp",
    "vector_latency_bump": "vector_db",
    "index_refresh": "vector_db",
    "gpu_temp_blip": "model_server",
    "eval_overloaded": "guardrail",
    "injection_probe": "guardrail",
}


def decoy_targets(app, decoy, root):
    kind = DECOYS[decoy]
    if kind == "__global__":
        return ["__global__"]
    out = [c for c in app.of_kind(kind) if c != root]
    if decoy == "usage_estimated":
        out = [c for c in out if app.nodes[app.nodes[c]["provider"]]["kind"] == "provider"]
    return out


def apply_decoy(state, decoy, target, rng):
    n = state[target]
    if decoy == "traffic_up":
        n["rate_mult"] *= rng.uniform(1.3, 1.6)
    elif decoy == "provider_blip":
        n["errors"]["InternalServerError"] += rng.uniform(0.01, 0.03)
    elif decoy == "snapshot_alias":
        n["snapshot_p"] = rng.uniform(0.4, 1.0)
        n["snapshot"] = rng.choice(["2024-08-06", "2024-11-20", "2025-01-31", "2025-04-14"])
    elif decoy == "prompt_growth":
        n["in_med"] *= rng.uniform(1.15, 1.3)
    elif decoy == "usage_estimated":
        n["estimated_p"] = rng.uniform(0.4, 1.0)
    elif decoy == "agent_longer":
        n["iter_med"] *= rng.uniform(1.15, 1.3)
    elif decoy == "tool_latency_bump":
        n["lat_mult"] *= rng.uniform(1.3, 1.7)
    elif decoy == "tool_errors_minor":
        n["err5xx"] += rng.uniform(0.01, 0.03)
    elif decoy == "vector_latency_bump":
        n["lat_mult"] *= rng.uniform(1.3, 1.6)
    elif decoy == "index_refresh":
        major, minor = n["version"][1:].split(".")
        n["new_version"] = f"v{major}.{int(minor) + 1}"
        n["refresh_p"] = rng.uniform(0.4, 1.0)
    elif decoy == "gpu_temp_blip":
        n["temp"] += rng.uniform(5, 9)
    elif decoy == "eval_overloaded":
        n["skipped_p"] = rng.uniform(0.2, 0.5)
    elif decoy == "injection_probe":
        n["probe_p"] = rng.uniform(0.01, 0.03)
    else:
        raise ValueError(decoy)
