"""A fixed rule set that reads only the view (what the digest shows) and names a root cause.

Used two ways by the builder: the planted fault's own rule must fire on its component (the fault is visible), and the
whole rule set must name the planted answer (the item is solvable from the digest alone; an item whose decoys make
another answer look at least as strong is dropped). A strength of 1.0 is the firing threshold.
"""

from inkling_sre.genaiops import catalog as cat

PROVIDER_ERRORS = ("InternalServerError", "APIConnectionError", "APITimeoutError")


def _d(c, key, sub=None):
    b, i = c["base"].get(key), c["inc"].get(key)
    if sub is not None:
        b, i = (b or {}).get(sub, 0.0), (i or {}).get(sub, 0.0)
    return (i or 0.0) - (b or 0.0)


def _ratio(c, key):
    b, i = c["base"].get(key), c["inc"].get(key)
    if not b or i is None:
        return 1.0
    return i / b


def _row(view, cid, key):
    for r in view["attrs"]:
        if r["cid"] == cid and r["key"] == key:
            return r
    return None


def _version(v):
    try:
        major, minor = v.lstrip("v").split(".")
        return int(major), int(minor)
    except ValueError:
        return None


def strength(app, view, cid, fault) -> float:
    c = view["components"][cid]
    if fault == "rate_limit":
        return _d(c, "errors", "RateLimitError") / 0.08
    if fault == "provider_outage":
        return sum(_d(c, "errors", e) for e in PROVIDER_ERRORS) / 0.08
    if fault == "silent_model_fallback":
        row = _row(view, cid, "gen_ai.router.requested_model")
        unset_drop = (row["base"].get("(unset)", 0) - row["inc"].get("(unset)", 0)) if row else 0.0
        return unset_drop / 0.1
    if fault == "expensive_model_swap":
        row = _row(view, cid, "gen_ai.request.model")
        if not row or _ratio(c, "cost") < 1.3:
            return 0.0
        return row["tv"] / 0.1
    if fault == "prompt_cache_invalidation":
        if _ratio(c, "in_tok") > 1.3:
            return 0.0
        return -_d(c, "cache_share") / 0.1
    if fault == "context_overflow":
        return _d(c, "errors", "BadRequestError") / 0.06
    if fault == "agent_loop":
        return min(_d(c, "budget_util") / 0.2, _d(c, "tool_repeat") / 0.15)
    if fault == "wrong_tool_selection":
        return _d(c, "tool_wrong") / 0.08
    if fault == "retrieval_empty":
        return -_d(c, "scored") / 0.1
    if fault == "stale_index":
        row = _row(view, cid, "rag.corpus.version")
        if not row:
            return 0.0
        base_mode = max(row["base"], key=row["base"].get)
        bv = _version(base_mode)
        older = sum(v for k, v in row["inc"].items() if bv and _version(k) and _version(k) < bv)
        return older / 0.1
    if fault == "vector_db_latency":
        return (_ratio(c, "p95") - 1.0) / 1.0
    if fault == "embedding_mismatch":
        best = 0.0
        for vdb in app.of_kind("vector_db"):
            if not _uses(app, cid, vdb):
                continue
            row = _row(view, vdb, "rag.embedding.model_match")
            if row:
                best = max(best, (row["inc"].get("false", 0) - row["base"].get("false", 0)) / 0.1)
        return best
    if fault == "tool_failure":
        return sum(_d(c, "errors", e) for e in ("http 500", "http 502", "http 503", "TimeoutError")) / 0.08
    if fault == "tool_auth_expired":
        return _d(c, "errors", "http 401") / 0.08
    if fault == "kv_cache_saturation":
        if _d(c, "errors", "OutOfMemoryError") > 0.03:
            return 0.0
        return min((c["inc"].get("kv", 0) - 0.85) / 0.05, (_ratio(c, "queue") - 1.0) / 2.0)
    if fault == "gpu_oom":
        return _d(c, "errors", "OutOfMemoryError") / 0.05
    if fault == "gpu_thermal_throttle":
        return _d(c, "throttle") / 0.15
    if fault == "guardrail_false_positive":
        return _d(c, "blocked") / 0.08
    raise ValueError(fault)


def _uses(app, embedder, vdb):
    """Whether the embedder feeds the vector store (they are wired as a pair)."""
    wired = [app.wiring.get("emb"), app.wiring.get("vdb")]
    pairs = [tuple(wired)] if wired[0] else []
    for key in ("retrieval",):
        if app.wiring.get(key):
            pairs.append(tuple(app.wiring[key]))
    for cid in app.of_kind("agent"):
        if app.nodes[cid].get("retrieval"):
            pairs.append(tuple(app.nodes[cid]["retrieval"]))
    return (embedder, vdb) in pairs


def scores(app, view):
    out = []
    for fault, kind in cat.FAULTS.items():
        for cid in app.of_kind(kind):
            out.append((strength(app, view, cid, fault), cid, fault))
    out.sort(key=lambda x: (-x[0], x[1], x[2]))
    return out


def answer(app, view):
    """(component, fault, margin): the strongest firing rule, or none; margin to the runner-up."""
    ranked = scores(app, view)
    top = ranked[0]
    if top[0] < 1.0:
        return cat.NONE, cat.NONE, 1.0 - top[0]
    return top[1], top[2], top[0] - ranked[1][0]
