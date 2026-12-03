"""What a reader of the telemetry can see: per-component span statistics, metric series as the instrumentation
records them, categorical span attributes whose distribution changed, events, and a few example traces. The digest
renders this view and the rule-based checker reads only this view, never the injected fault.

Metrics follow the package: LLM latency, request and error counters are dimensioned by ``operation`` (the span name)
and ``error_type`` only; cost by ``model``; inference token counters by model and server address, and only for
provider-reported usage; MCP tool calls and vector-store queries have spans but no metrics.
"""

import json
import math
from collections import Counter, defaultdict
from statistics import median

from inkling_sre.genaiops import catalog as cat

LLM_SPANS = {v[1] for v in cat.PROVIDERS.values()} | {"openai.embeddings"}
CAT_KEYS = ["gen_ai.request.model", "gen_ai.response.model", "gen_ai.router.requested_model",
            "gen_ai.response.finish_reasons", "gen_ai.usage.token_count_estimated",
            "gen_ai.usage.cost.pricing_source", "gen_ai.embeddings.dimension.count", "rag.embedding.model",
            "rag.embedding.model_match", "rag.embedding.dim", "rag.corpus.version", "rag.answer.refused",
            "mcp.error.http_status", "mcp.error.jsonrpc_code", "mcp.tool_selection.correct",
            "mcp.identifier.hallucinated", "evaluation.blocked", "evaluation.config.fingerprint", "evaluation.skipped"]
PROVIDER_KEYS = {"gen_ai.response.model", "gen_ai.router.requested_model"}
# Keys also set on failed spans; every other key is read over successful spans only (a failed call has no response).
ANY_STATUS_KEYS = {"gen_ai.request.model", "mcp.error.http_status", "mcp.error.jsonrpc_code",
                   "mcp.tool_selection.correct", "mcp.identifier.hallucinated", "evaluation.blocked",
                   "evaluation.config.fingerprint", "evaluation.skipped"}
UNSET = "(unset)"


def _q(values, q):
    if not values:
        return None
    v = sorted(values)
    return v[min(len(v) - 1, int(q * len(v)))]


def _mean(values):
    return sum(values) / len(values) if values else None


def _detail(span):
    a = span["attrs"]
    if "mcp.error.http_status" in a:
        return f"http {a['mcp.error.http_status']}"
    if "mcp.error.jsonrpc_code" in a:
        return f"jsonrpc {a['mcp.error.jsonrpc_code']}"
    return span["etype"]


def _stats(spans, kind, app, cid):
    s = {"calls": len(spans)}
    if not spans:
        return s
    errs = [x for x in spans if not x["ok"]]
    s["err"] = len(errs) / len(spans)
    s["errors"] = {k: v / len(spans) for k, v in Counter(_detail(x) for x in errs).items()}
    durs = [x["dur"] for x in spans]
    s["p50"], s["p95"] = _q(durs, 0.5), _q(durs, 0.95)
    ok = [x for x in spans if x["ok"]]
    a = [x["attrs"] for x in ok]
    if kind in ("llm", "provider", "model_server"):
        tok_in = [x["gen_ai.usage.input_tokens"] for x in a if "gen_ai.usage.input_tokens" in x]
        tok_out = [x["gen_ai.usage.output_tokens"] for x in a if "gen_ai.usage.output_tokens" in x]
        s["in_tok"], s["out_tok"] = _mean(tok_in), _mean(tok_out)
        if tok_in and kind != "model_server":
            s["cache_share"] = sum(x.get("gen_ai.usage.cache_read.input_tokens", 0) for x in a) / max(1, sum(tok_in))
        costs = [x["gen_ai.usage.cost.total"] for x in a if "gen_ai.usage.cost.total" in x]
        s["cost"] = _mean(costs)
        ttft = [x.get("gen_ai.server.time_to_first_token", x.get("gen_ai.latency.time_to_first_token")) for x in a]
        s["ttft"] = _q([t for t in ttft if t is not None], 0.5)
        tpot = [x["gen_ai.server.time_per_output_token"] for x in a if "gen_ai.server.time_per_output_token" in x]
        s["tpot"] = _q(tpot, 0.5)
        queue = [x["gen_ai.latency.time_in_queue"] for x in a if "gen_ai.latency.time_in_queue" in x]
        s["queue"] = _q(queue, 0.5)
        refused = [x["rag.answer.refused"] for x in a if "rag.answer.refused" in x]
        s["refused"] = _mean([float(r) for r in refused])
    elif kind == "vector_db":
        s["docs"] = _mean([x.get("retrieval.document_count", 0) for x in a])
        s["score_max"] = _mean([x["rag.result.score_max"] for x in a if "rag.result.score_max" in x])
        s["scored"] = _mean([float("rag.result.score_max" in x) for x in a])
    elif kind == "agent":
        consumed = [x["attrs"].get("gen_ai.agent.iteration_budget.consumed") for x in spans]
        consumed = [c for c in consumed if c is not None]
        s["iters"] = _mean(consumed)
        budget = app.nodes[cid].get("iter_budget")
        s["budget_util"] = _mean([c / budget for c in consumed]) if budget and consumed else None
        s["tokens"] = _mean([x["attrs"].get("gen_ai.agent.token_budget.consumed", 0) for x in spans])
    elif kind == "guardrail":
        s["blocked"] = len([x for x in spans if x["etype"] == "PolicyViolationError"]) / len(spans)
        s["skipped"] = _mean([float("evaluation.skipped" in x["attrs"]) for x in spans])
    return s


def _component_spans(app, spans):
    by = defaultdict(list)
    for x in spans:
        if x["cid"] == "app":
            continue
        by[x["cid"]].append(x)
        if x["prov"]:
            if x["etype"] != "PolicyViolationError":  # a blocked call never reaches the provider
                by[x["prov"]].append(x)
            guard = app.nodes[x["cid"]].get("guardrail")
            if guard:
                by[guard].append(x)
    return by


def _repeat_share(spans):
    """Share of agent tool calls that repeat the previous call in the same run."""
    by_parent = defaultdict(list)
    for x in spans:
        if x["name"] == "mcp.call":
            by_parent[x["parent"]].append(x["attrs"]["mcp.tool"])
    total = sum(len(v) for v in by_parent.values())
    rep = sum(sum(1 for a, b in zip(v, v[1:]) if a == b) for v in by_parent.values())
    return rep / total if total else None


def _series(windows, minutes):
    """Per-minute metric values, keyed by (name, dims). Each window is (spans, gauges)."""
    out = defaultdict(lambda: [[None] * minutes for _ in windows])
    for w, (spans, gauges, traces) in enumerate(windows):
        acc = defaultdict(lambda: defaultdict(list))
        for x in spans:
            a, m = x["attrs"], x["minute"]
            if x["name"] in LLM_SPANS:
                op = x["name"]
                acc[("gen_ai.client.operation.duration", (("operation", op),), "p95")][m].append(x["dur"])
                if x["ok"]:
                    acc[("gen_ai.requests", (("operation", op),), "sum")][m].append(1)
                else:
                    acc[("gen_ai.client.errors", (("operation", op), ("error_type", x["etype"])), "sum")][m].append(1)
                model = a.get("gen_ai.request.model")
                if "gen_ai.usage.cost.total" in a:
                    acc[("gen_ai.usage.cost", (("model", model),), "sum")][m].append(a["gen_ai.usage.cost.total"])
                if x["ok"] and not a.get("gen_ai.usage.token_count_estimated") and "gen_ai.usage.input_tokens" in a \
                        and a.get("gen_ai.operation.name") == "chat":
                    dims = (("gen_ai.request.model", model), ("server.address", a["server.address"]))
                    acc[("gen_ai.client.inference.usage.input_tokens", dims, "sum")][m].append(a["gen_ai.usage.input_tokens"])
                    acc[("gen_ai.client.inference.usage.output_tokens", dims, "sum")][m].append(a["gen_ai.usage.output_tokens"])
                    acc[("gen_ai.client.inference.usage.cache_read.input_tokens", dims, "sum")][m].append(
                        a.get("gen_ai.usage.cache_read.input_tokens", 0))
                if "gen_ai.server.time_to_first_token" in a:
                    acc[("gen_ai.server.time_to_first_token", (("model", model), ("operation", op)), "p50")][m].append(
                        a["gen_ai.server.time_to_first_token"])
                    acc[("gen_ai.server.time_per_output_token", (("model", model), ("operation", op)), "p50")][m].append(
                        a["gen_ai.server.time_per_output_token"])
                if a.get("evaluation.blocked"):
                    det = a["evaluation.blocked_reasons"][0]
                    acc[(f"genai.evaluation.{det}.blocked", (("location", "prompt"),), "sum")][m].append(1)
            if a.get("gen_ai.operation.name") == "invoke_agent" and "gen_ai.agent.token_budget" in a:
                util = a.get("gen_ai.agent.token_budget.consumed", 0) / a["gen_ai.agent.token_budget"]
                acc[("gen_ai.invoke_agent.token_budget.utilization",
                     (("gen_ai.agent.name", a["gen_ai.agent.name"]),), "p50")][m].append(util)
        for g in gauges:
            acc[(g["name"], tuple(sorted(g["dims"].items())), "mean")][g["minute"]].append(g["value"])
        for (name, dims, how), per_minute in acc.items():
            row = out[(name, dims, how)][w]
            for m in range(minutes):
                vals = per_minute.get(m, [])
                if how == "sum":
                    row[m] = float(sum(vals))
                elif vals:
                    row[m] = _q(vals, 0.95) if how == "p95" else (_q(vals, 0.5) if how == "p50" else _mean(vals))
    return out


def _z(base, inc):
    b = [x for x in base if x is not None]
    i = [x for x in inc if x is not None]
    if not b or not i:
        return None, None, None
    mb, mi = median(b), median(i)
    mad = median(abs(x - mb) for x in b) * 1.4826
    scale = max(mad, 0.05 * abs(mb), 1e-9)
    if mb == 0 and mad == 0:
        scale = max(1e-3, 0.02 * max(abs(v) for v in i) if i else 1e-3)
    z = (mi - mb) / scale
    return mb, mi, max(-999.0, min(999.0, z))


def _dist(spans, key):
    c = Counter()
    for x in spans:
        v = x["attrs"].get(key, UNSET)
        c[json.dumps(v) if isinstance(v, list) else str(v).lower() if isinstance(v, bool) else str(v)] += 1
    n = sum(c.values())
    return {k: v / n for k, v in c.items()} if n else {}


def _attr_rows(app, base_spans, inc_spans):
    rows = []
    for key in CAT_KEYS:
        groups = defaultdict(lambda: ([], []))
        names = defaultdict(set)
        for w, spans in enumerate((base_spans, inc_spans)):
            for x in spans:
                if x["cid"] == "app" or (not x["ok"] and key not in ANY_STATUS_KEYS):
                    continue
                if key.startswith("evaluation."):
                    g = app.nodes[x["cid"]].get("guardrail")
                elif key in PROVIDER_KEYS:
                    g = x["prov"]
                else:
                    g = x["cid"]
                if not g:
                    continue
                groups[g][w].append(x)
                if key in x["attrs"]:
                    names[g].add(x["name"])
        for g, (b, i) in groups.items():
            if not names[g]:
                continue
            b = [x for x in b if x["name"] in names[g]]
            i = [x for x in i if x["name"] in names[g]]
            db, di = _dist(b, key), _dist(i, key)
            if not db or not di:
                continue
            tv = 0.5 * sum(abs(db.get(k, 0) - di.get(k, 0)) for k in set(db) | set(di))
            if tv >= 0.08:
                rows.append({"cid": g, "key": key, "base": db, "inc": di, "tv": round(tv, 4)})
    rows.sort(key=lambda r: (-r["tv"], r["cid"], r["key"]))
    return rows


def _events(app, base_spans, inc_spans):
    counts = defaultdict(lambda: [0, 0])
    for w, spans in enumerate((base_spans, inc_spans)):
        for x in spans:
            for e in x["events"]:
                if e["name"] != "gen_ai.degraded":
                    continue
                a = e["attrs"]
                where = x["prov"] or x["cid"] if x["cid"] != "app" else "app"
                counts[(where, a["gen_ai.degraded.from"], a["gen_ai.degraded.to"], a["gen_ai.degraded.reason"])][w] += 1
    return [{"where": k[0], "from": k[1], "to": k[2], "reason": k[3], "base": v[0], "inc": v[1]}
            for k, v in sorted(counts.items())]


def build_view(app, base, inc, minutes, rng, k_metrics=12, k_attrs=10, n_traces=3):
    """``base`` / ``inc`` are :class:`sim.Window` objects after ``run``."""
    bs = [x for tr in base.traces for x in tr["spans"]]
    is_ = [x for tr in inc.traces for x in tr["spans"]]
    view = {"components": {}, "requests": {}}
    for w, (traces, label) in enumerate(((base.traces, "base"), (inc.traces, "inc"))):
        roots = [tr["spans"][0] for tr in traces]
        costs = [sum(x["attrs"].get("gen_ai.usage.cost.total", 0.0) for x in tr["spans"]) for tr in traces]
        refused = [x["attrs"]["rag.answer.refused"] for tr in traces for x in tr["spans"]
                   if "rag.answer.refused" in x["attrs"]]
        view["requests"][label] = {"count": len(roots), "per_min": len(roots) / minutes,
                                   "err": _mean([float(not r["ok"]) for r in roots]),
                                   "p50": _q([r["dur"] for r in roots], 0.5), "p95": _q([r["dur"] for r in roots], 0.95),
                                   "cost": _mean(costs), "refused": _mean([float(r) for r in refused])}
    by_b, by_i = _component_spans(app, bs), _component_spans(app, is_)
    for cid, node in app.nodes.items():
        kind = node["kind"]
        view["components"][cid] = {"kind": kind, "base": _stats(by_b.get(cid, []), kind, app, cid),
                                   "inc": _stats(by_i.get(cid, []), kind, app, cid)}
        if kind == "model_server":
            for w, win in (("base", base), ("inc", inc)):
                g = [x for x in win.gauges if x["cid"] == cid]
                pick = lambda name: [x["value"] for x in g if x["name"] == name]
                used, total = pick("gen_ai.gpu.memory.used"), pick("gen_ai.gpu.memory.total")
                view["components"][cid][w].update({
                    "kv": median(pick("gen_ai.server.kv_cache.usage")) / 100,
                    "waiting": median(pick("gen_ai.server.requests.waiting")),
                    "mem": median(u / t for u, t in zip(used, total)),
                    "temp": median(pick("gen_ai.gpu.temperature")),
                    "throttle": _mean(pick("gen_ai.gpu.throttle.thermal"))})
        if kind == "agent":
            for w, by in (("base", by_b), ("inc", by_i)):
                agent_ids = {x["sid"] for x in by.get(cid, [])}
                calls = [x for x in (bs if w == "base" else is_) if x["parent"] in agent_ids]
                view["components"][cid][w]["tool_repeat"] = _repeat_share(calls)
                view["components"][cid][w]["tool_wrong"] = _mean(
                    [float(x["attrs"]["mcp.tool_selection.correct"] is False) for x in calls if x["name"] == "mcp.call"])
    series = _series([(bs, base.gauges, base.traces), (is_, inc.gauges, inc.traces)], minutes)
    metrics = []
    for (name, dims, how), (b, i) in series.items():
        mb, mi, z = _z(b, i)
        if z is None or (mb == mi):
            continue
        metrics.append({"name": name, "dims": dict(dims), "stat": how, "base": mb, "inc": mi, "z": round(z, 1)})
    metrics.sort(key=lambda m: (-abs(m["z"]), -abs(m["inc"] - m["base"]) / (abs(m["base"]) + 1e-9), m["name"],
                                json.dumps(m["dims"])))
    view["metrics"] = metrics[:k_metrics]
    view["attrs"] = _attr_rows(app, bs, is_)[:k_attrs]
    view["events"] = _events(app, bs, is_)
    view["traces"] = _pick_traces(inc.traces, rng, n_traces)
    return view


def _pick_traces(traces, rng, n):
    picked = []
    errored = [t for t in traces if any(not x["ok"] for x in t["spans"])]
    if errored:
        picked.append(rng.choice(errored))
    slow = sorted(traces, key=lambda t: -t["spans"][0]["dur"])
    if slow and slow[0] not in picked:
        picked.append(slow[0])
    pool = [t for t in traces if t not in picked]
    while len(picked) < n and pool:
        t = rng.choice(pool)
        pool.remove(t)
        picked.append(t)
    return sorted(picked, key=lambda t: t["start"])
