"""Renders a view as the text the model reads. Deterministic: fixed ordering and rounding."""

import json
from datetime import datetime, timezone

from inkling_sre.genaiops import catalog as cat

FAMILY_TEXT = {
    "rag_assistant": "a retrieval-augmented assistant",
    "tool_agent": "a tool-using agent",
    "multi_agent": "a multi-agent assistant (supervisor and sub-agents)",
    "self_hosted": "an assistant on a self-hosted model server with a cloud fallback",
    "doc_pipeline": "a document-processing pipeline",
    "router_cascade": "a small-model-first cascade that escalates to a larger model",
}


def _n(x, unit=""):
    if x is None:
        return "-"
    if unit == "s":
        return f"{x * 1000:.0f}ms" if x < 1 else f"{x:.2f}s"
    if unit == "%":
        return f"{x * 100:.1f}%"
    if unit == "$":
        return f"${x:.5f}" if x < 0.01 else f"${x:.4f}"
    if abs(x) >= 1000:
        return f"{x:,.0f}"
    if abs(x) >= 10:
        return f"{x:.1f}"
    return f"{x:.3g}"


def _pair(b, i, key, unit=""):
    return f"{_n(b.get(key), unit)} -> {_n(i.get(key), unit)}"


def _errs(d):
    if not d:
        return ""
    top = sorted(d.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
    return " (" + ", ".join(f"{k} {v * 100:.1f}%" for k, v in top) + ")"


def _config(app, cid):
    n = app.nodes[cid]
    k = n["kind"]
    if k == "provider":
        return f"{n['provider']} API at {n['host']}"
    if k == "model_server":
        g = n["gpus"]
        return f"{n['engine']} serving {n['model']} on {len(g)}x {g[0][1]} at {n['host']}"
    if k == "llm":
        prov = app.nodes[n["provider"]]
        s = f"model {n['model']} via {n['provider']}, span {n['span']}" + (", streaming" if n["stream"] else "")
        if prov["kind"] == "provider":
            s += f", context {n['ctx']:,}"
        return s + (f", screened by {n['guardrail']} (block mode)" if n["guardrail"] else "")
    if k == "agent":
        s = f"{n['framework']} agent, planner {n['planner']}, iteration budget {n['iter_budget']}"
        if n["servers"]:
            s += ", tools on " + ", ".join(n["servers"])
        if n["retrieval"]:
            s += ", retrieval via " + ", ".join(n["retrieval"])
        return s
    if k == "mcp":
        return "MCP server, tools " + ", ".join(t for t, _ in n["tools"])
    if k == "embedder":
        return f"embeddings {n['model']} ({n['dim']} dims) at {n['host']}"
    if k == "vector_db":
        return f"{n['db']} collection, top_k {n['top_k']}, score floor {n['floor']}"
    if k == "guardrail":
        return f"{n['detector']} detector on prompts, block mode"
    return ""


def _component_line(cid, c):
    b, i, k = c["base"], c["inc"], c["kind"]
    if not b.get("calls") and not i.get("calls"):
        return None
    parts = [f"calls {b.get('calls', 0)} -> {i.get('calls', 0)}",
             f"errors {_n(b.get('err', 0), '%')} -> {_n(i.get('err', 0), '%')}{_errs(i.get('errors'))}"]
    if k != "guardrail":
        parts.append(f"p50 {_pair(b, i, 'p50', 's')}, p95 {_pair(b, i, 'p95', 's')}")
    if k in ("llm", "provider", "model_server"):
        parts.append(f"tokens in {_pair(b, i, 'in_tok')}, out {_pair(b, i, 'out_tok')}")
        if b.get("cache_share") is not None:
            parts.append(f"cache-read share {_pair(b, i, 'cache_share', '%')}")
        if b.get("cost") is not None or i.get("cost") is not None:
            parts.append(f"cost/call {_pair(b, i, 'cost', '$')}")
        if b.get("ttft") is not None:
            parts.append(f"TTFT p50 {_pair(b, i, 'ttft', 's')}")
        if b.get("tpot") is not None:
            parts.append(f"TPOT p50 {_pair(b, i, 'tpot', 's')}")
        if b.get("queue") is not None:
            parts.append(f"queue p50 {_pair(b, i, 'queue', 's')}")
        if k == "model_server":
            parts.append(f"KV cache {_pair(b, i, 'kv', '%')}, requests waiting {_pair(b, i, 'waiting')}, "
                         f"GPU memory used {_pair(b, i, 'mem', '%')}, GPU temperature {_pair(b, i, 'temp')} C, "
                         f"thermal-throttled samples {_pair(b, i, 'throttle', '%')}")
        if b.get("refused") is not None and k == "llm":
            parts.append(f"answers refused {_pair(b, i, 'refused', '%')}")
    elif k == "vector_db":
        parts.append(f"docs returned {_pair(b, i, 'docs')}, top score {_pair(b, i, 'score_max')}")
    elif k == "agent":
        parts.append(f"iterations {_pair(b, i, 'iters')}, budget used {_pair(b, i, 'budget_util', '%')}, "
                     f"tokens/run {_pair(b, i, 'tokens')}")
        if b.get("tool_repeat") is not None or i.get("tool_repeat") is not None:
            parts.append(f"repeated tool calls {_pair(b, i, 'tool_repeat', '%')}")
    elif k == "guardrail":
        parts = [f"screened calls {b.get('calls', 0)} -> {i.get('calls', 0)}",
                 f"blocked {_pair(b, i, 'blocked', '%')}", f"evaluation skipped {_pair(b, i, 'skipped', '%')}"]
    return f"- {cid}: " + "; ".join(parts)


def _dist_text(d):
    top = sorted(d.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
    return ", ".join(f"{k} {v * 100:.0f}%" for k, v in top)


def _metric_line(m):
    dims = ", ".join(f"{k}={v}" for k, v in m["dims"].items())
    stat = {"sum": "/min", "p95": " (p95)", "p50": " (p50)", "mean": ""}[m["stat"]]
    return f"- {m['name']}{{{dims}}}{stat}: {_n(m['base'])} -> {_n(m['inc'])} (z {m['z']})"


TRACE_KEYS = ["gen_ai.request.model", "gen_ai.response.model", "gen_ai.router.requested_model",
              "gen_ai.usage.input_tokens", "gen_ai.usage.output_tokens", "gen_ai.usage.cache_read.input_tokens",
              "gen_ai.server.time_to_first_token", "gen_ai.latency.time_in_queue", "gen_ai.usage.cost.total",
              "gen_ai.agent.iteration_budget.consumed", "mcp.tool", "mcp.error.http_status", "mcp.error.jsonrpc_code",
              "mcp.tool_selection.correct", "retrieval.document_count", "rag.result.score_max", "rag.corpus.version",
              "rag.embedding.model_match", "rag.answer.refused", "evaluation.blocked", "evaluation.skipped",
              "genai.decision.confidence"]


def _trace_lines(tr, limit=14):
    depth, lines = {}, []
    for x in tr["spans"]:
        depth[x["sid"]] = depth.get(x["parent"], -1) + 1
        status = "OK" if x["ok"] else f"ERROR {x['etype']}"
        attrs = []
        for k in TRACE_KEYS:
            if k in x["attrs"]:
                v = x["attrs"][k]
                if k == "gen_ai.response.model" and v == x["attrs"].get("gen_ai.request.model"):
                    continue
                v = str(v).lower() if isinstance(v, bool) else (round(v, 4) if isinstance(v, float) else v)
                attrs.append(f"{k}={v}")
        where = "" if x["cid"] == "app" else f" [{x['cid']}]"
        ev = [e["name"] for e in x["events"] if e["name"] == "gen_ai.degraded"]
        lines.append("  " * depth[x["sid"]] + f"{x['name']}{where} {_n(x['dur'], 's')} {status}"
                     + (" " + " ".join(attrs) if attrs else "") + (" event gen_ai.degraded" if ev else ""))
    if len(lines) > limit:
        lines = lines[:limit] + [f"  ... {len(lines) - limit} more spans"]
    return lines


def symptom(view):
    b, i = view["requests"]["base"], view["requests"]["inc"]
    cands = [((i["err"] or 0) - (b["err"] or 0)) * 10, ((i["p95"] or 0) / max(b["p95"] or 1e-9, 1e-9) - 1),
             ((i["cost"] or 0) / max(b["cost"] or 1e-12, 1e-12) - 1) if b["cost"] else 0.0,
             ((i["refused"] or 0) - (b["refused"] or 0)) * 5 if b["refused"] is not None else 0.0]
    text = ["End-to-end error rate rose.", "End-to-end p95 latency rose.", "Cost per request rose.",
            "More answers came back as refusals."]
    best = max(range(4), key=lambda k: cands[k])
    if cands[best] < 0.25:
        return "An alert fired on one of the metrics below; no customer report yet."
    return text[best]


def render(app, view, t0, minutes):
    start = datetime.fromtimestamp(t0, tz=timezone.utc)
    mid = datetime.fromtimestamp(t0 + minutes * 60, tz=timezone.utc)
    b, i = view["requests"]["base"], view["requests"]["inc"]
    out = [f"# Incident in `{app.name}`, {FAMILY_TEXT[app.family]}",
           f"Reported: {symptom(view)} Baseline window {start:%Y-%m-%d %H:%M}-{mid:%H:%M} UTC, incident window "
           f"{mid:%H:%M}-{datetime.fromtimestamp(t0 + 2 * minutes * 60, tz=timezone.utc):%H:%M} UTC "
           "(OpenTelemetry GenAI spans and metrics).", "", "## Components"]
    for cid in app.nodes:
        out.append(f"- {cid}: {_config(app, cid)}")
    out.append("Calls: " + "; ".join(f"{a} -> {c}" for a, c in app.edges))
    out += ["", "## Requests (baseline -> incident)",
            f"- {b['count']} -> {i['count']} requests; errors {_n(b['err'], '%')} -> {_n(i['err'], '%')}; "
            f"p50 {_n(b['p50'], 's')} -> {_n(i['p50'], 's')}; p95 {_n(b['p95'], 's')} -> {_n(i['p95'], 's')}; "
            f"cost/request {_n(b['cost'], '$')} -> {_n(i['cost'], '$')}"
            + (f"; answers refused {_n(b['refused'], '%')} -> {_n(i['refused'], '%')}" if b["refused"] is not None else "")]
    out += ["", "## Components from spans (baseline -> incident)"]
    for cid, c in view["components"].items():
        line = _component_line(cid, c)
        if line:
            out.append(line)
    out += ["", "## Metrics (median per minute, baseline -> incident; robust z in baseline MADs)"]
    out += [_metric_line(m) for m in view["metrics"]] or ["- no metric moved"]
    out += ["", "## Span attributes whose values changed (share of spans, baseline -> incident)"]
    out += [f"- {r['key']} on {r['cid']}: {_dist_text(r['base'])} -> {_dist_text(r['inc'])}" for r in view["attrs"]] \
        or ["- none"]
    if view["events"]:
        out += ["", "## Events (count, baseline -> incident)"]
        out += [f"- gen_ai.degraded on {e['where']} ({e['from']} -> {e['to']}, reason {e['reason']}): "
                f"{e['base']} -> {e['inc']}" for e in view["events"]]
    out += ["", "## Example traces from the incident window"]
    for n, tr in enumerate(view["traces"], 1):
        out.append(f"Trace {n}:")
        out += _trace_lines(tr)
    return "\n".join(out)


def instructions(candidates):
    return "\n".join([
        "You are an SRE on call for this GenAI application. Find the root cause of the incident from the telemetry "
        "above. Provider-side failures belong to the provider/... component; model choice, prompt content and prompt "
        "caching to the llm/... call site; how an agent runs (its loop, which tools it picks) to the agent/... "
        "component; GPU and serving-engine problems to the model_server/... component. If nothing is wrong beyond "
        "normal noise, answer none for both lines.",
        "Reason briefly from the evidence, then end your answer with exactly these two lines:",
        "ROOT_CAUSE_COMPONENT: <one component from the candidate list, or none>",
        "FAULT_TYPE: <one fault label from the list>",
        "",
        "Candidate components: " + ", ".join(candidates + ["none"]),
        "Fault labels: " + ", ".join(cat.LABELS),
    ])
