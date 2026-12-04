"""Request-level simulation of one window: each request walks the application's flow and emits the spans the
instrumentation would record (span names, attribute keys and values as `genai-otel-instrument` sets them), plus the
per-minute gauges of self-hosted model servers.

A window's behaviour comes only from the component parameters in ``state``; faults and decoys change those
parameters for the incident window (:mod:`faults`), nothing else.
"""

from dataclasses import dataclass

from inkling_sre.genaiops import catalog as cat
from inkling_sre.genaiops.rng import hex_id, lognormal, stream

RETRIES = {"RateLimitError": 3, "InternalServerError": 2, "APIConnectionError": 2, "APITimeoutError": 2}
REFUSAL = {"good": 0.02, "weak": 0.55, "none": 0.85, "stale": 0.35, "error": 0.9}


@dataclass
class Res:
    ok: bool
    etype: str | None = None
    t: float = 0.0
    tokens: int = 0


def _price(provider_state, model):
    if provider_state["kind"] != "provider":
        return None
    for m, pin, pout, pcache, _ in cat.PROVIDERS[provider_state["provider"]][2]:
        if m == model:
            return pin, pout, pcache
    return None


class Window:
    def __init__(self, app, state, key, t0, minutes):
        self.app, self.st, self.key, self.t0, self.minutes = app, state, key, t0, minutes
        self.traces, self.gauges = [], []

    # -- spans -------------------------------------------------------------------------------------------------
    def _span(self, tr, parent, name, cid, start, dur, etype=None, attrs=None, events=None, prov=None):
        span = {"tid": tr["tid"], "sid": hex_id(8, self.key, tr["tid"], len(tr["spans"])),
                "parent": parent["sid"] if parent else None, "name": name, "cid": cid, "prov": prov,
                "start": start, "dur": dur, "ok": etype is None, "etype": etype, "attrs": attrs or {},
                "events": events or [], "minute": tr["minute"]}
        tr["spans"].append(span)
        return span

    # -- LLM call ----------------------------------------------------------------------------------------------
    def llm(self, tr, parent, t, site, rng, ctx_tokens=0, quality=None) -> Res:
        s = self.st[site]
        p = self.st[s["provider"]]
        selfhost = p["kind"] == "model_server"
        attrs = {"gen_ai.operation.name": "chat", "gen_ai.provider.name": p.get("provider", p.get("engine")),
                 "server.address": p["host"]}
        if s["guardrail"]:
            g = self.st[s["guardrail"]]
            new_cfg = rng.random() < g["fp_p"]
            attrs["evaluation.config.fingerprint"] = g["new_fingerprint"] if new_cfg else g["fingerprint"]
            skipped = rng.random() < g["skipped_p"]
            if skipped:
                attrs["evaluation.skipped"] = "overloaded"
                attrs["evaluation.outcome"] = "skipped"
            block_p = g["block_new"] if new_cfg else g["block_p"]
            blocked = not skipped and (rng.random() < block_p or rng.random() < g["probe_p"])
            det = g["detector"]
            flag = f"evaluation.{det}.detected" if det == "prompt_injection" else f"evaluation.{det}.prompt.detected"
            if not skipped:
                attrs[flag] = blocked
            if blocked:
                attrs.update({"evaluation.blocked": True, "evaluation.blocked_reasons": [det],
                              "gen_ai.request.model": s["model"]})
                self._span(tr, parent, s["span"], site, t, rng.uniform(0.01, 0.06), "PolicyViolationError", attrs,
                           prov=s["provider"])
                return Res(False, "PolicyViolationError", t + 0.06)
        model, price = s["model"], s["price"]
        if s["swap_model"] and rng.random() < s["swap_p"]:
            model = s["swap_model"]
            price = _price(p, model)
        attrs["gen_ai.request.model"] = model
        in_tok = round(lognormal(rng, s["in_med"], 0.3)) + ctx_tokens
        if rng.random() < s["overflow_p"]:
            in_tok = int(s["ctx"] * rng.uniform(1.01, 1.25))
        if in_tok > s["ctx"]:
            dur = rng.uniform(0.15, 0.6)
            self._span(tr, parent, s["span"], site, t, dur, "BadRequestError", attrs, prov=s["provider"],
                       events=[{"name": "exception", "attrs": {"exception.type": "BadRequestError",
                                "exception.message": "context_length_exceeded"}}])
            return Res(False, "BadRequestError", t + dur)
        r, acc = rng.random(), 0.0
        for etype in sorted(p["errors"]):
            acc += p["errors"][etype]
            if r < acc:
                dur = {"RateLimitError": rng.uniform(0.05, 0.4), "InternalServerError": rng.uniform(0.3, 2.0),
                       "APIConnectionError": rng.uniform(0.5, 5.0), "APITimeoutError": float(s["timeout"]),
                       "OutOfMemoryError": rng.uniform(0.3, 2.0)}[etype]
                self._span(tr, parent, s["span"], site, t, dur, etype, attrs, prov=s["provider"],
                           events=[{"name": "exception", "attrs": {"exception.type": etype}}])
                return Res(False, etype, t + dur)
        served, events = model, []
        if not selfhost and rng.random() < p["fallback_p"]:
            served = p["fallback_model"]
            attrs["gen_ai.router.requested_model"] = model
            events.append({"name": "gen_ai.degraded", "attrs": {
                "gen_ai.degraded.component": "model", "gen_ai.degraded.from": model, "gen_ai.degraded.to": served,
                "gen_ai.degraded.reason": "primary_unavailable", "gen_ai.degraded.recoverable": True}})
            price = _price(p, served) or price
        elif not selfhost and rng.random() < p["snapshot_p"]:
            served = f"{model}-{p['snapshot']}"
        out_tok = max(1, round(lognormal(rng, s["out_med"], 0.45)))
        finish = "length" if rng.random() < 0.01 else "stop"
        cache_read = 0
        broken = rng.random() < s["cache_break_p"]
        if not selfhost and not broken:
            cache_read = round(in_tok * min(0.95, max(0.0, rng.gauss(s["cache_share"], 0.05))))
        if selfhost:
            queue = lognormal(rng, p["queue_s"], 0.5)
            ttft = queue + p["ttft"] * (in_tok / 1500) ** 0.5
            tpot = p["tpot"] * lognormal(rng, 1.0, 0.1) * (rng.uniform(1.6, 2.2) if rng.random() < p["throttle"] else 1)
            attrs["gen_ai.latency.time_in_queue"] = round(queue, 4)
            attrs["gen_ai.latency.time_to_first_token"] = round(ttft, 4)
        else:
            ttft = lognormal(rng, p["ttft"], 0.3) * p["latency_mult"] * (1 + in_tok / 20000) * \
                (rng.uniform(1.3, 1.8) if broken else 1)
            tpot = p["tpot"] * lognormal(rng, 1.0, 0.15)
        dur = ttft + out_tok * tpot
        attrs.update({"gen_ai.response.model": served, "gen_ai.usage.input_tokens": in_tok,
                      "gen_ai.usage.output_tokens": out_tok, "gen_ai.response.finish_reasons": [finish]})
        if cache_read:
            attrs["gen_ai.usage.cache_read.input_tokens"] = cache_read
        if broken and not selfhost:
            attrs["gen_ai.usage.cache_write.input_tokens"] = in_tok
        estimated = rng.random() < s["estimated_p"]
        if estimated:
            attrs["gen_ai.usage.token_count_estimated"] = True
        if price is None:
            attrs["gen_ai.usage.cost.pricing_source"] = "unpriced"
            attrs["gen_ai.usage.cost.unknown_reason"] = "unpriced_model"
        else:
            pin, pout, pcache = price
            cost = ((in_tok - cache_read) * pin + cache_read * pcache + out_tok * pout) / 1e6
            if broken:
                cost += in_tok * pin * 0.25 / 1e6  # cache write premium
            attrs["gen_ai.usage.cost.total"] = round(cost, 7)
            attrs["gen_ai.usage.cost.pricing_source"] = "estimated" if estimated else "table"
        if s["stream"]:
            attrs.update({"gen_ai.request.stream": True, "gen_ai.server.time_to_first_token": round(ttft, 4),
                          "gen_ai.server.time_per_output_token": round(tpot, 5)})
        if quality is not None:
            attrs["rag.context.tokens_est"] = ctx_tokens
            attrs["rag.answer.refused"] = rng.random() < REFUSAL[quality]
        self._span(tr, parent, s["span"], site, t, dur, None, attrs, events, prov=s["provider"])
        return Res(True, None, t + dur, in_tok + out_tok)

    def llm_retry(self, tr, parent, t, site, rng, **kw) -> Res:
        tokens, attempt = 0, 0
        while True:
            res = self.llm(tr, parent, t, site, rng, **kw)
            tokens += res.tokens
            attempt += 1
            if res.ok or attempt >= RETRIES.get(res.etype, 1):
                res.tokens = tokens
                return res
            backoff = rng.uniform(1.0, 3.0) * attempt if res.etype == "RateLimitError" else rng.uniform(0.2, 0.8)
            t = res.t + backoff

    # -- retrieval ---------------------------------------------------------------------------------------------
    def retrieval(self, tr, parent, t, emb, vdb, rng):
        e, v = self.st[emb], self.st[vdb]
        swapped = rng.random() < e["swap_p"]
        qmodel, qdim = e["swap_model"] if swapped else (e["model"], e["dim"])
        dur = lognormal(rng, e["lat"], 0.3)
        self._span(tr, parent, e["span"], emb, t, dur, None, {
            "gen_ai.operation.name": "embeddings", "gen_ai.request.model": qmodel, "server.address": e["host"],
            "gen_ai.embeddings.dimension.count": qdim, "gen_ai.usage.input_tokens": rng.randrange(12, 80)})
        t += dur
        attrs = {"db.system": v["db"], "db.operation": "search", "db.collection.name": vdb.split("/", 1)[1],
                 "db.vector.top_k": v["top_k"], "rag.search.score_floor": v["floor"],
                 "rag.embedding.model": qmodel, "rag.embedding.index_model": v["index_model"],
                 "rag.embedding.model_match": qmodel == v["index_model"], "rag.embedding.dim": qdim}
        # a stalled query (compaction, a cold shard) waits seconds, enough to show end to end
        dur = lognormal(rng, v["lat"], 0.35) * v["lat_mult"] + (rng.uniform(1.5, 6.0) if rng.random() < v["slow_p"] else 0.0)
        if rng.random() < v["err"]:
            self._span(tr, parent, v["span"], vdb, t, dur, "ResponseHandlingException", attrs)
            return "error", 0, t + dur
        stale = rng.random() < v["stale_p"]
        refreshed = not stale and rng.random() < v["refresh_p"]
        attrs["rag.corpus.version"] = v["old_version"] if stale else (v["new_version"] if refreshed else v["version"])
        if rng.random() < v["empty_p"]:
            dur *= 0.3
            attrs["retrieval.document_count"] = 0
            self._span(tr, parent, v["span"], vdb, t, dur, None, attrs)
            return "none", 0, t + dur
        if swapped:
            scores = sorted((rng.uniform(0.04, 0.32) for _ in range(v["top_k"])), reverse=True)
        else:
            top = min(0.97, max(0.3, rng.gauss(v["score_med"], 0.06)))
            scores = [top - i * rng.uniform(0.01, 0.05) for i in range(v["top_k"])]
        kept = [x for x in scores if x >= v["floor"]]
        attrs.update({"retrieval.document_count": len(kept), "rag.result.score_max": round(scores[0], 3),
                      "rag.result.score_min": round(scores[-1], 3),
                      "rag.result.score_mean": round(sum(scores) / len(scores), 3),
                      "rag.result.score_margin": round(scores[0] - scores[1], 3)})
        self._span(tr, parent, v["span"], vdb, t, dur, None, attrs)
        quality = "stale" if stale else ("good" if len(kept) >= 2 else ("weak" if kept else "none"))
        return quality, len(kept), t + dur

    def rag_answer(self, tr, parent, t, site, emb, vdb, rng) -> Res:
        quality, ndocs, t = self.retrieval(tr, parent, t, emb, vdb, rng)
        ctx = sum(rng.randrange(220, 420) for _ in range(ndocs))
        return self.llm_retry(tr, parent, t, site, rng, ctx_tokens=ctx, quality=quality)

    # -- MCP tools ---------------------------------------------------------------------------------------------
    def mcp_call(self, tr, parent, t, srv, tool, behaviour, rng, correct=True):
        m = self.st[srv]
        dur = lognormal(rng, m["lat"] * m["lat_mult"], 0.4)
        attrs = {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": tool, "mcp.server": m["server"],
                 "mcp.tool": tool, "mcp.behaviour": behaviour, "mcp.idempotent": behaviour == "read-only",
                 "mcp.tool_selection.correct": correct}
        etype, r = None, rng.random()
        if not correct and rng.random() < 0.75:
            etype = "McpError"
            attrs.update({"mcp.error.jsonrpc_code": -32602, "mcp.error.message_raw": "Invalid params"})
            if rng.random() < 0.4:
                attrs["mcp.identifier.hallucinated"] = True
        elif r < m["err401"]:
            etype = "McpError"
            attrs.update({"mcp.error.http_status": 401, "mcp.error.message_raw": "401 Unauthorized"})
            dur *= 0.3
        elif r < m["err401"] + m["err5xx"]:
            etype = "McpError"
            code = rng.choice([500, 502, 503])
            attrs.update({"mcp.error.http_status": code,
                          "mcp.error.message_raw": {500: "500 Internal Server Error", 502: "502 Bad Gateway",
                                                    503: "503 Service Unavailable"}[code]})
        elif r < m["err401"] + m["err5xx"] + m["timeout_p"]:
            etype, dur = "TimeoutError", 30.0
        self._span(tr, parent, "mcp.call", srv, t, dur, etype, attrs)
        return etype is None, t + dur

    # -- agents ------------------------------------------------------------------------------------------------
    def agent_run(self, tr, parent, t, acid, rng) -> Res:
        a = self.st[acid]
        span = self._span(tr, parent, a["span"], acid, t, 0.0, None, {
            "gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": acid.split("/", 1)[1],
            "gen_ai.agent.iteration_budget": a["iter_budget"], "gen_ai.agent.token_budget": a["token_budget"]})
        start = t
        tools = [(srv, tool, beh) for srv in a["servers"] for tool, beh in self.st[srv]["tools"]]
        looping = bool(tools) and rng.random() < a["loop_p"]
        target = a["iter_budget"] + 1 if looping else max(1, round(lognormal(rng, a["iter_med"], 0.35)))
        iters, tokens, etype, last, fails = 0, 0, None, None, 0
        quality = None
        if a["retrieval"]:
            quality, ndocs, t = self.retrieval(tr, span, t, *a["retrieval"], rng)
            ctx = sum(rng.randrange(220, 420) for _ in range(ndocs))
        while True:
            if iters >= a["iter_budget"]:
                etype = a["budget_err"]
                break
            kw = {"ctx_tokens": ctx, "quality": quality} if a["retrieval"] and iters == 0 else {}
            res = self.llm_retry(tr, span, t, a["planner"], rng, **kw)
            iters += 1
            tokens += res.tokens
            t = res.t
            if not res.ok:
                etype = res.etype
                break
            if iters >= target or not tools:
                break
            wrong = not looping and len(tools) > 1 and rng.random() < a["wrong_tool_p"]
            choice = last if looping and last else rng.choice(tools)
            if wrong:
                choice = rng.choice([x for x in tools if x != choice])
            ok, t = self.mcp_call(tr, span, t, *choice, rng, correct=not wrong)
            last = choice
            if ok:
                fails = 0
            else:
                fails += 1
                if fails >= 3:
                    break  # gives up and answers without the tool
                target += 1
        span["attrs"].update({"gen_ai.agent.iteration_budget.consumed": iters,
                              "gen_ai.agent.token_budget.consumed": tokens})
        span["dur"], span["ok"], span["etype"] = t - start, etype is None, etype
        return Res(etype is None, etype, t, tokens)

    # -- request flows -----------------------------------------------------------------------------------------
    def request(self, tr, rng):
        app, w, t = self.app, self.app.wiring, tr["start"]
        root = self._span(tr, None, f"{app.name}.handle_request", "app", t, 0.0, None,
                          {"session.id": tr["session"]})
        fam = app.family
        if fam == "rag_assistant":
            res = self.rag_answer(tr, root, t, w["llm"], w["emb"], w["vdb"], rng)
        elif fam == "tool_agent":
            res = self.agent_run(tr, root, t, w["agent"], rng)
        elif fam == "multi_agent":
            res = self._supervisor(tr, root, t, rng)
        elif fam == "self_hosted":
            res = self._self_hosted(tr, root, t, rng)
        elif fam == "doc_pipeline":
            res = self._doc_pipeline(tr, root, t, rng)
        else:
            res = self._router_cascade(tr, root, t, rng)
        root["dur"], root["ok"], root["etype"] = res.t - t, res.ok, res.etype

    def _supervisor(self, tr, root, t, rng) -> Res:
        w = self.app.wiring
        sup = self.st[w["supervisor"]]
        span = self._span(tr, root, sup["span"], w["supervisor"], t, 0.0, None, {
            "gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": "supervisor"})
        start = t
        res = self.llm_retry(tr, span, t, sup["planner"], rng)
        tokens, etype = res.tokens, res.etype
        t = res.t
        if res.ok:
            for sub in rng.sample(w["subs"], rng.choice([1, min(2, len(w["subs"]))])):
                r = self.agent_run(tr, span, t, sub, rng)
                t, tokens = r.t, tokens + r.tokens
                if not r.ok:
                    etype = r.etype
                    break
            if etype is None:
                r = self.llm_retry(tr, span, t, w["final"], rng)
                t, tokens, etype = r.t, tokens + r.tokens, r.etype
        span["attrs"]["gen_ai.agent.token_budget.consumed"] = tokens
        span["dur"], span["ok"], span["etype"] = t - start, etype is None, etype
        return Res(etype is None, etype, t, tokens)

    def _self_hosted(self, tr, root, t, rng) -> Res:
        w = self.app.wiring
        quality, ctx = None, 0
        if w["retrieval"]:
            quality, ndocs, t = self.retrieval(tr, root, t, *w["retrieval"], rng)
            ctx = sum(rng.randrange(220, 420) for _ in range(ndocs))
        res = self.llm_retry(tr, root, t, w["chat"], rng, ctx_tokens=ctx, quality=quality)
        if res.ok or res.etype in ("PolicyViolationError", "BadRequestError"):
            return res
        local = self.st[w["chat"]]["model"]
        root["events"].append({"name": "gen_ai.degraded", "attrs": {
            "gen_ai.degraded.component": "model", "gen_ai.degraded.from": local,
            "gen_ai.degraded.to": self.st[w["fallback"]]["model"], "gen_ai.degraded.reason": res.etype,
            "gen_ai.degraded.recoverable": True}})
        return self.llm_retry(tr, root, res.t, w["fallback"], rng, ctx_tokens=ctx, quality=quality)

    def _doc_pipeline(self, tr, root, t, rng) -> Res:
        w = self.app.wiring
        res = self.llm_retry(tr, root, t, w["extractor"], rng)
        if not res.ok:
            return res
        t = res.t
        tools = dict((name, beh) for name, beh in self.st[w["store"]]["tools"])
        names = list(tools)
        for tool in names[:2]:
            ok, t = self.mcp_call(tr, root, t, w["store"], tool, tools[tool], rng)
            if not ok:
                ok, t = self.mcp_call(tr, root, t + rng.uniform(0.2, 1.0), w["store"], tool, tools[tool], rng)
                if not ok:
                    return Res(False, "McpError", t, res.tokens)
        r = self.llm_retry(tr, root, t, w["summarizer"], rng)
        return Res(r.ok, r.etype, r.t, res.tokens + r.tokens)

    def _router_cascade(self, tr, root, t, rng) -> Res:
        w = self.app.wiring
        quality, ctx = None, 0
        if w["retrieval"]:
            quality, ndocs, t = self.retrieval(tr, root, t, *w["retrieval"], rng)
            ctx = sum(rng.randrange(220, 420) for _ in range(ndocs))
        res = self.llm_retry(tr, root, t, w["small"], rng, ctx_tokens=ctx, quality=quality)
        conf = rng.uniform(0.2, 0.62) if rng.random() < w["escalate"] else rng.uniform(0.62, 0.98)
        small_span = [s for s in tr["spans"] if s["cid"] == w["small"]][-1]
        if res.ok:
            small_span["attrs"]["genai.decision.confidence"] = round(conf, 3)
            if conf >= 0.62:
                return res
        if res.etype in ("PolicyViolationError", "BadRequestError"):
            return res
        r = self.llm_retry(tr, root, res.t, w["large"], rng, ctx_tokens=ctx, quality=quality)
        return Res(r.ok, r.etype, r.t, res.tokens + r.tokens)

    # -- window ------------------------------------------------------------------------------------------------
    def run(self, label: str):
        g = self.st["__global__"]
        n = 0
        for minute in range(self.minutes):
            mrng = stream(self.key, label, "minute", minute)
            count = max(1, round(g["rate"] * g["rate_mult"] * mrng.uniform(0.85, 1.15)))
            for _ in range(count):
                rng = stream(self.key, label, "req", n)
                start = self.t0 + minute * 60 + rng.uniform(0, 60)
                tr = {"tid": hex_id(16, self.key, label, n), "spans": [], "minute": minute, "start": start,
                      "session": hex_id(6, self.key, label, "session", rng.randrange(0, max(8, count * 4)))}
                self.request(tr, rng)
                self.traces.append(tr)
                n += 1
            self._gauges(minute, count, stream(self.key, label, "gauge", minute))
        return self

    def _gauges(self, minute, count, rng):
        for cid in self.app.of_kind("model_server"):
            p = self.st[cid]
            throttled = rng.random() < p["throttle"]
            oom = rng.random() < p["oom_mem"]
            for gpu_id, gpu_name, total in p["gpus"]:
                dims = {"gpu_id": gpu_id, "gpu_name": gpu_name}
                mem = total * (rng.uniform(0.985, 0.999) if oom else min(0.97, rng.gauss(p["mem_frac"], 0.01)))
                temp = rng.uniform(86, 92) if throttled else rng.gauss(p["temp"], 1.2)
                vals = {"gen_ai.gpu.utilization": min(100.0, rng.gauss(p["util"], 4)),
                        "gen_ai.gpu.memory.used": mem, "gen_ai.gpu.memory.total": float(total),
                        "gen_ai.gpu.temperature": temp,
                        "gen_ai.gpu.clock.sm": p["clock"] * (rng.uniform(0.55, 0.75) if throttled else 1.0),
                        "gen_ai.gpu.throttle.thermal": 1.0 if throttled else 0.0,
                        "gen_ai.gpu.power": 400 * p["power_frac"] * rng.uniform(0.95, 1.05)}
                for name, val in vals.items():
                    self.gauges.append({"minute": minute, "name": name, "dims": dims, "value": val, "cid": cid})
            dims = {"model": p["model"]}
            for name, val in {"gen_ai.server.kv_cache.usage": min(100.0, rng.gauss(p["kv"], 3)),
                              "gen_ai.server.requests.waiting": max(0.0, rng.gauss(p["waiting"], 0.5)),
                              "gen_ai.server.requests.running": max(0.0, count / 60 * 2.5 * rng.uniform(0.8, 1.2))}.items():
                self.gauges.append({"minute": minute, "name": name, "dims": dims, "value": val, "cid": cid})
