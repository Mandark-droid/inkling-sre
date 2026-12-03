"""Application templates. A builder draws one application of a family: its components with their healthy
parameters, the edges between them, and the wiring the request flow in :mod:`sim` follows.

Components are named ``<kind>/<name>``; these names are the candidates the model answers from.
"""

from dataclasses import dataclass, field

from inkling_sre.genaiops import catalog as cat
from inkling_sre.genaiops.rng import hex_id

FAMILIES = ["rag_assistant", "tool_agent", "multi_agent", "self_hosted", "doc_pipeline", "router_cascade"]
HELD_OUT_FAMILIES = ["doc_pipeline", "router_cascade"]


@dataclass
class App:
    name: str
    family: str
    nodes: dict = field(default_factory=dict)  # component -> parameters
    edges: list = field(default_factory=list)  # (caller, callee)
    wiring: dict = field(default_factory=dict)

    def add(self, cid: str, **params) -> str:
        if cid in self.nodes:
            raise ValueError(f"duplicate component {cid}")
        kind = cid.split("/", 1)[0]
        self.nodes[cid] = {"kind": kind, **params}
        return cid

    def of_kind(self, kind: str) -> list[str]:
        return [c for c, p in self.nodes.items() if p["kind"] == kind]


class _Names:
    """Draws distinct names from the pools."""

    def __init__(self, rng):
        self.rng, self.used = rng, set()

    def pick(self, pool):
        free = [x for x in pool if x not in self.used]
        choice = self.rng.choice(free)
        self.used.add(choice)
        return choice


def _provider(app, rng, name=None, exclude=()):
    name = name or rng.choice(sorted(p for p in cat.PROVIDERS if p not in exclude))
    host, span, _ = cat.PROVIDERS[name]
    cid = f"provider/{host}"
    if cid not in app.nodes:
        app.add(cid, provider=name, host=host, span=span, latency_mult=1.0,
                ttft=rng.uniform(0.25, 0.6), tpot=rng.uniform(0.008, 0.02),
                errors={"RateLimitError": rng.uniform(0.0, 0.004), "InternalServerError": rng.uniform(0.0, 0.004),
                        "APITimeoutError": rng.uniform(0.0, 0.002)},
                fallback_p=0.0, fallback_model=None, snapshot_p=0.0, snapshot=None)
    return cid


def _model_server(app, rng, nm, label):
    engine, model, ctx = rng.choice(cat.SELF_HOSTED_MODELS)
    gpu_name, total = rng.choice(cat.GPU_TYPES)
    ngpu = rng.choice([1, 2, 4])
    cid = app.add(f"model_server/{label}", engine=engine, model=model, ctx=ctx, host=f"{label}.inference.svc",
                  gpus=[(str(i), gpu_name, total) for i in range(ngpu)],
                  kv=rng.uniform(25, 60), util=rng.uniform(45, 80), mem_frac=rng.uniform(0.72, 0.88),
                  temp=rng.uniform(52, 70), power_frac=rng.uniform(0.45, 0.75), clock=rng.choice([1710, 1755, 1980]),
                  waiting=rng.uniform(0.0, 1.0), queue_s=rng.uniform(0.005, 0.04), ttft=rng.uniform(0.05, 0.2),
                  tpot=rng.uniform(0.012, 0.03), throttle=0.0, oom_mem=0.0,
                  errors={"OutOfMemoryError": 0.0, "APITimeoutError": rng.uniform(0.0, 0.002)})
    return cid


def _llm(app, rng, nm, role, provider_cid, tier=None, guardrail=None, in_med=None, out_med=None):
    prov = app.nodes[provider_cid]
    if prov["kind"] == "model_server":
        model, pin, pout, pcache, ctx = prov["model"], 0.0, 0.0, 0.0, prov["ctx"]
        span = "openai.chat.completion"
    else:
        models = cat.PROVIDERS[prov["provider"]][2]
        idx = {"small": 0, "large": len(models) - 1}.get(tier, rng.randrange(0, max(1, len(models) - 1)))
        model, pin, pout, pcache, ctx = models[idx]
        span = prov["span"]
    name = nm.pick(cat.ROLES[role])
    return app.add(f"llm/{name}", provider=provider_cid, model=model, price=(pin, pout, pcache), ctx=ctx, span=span,
                   in_med=in_med or rng.choice([900, 1400, 2200, 3200]), out_med=out_med or rng.choice([120, 220, 400]),
                   cache_share=rng.uniform(0.35, 0.7) if prov["kind"] == "provider" else 0.0,
                   stream=rng.random() < 0.6, guardrail=guardrail, timeout=rng.choice([30, 60]),
                   swap_p=0.0, swap_model=None, cache_break_p=0.0, overflow_p=0.0, estimated_p=0.0)


def _guardrail(app, rng, nm, key):
    det = rng.choice(cat.GUARDRAIL_DETECTORS)
    return app.add(f"guardrail/{det.replace('_', '-')}-screen", detector=det, block_p=rng.uniform(0.002, 0.012),
                   fingerprint=hex_id(6, key, "fp"), new_fingerprint=hex_id(6, key, "fp2"), fp_p=0.0, block_new=0.0,
                   skipped_p=0.0, probe_p=0.0)


def _retrieval(app, rng, nm, key):
    emb_model, dim = rng.choice(cat.EMBEDDING_MODELS)
    alt = [m for m in cat.EMBEDDING_MODELS if m[0] != emb_model]
    alt_model, alt_dim = rng.choice(alt)
    host = "api.openai.com" if emb_model.startswith("text-embedding") else "embeddings.inference.svc"
    emb = app.add(f"embedder/{nm.pick(cat.EMBEDDER_NAMES)}", model=emb_model, dim=dim, host=host,
                  span="openai.embeddings", lat=rng.uniform(0.03, 0.12), swap_p=0.0, swap_model=(alt_model, alt_dim))
    db = rng.choice(sorted(cat.VECTOR_DBS))
    major = rng.randrange(3, 9)
    vdb = app.add(f"vector_db/{nm.pick(cat.COLLECTIONS)}", db=db, span=cat.VECTOR_DBS[db], index_model=emb_model,
                  top_k=rng.choice([4, 5, 8]), floor=rng.choice([0.3, 0.35, 0.4]), score_med=rng.uniform(0.62, 0.8),
                  lat=rng.uniform(0.015, 0.07), lat_mult=1.0, slow_p=0.0, refresh_p=0.0, new_version=None, err=rng.uniform(0.0, 0.002), empty_p=0.0, stale_p=0.0,
                  version=f"v{major}.{rng.randrange(10, 40)}", old_version=f"v{major - 2}.{rng.randrange(1, 9)}")
    return emb, vdb


def _mcp(app, rng, nm):
    server = nm.pick(sorted(cat.MCP_SERVERS))
    return app.add(f"mcp/{server}", server=server, tools=cat.MCP_SERVERS[server], lat=rng.uniform(0.06, 0.4),
                   lat_mult=1.0, err5xx=rng.uniform(0.0, 0.006), err401=0.0, timeout_p=rng.uniform(0.0, 0.002))


def _agent(app, rng, nm, name, planner, servers, retrieval=None):
    fw = rng.choice(sorted(cat.FRAMEWORKS))
    span, budget_err = cat.FRAMEWORKS[fw]
    return app.add(f"agent/{name}", framework=fw, span=span, budget_err=budget_err,
                   iter_budget=rng.choice([8, 10, 12, 15]), token_budget=rng.choice([40000, 60000, 100000]),
                   planner=planner, servers=servers, retrieval=retrieval, iter_med=rng.uniform(1.5, 3.0),
                   loop_p=0.0, wrong_tool_p=0.0)


def build(family: str, rng, key: str) -> App:
    nm = _Names(rng)
    app = App(name=rng.choice(cat.APP_NAMES), family=family)
    if family == "rag_assistant":
        prov = _provider(app, rng)
        guard = _guardrail(app, rng, nm, key) if rng.random() < 0.75 else None
        emb, vdb = _retrieval(app, rng, nm, key)
        llm = _llm(app, rng, nm, "answer", prov, guardrail=guard)
        app.wiring = {"emb": emb, "vdb": vdb, "llm": llm}
        app.edges = [("app", emb), ("app", vdb), ("app", llm), (llm, prov)] + ([(llm, guard)] if guard else [])
    elif family == "tool_agent":
        prov = _provider(app, rng)
        planner = _llm(app, rng, nm, "planner", prov)
        servers = [_mcp(app, rng, nm) for _ in range(rng.choice([2, 3]))]
        agent = _agent(app, rng, nm, f"{app.name}-assistant", planner, servers)
        app.wiring = {"agent": agent}
        app.edges = [("app", agent), (agent, planner), (planner, prov)] + [(agent, s) for s in servers]
    elif family == "multi_agent":
        p1 = _provider(app, rng)
        p2 = _provider(app, rng, exclude=(app.nodes[p1]["provider"],)) if rng.random() < 0.6 else p1
        router = _llm(app, rng, nm, "router", p1, tier="small")
        final = _llm(app, rng, nm, "answer", p1)
        subs = []
        for i in range(rng.choice([2, 3])):
            planner = _llm(app, rng, nm, "planner", p2 if i % 2 else p1)
            if i == 0 and rng.random() < 0.6:
                sub = _agent(app, rng, nm, nm.pick(cat.SUBAGENT_NAMES), planner, [], retrieval=_retrieval(app, rng, nm, key))
            else:
                sub = _agent(app, rng, nm, nm.pick(cat.SUBAGENT_NAMES), planner, [_mcp(app, rng, nm)])
            subs.append(sub)
        sup = _agent(app, rng, nm, "supervisor", router, [])
        app.wiring = {"supervisor": sup, "subs": subs, "final": final}
        app.edges = [("app", sup), (sup, router), (sup, final)] + [(sup, s) for s in subs]
        for s in subs:
            n = app.nodes[s]
            app.edges.append((s, n["planner"]))
            app.edges += [(s, m) for m in n["servers"]] + ([(s, c) for c in n["retrieval"]] if n["retrieval"] else [])
        app.edges += sorted({(c, app.nodes[c]["provider"]) for c in app.of_kind("llm")})
    elif family == "self_hosted":
        ms = _model_server(app, rng, nm, f"{app.name}-serving")
        cloud = _provider(app, rng)
        chat = _llm(app, rng, nm, "answer", ms)
        fallback = _llm(app, rng, nm, "large", cloud)
        retr = _retrieval(app, rng, nm, key) if rng.random() < 0.6 else None
        app.wiring = {"chat": chat, "fallback": fallback, "retrieval": retr}
        app.nodes[fallback]["standby"] = app.nodes[cloud]["standby"] = True  # carries traffic only on failures
        app.edges = [("app", chat), (chat, ms), ("app", fallback), (fallback, cloud)] + \
            ([("app", retr[0]), ("app", retr[1])] if retr else [])
    elif family == "doc_pipeline":
        p1 = _provider(app, rng)
        p2 = _provider(app, rng, exclude=(app.nodes[p1]["provider"],))
        guard = _guardrail(app, rng, nm, key) if rng.random() < 0.7 else None
        extractor = _llm(app, rng, nm, "extractor", p1, in_med=rng.choice([2500, 4000]), out_med=300)
        store = _mcp(app, rng, nm)
        summarizer = _llm(app, rng, nm, "summarizer", p2, guardrail=guard)
        app.wiring = {"extractor": extractor, "store": store, "summarizer": summarizer}
        app.edges = [("app", extractor), (extractor, p1), ("app", store), ("app", summarizer), (summarizer, p2)] + \
            ([(summarizer, guard)] if guard else [])
    elif family == "router_cascade":
        ms = _model_server(app, rng, nm, f"{app.name}-small")
        cloud = _provider(app, rng)
        small = _llm(app, rng, nm, "small", ms)
        large = _llm(app, rng, nm, "large", cloud, tier="large")
        retr = _retrieval(app, rng, nm, key) if rng.random() < 0.5 else None
        app.wiring = {"small": small, "large": large, "retrieval": retr, "escalate": rng.uniform(0.15, 0.35)}
        app.edges = [("app", small), (small, ms), ("app", large), (large, cloud)] + \
            ([("app", retr[0]), ("app", retr[1])] if retr else [])
    else:
        raise ValueError(family)
    return app
