"""Fixed vocabularies: providers, models, frameworks, name pools, fault labels.

Span names, attribute keys and metric names follow the `genai-otel-instrument` package. Model prices are
illustrative (USD per million tokens), not a price list.
"""

# provider name -> (endpoint host, LLM span name, list of (model, $in, $out, $cache_read, context window))
PROVIDERS = {
    "openai": ("api.openai.com", "openai.chat.completion", [
        ("gpt-4o-mini", 0.15, 0.60, 0.075, 128000), ("gpt-4.1-mini", 0.40, 1.60, 0.10, 1000000),
        ("gpt-4o", 2.50, 10.0, 1.25, 128000), ("gpt-4.1", 2.00, 8.00, 0.50, 1000000)]),
    "anthropic": ("api.anthropic.com", "anthropic.messages.create", [
        ("claude-haiku-3-5", 0.80, 4.00, 0.08, 200000), ("claude-sonnet-4", 3.00, 15.0, 0.30, 200000),
        ("claude-opus-4", 15.0, 75.0, 1.50, 200000)]),
    "mistralai": ("api.mistral.ai", "mistralai.chat.complete", [
        ("mistral-small-latest", 0.10, 0.30, 0.10, 128000), ("mistral-medium-latest", 0.40, 2.00, 0.40, 128000),
        ("mistral-large-latest", 2.00, 6.00, 2.00, 128000)]),
    "groq": ("api.groq.com", "groq.chat.completions", [
        ("llama-3.1-8b-instant", 0.05, 0.08, 0.05, 128000), ("llama-3.3-70b-versatile", 0.59, 0.79, 0.59, 128000)]),
    "together": ("api.together.xyz", "together.chat.completion", [
        ("meta-llama/Llama-3.3-70B-Instruct-Turbo", 0.88, 0.88, 0.88, 128000),
        ("Qwen/Qwen2.5-72B-Instruct-Turbo", 1.20, 1.20, 1.20, 32768)]),
    "google": ("generativelanguage.googleapis.com", "google.genai.models.generate_content", [
        ("gemini-2.0-flash", 0.10, 0.40, 0.025, 1000000), ("gemini-2.5-pro", 1.25, 10.0, 0.31, 1000000)]),
}

# Self-hosted serving: (engine, model, context window); spans go through the OpenAI client to the engine's server
SELF_HOSTED_MODELS = [("vllm", "Qwen/Qwen2.5-7B-Instruct", 32768), ("vllm", "meta-llama/Llama-3.1-8B-Instruct", 131072),
                      ("vllm", "mistralai/Mistral-Small-24B-Instruct-2501", 32768),
                      ("vllm", "Qwen/Qwen2.5-32B-Instruct", 32768)]
GPU_TYPES = [("NVIDIA L4", 23034), ("NVIDIA A10G", 23028), ("NVIDIA L40S", 46068), ("NVIDIA A100-SXM4-80GB", 81920),
             ("NVIDIA H100 80GB HBM3", 81559)]

EMBEDDING_MODELS = [("text-embedding-3-small", 1536), ("text-embedding-3-large", 3072),
                    ("BAAI/bge-base-en-v1.5", 768), ("BAAI/bge-large-en-v1.5", 1024),
                    ("nomic-embed-text-v1.5", 768)]
VECTOR_DBS = {"qdrant": "qdrant.search", "chromadb": "chroma.query", "pinecone": "pinecone.index.query",
              "milvus": "milvus.search", "weaviate": "weaviate.query", "lancedb": "lancedb.search"}

# framework -> (agent span name, budget error raised when the iteration budget runs out)
FRAMEWORKS = {
    "langgraph": ("langgraph.graph.invoke", "GraphRecursionError"),
    "openai_agents": ("openai_agents.runner.run", "MaxTurnsExceeded"),
    "crewai": ("crewai.agent.execution", "AgentMaxIterationsError"),
    "pydantic_ai": ("pydantic_ai.agent.run", "UsageLimitExceeded"),
    "google_adk": ("google_adk.runner.run", "MaxIterationsError"),
}

GUARDRAIL_DETECTORS = ["prompt_injection", "pii", "toxicity", "restricted_topics"]

# Neutral name pools. No real company or product names.
APP_NAMES = ["atlas", "beacon", "cedar", "delta", "fjord", "garnet", "harbor", "iris", "juniper", "kestrel", "lumen",
             "maple", "nimbus", "onyx", "pylon", "quartz", "raven", "sierra", "tundra", "umber", "vesper", "willow",
             "yarrow", "zephyr", "cobalt", "aspen", "basalt", "coral", "dune", "ember", "flint", "glacier"]
ROLES = {
    "answer": ["answer-writer", "responder", "reply-drafter", "answer-composer"],
    "planner": ["planner", "step-planner", "task-planner", "reasoner"],
    "router": ["intent-router", "triage", "dispatcher", "classifier"],
    "summarizer": ["summarizer", "digest-writer", "report-writer"],
    "extractor": ["field-extractor", "form-reader", "doc-parser"],
    "small": ["fast-path", "draft-model", "first-pass"],
    "large": ["escalation", "deep-path", "second-pass"],
}
SUBAGENT_NAMES = ["research-agent", "billing-agent", "account-agent", "scheduling-agent", "support-agent",
                  "inventory-agent", "returns-agent", "compliance-agent"]
COLLECTIONS = ["kb-articles", "product-docs", "policy-notes", "support-faq", "runbooks", "release-notes",
               "contracts", "manuals", "help-center", "onboarding-guides"]
EMBEDDER_NAMES = ["query-embedder", "search-embedder", "doc-embedder"]
MCP_SERVERS = {
    "billing": [("get_invoice", "read-only"), ("list_charges", "read-only"), ("issue_refund", "mutating")],
    "inventory": [("check_stock", "read-only"), ("reserve_item", "mutating"), ("list_warehouses", "read-only")],
    "calendar": [("find_slots", "read-only"), ("book_slot", "mutating"), ("cancel_booking", "mutating")],
    "tickets": [("search_tickets", "read-only"), ("create_ticket", "mutating"), ("add_comment", "mutating")],
    "shipping": [("track_parcel", "read-only"), ("quote_rate", "read-only"), ("create_label", "mutating")],
    "accounts": [("get_profile", "read-only"), ("update_address", "mutating"), ("list_orders", "read-only")],
    "docstore": [("validate_fields", "read-only"), ("save_record", "mutating"), ("fetch_template", "read-only")],
    "notify": [("send_email", "mutating"), ("send_sms", "mutating")],
    "pricing": [("get_quote", "read-only"), ("apply_discount", "mutating")],
}

# Fault labels, the component kind each roots at, and the families' component kinds they need.
FAULTS = {
    "rate_limit": "provider",
    "provider_outage": "provider",
    "silent_model_fallback": "provider",
    "expensive_model_swap": "llm",
    "prompt_cache_invalidation": "llm",
    "context_overflow": "llm",
    "agent_loop": "agent",
    "wrong_tool_selection": "agent",
    "retrieval_empty": "vector_db",
    "stale_index": "vector_db",
    "vector_db_latency": "vector_db",
    "embedding_mismatch": "embedder",
    "tool_failure": "mcp",
    "tool_auth_expired": "mcp",
    "kv_cache_saturation": "model_server",
    "gpu_oom": "model_server",
    "gpu_thermal_throttle": "model_server",
    "guardrail_false_positive": "guardrail",
}
NONE = "none"
LABELS = sorted(FAULTS) + [NONE]

# Difficulty: share of requests the fault touches, and how many unrelated decoys run beside it.
LEVELS = {1: (0.75, 0), 2: (0.5, 1), 3: (0.35, 2), 4: (0.22, 3)}
