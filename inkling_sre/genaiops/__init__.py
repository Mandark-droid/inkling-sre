"""Synthetic root-cause tasks for GenAI applications, in OpenTelemetry GenAI telemetry.

Each task is one application (a graph of LLM call sites, providers, self-hosted model servers, agents, MCP tool
servers, embedders, vector stores and guardrails), a healthy baseline window and an incident window with one injected
root-cause fault (or none) plus unrelated decoys. Requests are simulated span by span, using the span names, attribute
keys, metric names, units and dimensions that the `genai-otel-instrument` package emits; the digest shown to the model
is built from those spans and metrics only. The answer key is kept apart from the digest.

Fully offline and seeded: the same seed gives byte-identical output. Standard library only.

    python -m inkling_sre.genaiops.build --out <dir> --seed 0
"""
