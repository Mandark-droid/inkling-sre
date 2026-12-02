"""ORCA-bench incident -> training items (training only; ORCA-bench is not in the eval).

Source: the incident ground-truth files of the ORCA-bench repo (`share-2w/json/*.json`): for each injected incident
(an OpenTelemetry Demo feature flag) the observed symptoms (metrics with their PromQL query, change type and onset;
logs; traces; user-facing frontend symptoms) and which signals are the root cause.

The prompt shows what an on-call engineer would observe: the user-facing symptom and the signals, shuffled, with no
`signal_layer`, no `description`/`cause`/`mechanism` text, and the flag name masked wherever it appears. Each
incident gives several variants that drop some signals but always keep at least one root-cause signal.

Gold: the root-cause service(s) (any one counts) and the feature flag as the fault label. Scored with the RCAEval
rule (inkling_sre/reward.py); an LLM rubric judge over `mechanism` may be added at training time.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path

# Application services of the OpenTelemetry Demo (patches/docker-compose.yml), minus the observability stack.
SERVICES = ["accounting", "ad", "cart", "checkout", "currency", "email", "fraud-detection", "frontend",
            "frontend-proxy", "image-provider", "kafka", "llm", "load-generator", "payment", "postgresql",
            "product-catalog", "product-reviews", "quote", "recommendation", "shipping", "valkey-cart", "flagd"]

# The demo's feature flags and the service whose code they change (union with the root-cause labels of each file).
FLAG_SERVICE = {
    "adHighCpu": ["ad"], "adManualGc": ["ad"], "adFailure": ["ad"], "imageSlowLoad": ["image-provider"],
    "kafkaQueueProblems": ["checkout"], "loadGeneratorFloodHomepage": ["load-generator"], "cartFailure": ["cart"],
    "paymentFailure": ["payment"], "paymentUnreachable": ["checkout"], "productCatalogFailure": ["product-catalog"],
    "recommendationCacheFailure": ["recommendation"],
}
FLAG_HINTS = {
    "adHighCpu": "ad service CPU load", "adManualGc": "ad service forced garbage collection",
    "adFailure": "ad service request failures", "imageSlowLoad": "slow product image loading",
    "kafkaQueueProblems": "Kafka queue overload and consumer delay", "loadGeneratorFloodHomepage":
    "homepage request flood from the load generator", "cartFailure": "cart service failures",
    "paymentFailure": "payment charge failures", "paymentUnreachable": "payment service unreachable from checkout",
    "productCatalogFailure": "product catalog lookup failures", "recommendationCacheFailure":
    "recommendation cache leak",
}
VARIANTS = 4
KEEP = 0.7


def _service_of(labels: dict) -> str | None:
    for key in ("service_name", "container_name", "k8s_deployment_name"):
        if labels.get(key) in SERVICES:
            return labels[key]
    job = labels.get("job", "")
    if job.split("/")[-1] in SERVICES:
        return job.split("/")[-1]
    m = re.match(r"oteldemo\.(\w+)Service", labels.get("rpc_service", ""))
    if m:
        name = re.sub(r"(?<!^)(?=[A-Z])", "-", m.group(1)).lower()
        return name if name in SERVICES else None
    return None


def gold_components(incident: dict) -> list[str]:
    comps = set(FLAG_SERVICE.get(incident["feature_flag"], []))
    for m in incident["symptoms"].get("metrics", []):
        if m.get("signal_layer") == "root_cause":
            s = _service_of(m.get("defining_labels", {}))
            if s:
                comps.add(s)
    return sorted(comps)


def _mask(text: str, flag: str) -> str:
    pattern = re.compile(re.escape(flag), re.IGNORECASE)
    words = re.sub(r"(?<!^)(?=[A-Z])", " ", flag)
    return re.compile(re.escape(words), re.IGNORECASE).sub("<flag>", pattern.sub("<flag>", text))


def signals(incident: dict) -> list[tuple[str, bool]]:
    """(observation line, is_root_cause) for every signal; no explanatory text."""
    out = []
    for m in incident["symptoms"].get("metrics", []):
        rc = m.get("signal_layer") == "root_cause"
        for v in m.get("variants", []):
            onset = v.get("onset_utc", "time unknown")
            kind = re.match(r"[A-Za-z_]+", str(v.get("type") or "changed"))
            kind = kind.group(0) if kind else "changed"
            out.append((f"metric {v.get('query', m['metric_family'])}: {kind} from {onset}", rc))
    for l in incident["symptoms"].get("logs", []):
        out.append((f"log [{l.get('source', 'unknown')}] \"{l['name']}\"", False))
    for t in incident["symptoms"].get("traces", []):
        chain = t.get("call_chain")
        chain = " -> ".join(chain) if isinstance(chain, list) else str(chain or "")
        out.append((f"trace pattern \"{t['name']}\"" + (f": {chain}" if chain else ""), False))
    for f in incident["symptoms"].get("frontend", []):
        caller = f.get("calling_service")
        out.append((f"frontend {f.get('route', '?')}: {str(f.get('symptom_type') or 'degraded').replace('_', ' ')}"
                    + (f" (called by {caller})" if caller else ""), False))
    return out


def user_issue(incident: dict) -> str:
    fe = incident["symptoms"].get("frontend", [])
    if fe:
        f = fe[0]
        return f"Users report a {f.get('symptom_type', 'problem').replace('_', ' ')} on {f.get('route', 'the site')}."
    return "Alerts fired on the shop; no user report yet."


def instructions() -> str:
    return "\n".join([
        "You are an SRE on call. Find the root cause of the incident from the observations above.",
        "Reason briefly from the evidence, then end your answer with exactly these two lines:",
        "ROOT_CAUSE_COMPONENT: <one component from the candidate list>",
        "FAULT_TYPE: <one fault label from the list>",
        "",
        "Candidate components: " + ", ".join(SERVICES),
        "Fault labels (feature flags of the demo): " + "; ".join(f"{k} ({v})" for k, v in FLAG_HINTS.items()),
    ])


def build_items(path: Path) -> list[dict]:
    incident = json.loads(path.read_text(encoding="utf-8"))
    flag = incident["feature_flag"]
    comps = gold_components(incident)
    sigs = [(_mask(text, flag), rc) for text, rc in signals(incident)]
    if not comps or not sigs:
        return []
    items = []
    for v in range(VARIANTS):
        rng = random.Random(f"{path.stem}:{v}")
        kept = [s for s in sigs if v == 0 or rng.random() < KEEP]
        if not any(rc for _, rc in kept):
            roots = [s for s in sigs if s[1]]
            if roots:
                kept.append(rng.choice(roots))
        rng.shuffle(kept)
        prompt = "\n".join([
            "# Incident in the OpenTelemetry Demo shop (microservices)",
            f"Reported around {incident['incident_time'][:16].replace('T', ' ')} UTC. {user_issue(incident)}",
            "",
            "## Observed signals",
            *[f"- {text}" for text, _ in kept],
            "",
            instructions(),
        ])
        key = f"{path.stem}:{v}"
        items.append({
            "id": "orcabench-" + hashlib.sha256(key.encode()).hexdigest()[:12],
            "benchmark": "orcabench",
            "source": f"ORCA-bench incident {path.stem}",
            "system": "otel-demo",
            "split": "train",
            "prompt": prompt,
            "candidates": SERVICES,
            "gold": [{"component": comps, "reason": flag}],
            "mechanism": incident.get("mechanism", ""),
        })
    return items


def main(argv: list[str]) -> None:
    src, out = Path(argv[0]), Path(argv[1])
    n = 0
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for p in sorted(src.glob("*.json")):
            for it in build_items(p):
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
                n += 1
    print(out, n)


if __name__ == "__main__":
    import sys

    main(sys.argv[1:])
