"""Cloud-OpsBench (LLM4Ops, MIT) Online Boutique incident -> one prompt item with a compact, answer-blind digest.

Cloud-OpsBench preserves each incident as a Kubernetes state snapshot (kubectl outputs, container logs, alerts and,
for some categories, service metrics) for an agent to query with tools. We turn the snapshot into one digest, as
for RCAEval, using the same rules for every case and never the ground truth, milestones or golden trajectories:

- the reported symptom (the benchmark's query) and the alerts;
- the pod table, and the Events / State lines of every pod that is not Running and ready or has restarted;
- configuration drift: lines of `kubectl describe` (deployments, services, endpoints, nodes, service accounts,
  quotas, volumes) that differ from what that object shows in most snapshots of the same system. This is the
  on-call habit of diffing against the last known good manifest; the baseline is computed over all cases of the
  system, so it carries no per-case label;
- logs: per service, error and warning lines as templates with counts;
- metrics (when the snapshot has them): the series that moved most within the window.

Gold: the fault object (`app/<service>`, `namespace/<ns>` or `node/<name>`) as the component and the benchmark's
root-cause label as the fault. Scored with the RCAEval rule (inkling_sre/reward.py). TrainTicket cases are not
converted: Train Ticket is a held-out eval system in RCAEval.

Build-time code: standard library only, but reads ~2 GB of snapshots.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

MAX_CHARS = 16_000
DRIFT_LINES_PER_OBJECT = 8
DRIFT_OBJECTS = 14
LOG_TEMPLATES_PER_SERVICE = 3
LOG_SERVICES = 8
TOP_METRICS = 12
RARE = 0.1
USUAL = 0.85

DESCRIBE_KINDS = ("deployments", "services", "endpoints", "nodes", "serviceaccounts", "resourcequota",
                  "persistentvolumeclaims", "persistentvolumes", "storageclasses", "configmaps")

_VOLATILE = [
    (re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I), "<uid>"),
    (re.compile(r"\b(\w[\w-]*?)-[a-z0-9]{8,10}-[a-z0-9]{5}\b"), r"\1-<pod>"),
    (re.compile(r"\b(\w[\w-]*?)-[a-f0-9]{8,10}\b"), r"\1-<rs>"),
    (re.compile(r"\b\d{1,3}(\.\d{1,3}){3}(:\d+)?\b"), "<ip>"),
    (re.compile(r"\b(Mon|Tue|Wed|Thu|Fri|Sat|Sun), \d{1,2} \w{3} \d{4} [\d:]+ [+-]\d{4}\b"), "<date>"),
    (re.compile(r"\b\d{4}-\d{2}-\d{2}[T ][\d:.]+Z?([+-]\d{2}:?\d{2})?"), "<date>"),
    (re.compile(r"\(x\d+ over [\dsmhd]+\)"), ""),
    (re.compile(r"\b\d+(\.\d+)?(s|m|h|d)(\d+(s|m|h|d))*\b(?! ?[A-Za-z(])"), "<age>"),
    (re.compile(r"\b(resourceVersion|ResourceVersion)\S*"), ""),
]


_IP = re.compile(r"\b\d{1,3}(\.\d{1,3}){3}\b")
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(\.[\w-]+)+\b")


def scrub(text: str) -> str:
    """Pod/node IPs and the demo shop's generated customer emails carry no diagnostic signal; masked so the
    published data holds no addresses."""
    return _EMAIL.sub("<email>", _IP.sub("<ip>", text))


def item_id(case_key: str) -> str:
    return "cloudopsbench-" + hashlib.sha256(case_key.encode()).hexdigest()[:12]


def stable(line: str) -> str:
    for pat, rep in _VOLATILE:
        line = pat.sub(rep, line)
    return re.sub(r"\s+", " ", line).strip()


def _key(cmd: str) -> str:
    return stable(cmd)


def describe_outputs(states: dict) -> dict[str, str]:
    """`kubectl describe <kind> <name> -n ns` outputs worth diffing, keyed by a stable name (no pod hashes)."""
    out = {}
    for cmd, text in states.items():
        parts = cmd.split()
        if len(parts) < 4 or parts[1] != "describe" or parts[2] not in DESCRIBE_KINDS or not text:
            continue
        if parts[3].startswith("-"):
            continue  # a describe of the whole kind repeats the per-object ones
        out[_key(" ".join(parts[2:4]))] = str(text)
    return out


def _lines(text: str) -> list[str]:
    seen, out = set(), []
    for raw in text.splitlines():
        s = stable(raw)
        if s and s not in seen and not set(s) <= set("-= "):
            seen.add(s)
            out.append(s)
    return out


def era(states: dict) -> str:
    """Containers per pod in most rows of the pod table (2 when a service-mesh sidecar is injected). Snapshots were
    recorded on two cluster set-ups whose manifests differ in many lines, so each is diffed against its own set-up.
    Read from the snapshot itself, never from the label."""
    table = next((str(v) for k, v in states.items() if re.fullmatch(r"kubectl get pods -n \S+", k) and v), "")
    counts = Counter(re.findall(r"\s\d+/(\d+)\s", table))
    return counts.most_common(1)[0][0] if counts else "?"


def build_baseline(snapshots: list[dict]) -> dict[tuple[str, str], dict[str, float]]:
    """For each set-up and describe output: the share of that set-up's snapshots having the output that show each
    stable line."""
    counts: dict[tuple[str, str], Counter] = defaultdict(Counter)
    present: Counter = Counter()
    for states in snapshots:
        e = era(states)
        for name, text in describe_outputs(states).items():
            present[(e, name)] += 1
            counts[(e, name)].update(set(_lines(text)))
    return {key: {line: n / present[key] for line, n in c.items()} for key, c in counts.items()}


def _readable(line: str) -> str:
    return line.replace("<age>", "").replace("<pod>", "*").replace("<rs>", "*").strip()


# Node allocation tables (which pods landed where, summed requests) and raw capacity figures change with every
# schedule; they are noise for a config diff. Scheduling evidence is in the pod table and pod events instead.
_DRIFT_NOISE = re.compile(r"^(\S+ \S+ \S+ \(\d+%\) |Non-terminated Pods:|(cpu|memory|ephemeral-storage|pods|"
                          r"hugepages-\w+) \S+ \(\d+%\)|memory: \d+Ki$|"
                          r"Normal |Type Reason|Events:$|Allocated resources:|Resource Requests Limits)")


def drift_section(states: dict, baseline: dict[tuple[str, str], dict[str, float]]) -> list[str]:
    """A line counts as added when fewer than RARE of the set-up's snapshots show it, and as missing when at least
    USUAL of them do. Lines in between belong to a legitimate variant of the set-up and are not shown."""
    rows, e = [], era(states)
    for name, text in sorted(describe_outputs(states).items()):
        share = baseline.get((e, name))
        if share is None:
            rows.append((name, ["(object not seen in other snapshots)"]))
            continue
        lines = _lines(text)
        added = [f"+ {_readable(l)}" for l in lines if share.get(l, 0) < RARE and not _DRIFT_NOISE.match(l)]
        removed = [f"- {_readable(l)}" for l, s in sorted(share.items())
                   if s >= USUAL and l not in set(lines) and not _DRIFT_NOISE.match(l)]
        if added or removed:
            rows.append((name, (added + removed)[:DRIFT_LINES_PER_OBJECT]))
    if not rows:
        return ["## Configuration drift (kubectl describe vs. the usual state of this system)", "- none"]
    rows.sort(key=lambda r: (-len(r[1]), r[0]))
    out = ["## Configuration drift (kubectl describe vs. the usual state of this system; + only here, - missing here)"]
    for name, lines in rows[:DRIFT_OBJECTS]:
        out.append(f"{name}:")
        out += [f"  {l}" for l in lines]
    if len(rows) > DRIFT_OBJECTS:
        out.append(f"(+{len(rows) - DRIFT_OBJECTS} more objects with smaller drift)")
    return out


_POD_ROW = re.compile(r"^(\S+)\s+(\d+)/(\d+)\s+(\S+)\s+(\d+)")


def pod_section(states: dict, namespace: str) -> tuple[list[str], list[str]]:
    table = states.get(f"kubectl get pods -n {namespace} -o wide") or states.get(f"kubectl get pods -n {namespace}")
    if not table:
        return ["## Pods", "(no pod listing in the snapshot)"], []
    lines = ["## Pods (kubectl get pods -o wide)"]
    rows = [r for r in str(table).splitlines() if r.strip()]
    lines += [re.sub(r"\s{2,}", "  ", r) for r in rows]
    unhealthy = []
    for r in rows[1:]:
        m = _POD_ROW.match(r)
        if m and (m.group(2) != m.group(3) or m.group(4) != "Running" or m.group(5) != "0"):
            unhealthy.append(m.group(1))
    return lines, unhealthy


def pod_details(states: dict, pods: list[str], namespace: str) -> list[str]:
    out = []
    for pod in pods[:6]:
        text = states.get(f"kubectl describe pods {pod} -n {namespace}")
        if not text:
            continue
        keep, in_events = [], False
        for raw in str(text).splitlines():
            s = raw.strip()
            if raw.startswith("Events:"):
                in_events = True
                continue
            if in_events:
                if s and not s.startswith(("Type", "----")):
                    keep.append("  event: " + re.sub(r"\s{2,}", "  ", s))
            elif re.match(r"(State|Last State|Reason|Exit Code|Message|Ready|Restart Count|Node|Status):", s):
                keep.append("  " + re.sub(r"\s{2,}", " ", s))
        keep = list(dict.fromkeys(keep))  # init and app containers often repeat the same state lines
        if keep:
            out.append(f"{pod}:")
            out += keep[:12]
    return (["## Unhealthy pods (kubectl describe: state and events)"] + out) if out else []


_LEVEL = re.compile(r"\b(error|err|warn|warning|fatal|panic|exception|fail(ed|ure)?|refused|timeout|"
                    r"unavailable|denied|killed|oom)\b", re.I)
_LOG_SUBS = [
    (re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I), "<uuid>"),
    (re.compile(r"\b[0-9a-f]{16,}\b", re.I), "<hex>"),
    (re.compile(r"\b(?=[A-Za-z0-9]*\d)(?=[A-Za-z0-9]*[A-Za-z])[A-Za-z0-9]{6,}\b"), "<id>"),
    (re.compile(r"\d+(\.\d+)?"), "<n>"),
]


_INFO = re.compile(r"^(info|debug)\b", re.I)


def _log_message(line: str) -> str:
    line = re.sub(r"^\S*\d{4}-\d{2}-\d{2}T\S+\s+", "", line.strip())
    if line.startswith("{"):
        try:
            rec = json.loads(line)
            msg = rec.get("message") or rec.get("msg") or ""
            err = rec.get("error") or rec.get("err") or ""
            level = str(rec.get("severity") or rec.get("level") or "").lower()
            line = f"{msg} {err}".strip() or line
            if level in ("info", "debug") and not err:
                line = "info " + line
        except (ValueError, AttributeError):
            pass
    for pat, rep in _LOG_SUBS:
        line = pat.sub(rep, line)
    return re.sub(r"\s+", " ", line)[:160]


def log_section(logs: dict) -> list[str]:
    per_service = []
    for svc, lines in logs.items():
        if not isinstance(lines, list):
            continue
        hits = Counter(m for m in (_log_message(l) for l in lines if isinstance(l, str) and _LEVEL.search(l))
                       if not _INFO.match(m))
        if hits:
            per_service.append((sum(hits.values()), svc, hits.most_common(LOG_TEMPLATES_PER_SERVICE), len(lines)))
    if not per_service:
        return ["## Logs", "- no error or warning lines in any service"]
    per_service.sort(key=lambda r: (-r[0], r[1]))
    out = ["## Logs (error/warning lines per service, as templates with counts)"]
    for n, svc, top, total in per_service[:LOG_SERVICES]:
        out.append(f"- {svc}: {n} of {total} lines")
        out += [f"    {c}x \"{t}\"" for t, c in top]
    return out


def alert_section(alert: dict) -> list[str]:
    alerts = alert.get("alerts") if isinstance(alert, dict) else None
    if not alerts:
        return ["## Alerts", "- none firing"]
    out = ["## Alerts"]
    for a in alerts[:10]:
        if not isinstance(a, dict) or not a.get("name"):
            continue
        ev = "; ".join(str(e) for e in (a.get("evidence") or [])[:3])
        out.append(f"- {a.get('type', '')} {a.get('name', '')} {a.get('status', '')}: {ev}"[:400])
    return out


def metric_section(csv_text: str) -> list[str]:
    rows = list(csv.reader(io.StringIO(csv_text.lstrip("﻿"))))
    if len(rows) < 6:
        return []
    header, data = rows[0], rows[1:]
    half = len(data) // 2
    scored = []
    for j, col in enumerate(header[1:], start=1):
        vals = []
        for r in data:
            try:
                vals.append(float(r[j]))
            except (ValueError, IndexError):
                vals.append(float("nan"))
        a = [v for v in vals[:half] if not math.isnan(v)]
        b = [v for v in vals[half:] if not math.isnan(v)]
        if not a or not b:
            if a and not b:
                scored.append((50.0, col, sorted(a)[len(a) // 2], None))
            continue
        ma, mb = sorted(a)[len(a) // 2], sorted(b)[len(b) // 2]
        mad = sorted(abs(v - ma) for v in a)[len(a) // 2] * 1.4826
        z = abs(mb - ma) / max(mad, 1e-3 * abs(ma), 1e-9)
        scored.append((z, col, ma, mb))
    scored.sort(key=lambda r: (-r[0], r[1]))
    out = ["## Metrics (median first half -> second half of the window; z = shift in first-half MADs)"]
    for z, col, ma, mb in scored[:TOP_METRICS]:
        after = "no data" if mb is None else f"{mb:.4g}"
        out.append(f"- {col}: {ma:.4g} -> {after} (z {min(z, 999):.1f})")
    return out


def nodes(states: dict) -> list[str]:
    names = set()
    for cmd in states:
        parts = cmd.split()
        if len(parts) >= 4 and parts[1] in ("get", "describe") and parts[2] == "nodes" and not parts[3].startswith("-"):
            names.add(parts[3])
    return sorted(names)


def services(logs: dict, states: dict, namespace: str) -> list[str]:
    """Workloads: deployments and statefulsets in the namespace, plus services whose logs were collected (log keys
    may carry a `.<container>` or `.previous` suffix)."""
    names = {k.split(".", 1)[0] for k, v in logs.items() if isinstance(v, list)}
    for kind in ("deployments", "statefulsets"):
        for row in str(states.get(f"kubectl get {kind} -n {namespace}") or "").splitlines()[1:]:
            if row.split() and not row.startswith("No resources"):
                names.add(row.split()[0])
    return sorted(n for n in names if n and not n.endswith("-external"))


def instructions(components: list[str], faults: list[str]) -> str:
    return "\n".join([
        "You are an SRE on call. Find the root cause of the incident from the cluster snapshot above.",
        "Reason briefly from the evidence, then end your answer with exactly these two lines:",
        "ROOT_CAUSE_COMPONENT: <one component from the candidate list>",
        "FAULT_TYPE: <one fault label from the list>",
        "",
        "Candidate components: " + ", ".join(components),
        "Fault labels: " + ", ".join(faults),
    ])


def load_case(case_dir: Path) -> dict:
    raw = case_dir / "raw_data"
    read = lambda name: json.loads((raw / name).read_text(encoding="utf-8")) if (raw / name).exists() else {}
    return {
        "metadata": json.loads((case_dir / "metadata.json").read_text(encoding="utf-8")),
        "states": read("k8s_states.json"),
        "logs": read("logs.json"),
        "alert": read("alert.json"),
        "metrics": (raw / "metrics.csv").read_text(encoding="utf-8") if (raw / "metrics.csv").exists() else "",
    }


def build_item(case_key: str, case: dict, baseline: dict, faults: list[str]) -> dict:
    meta, states, ns = case["metadata"], case["states"], case["metadata"]["namespace"]
    gold = meta["result"]
    pod_lines, unhealthy = pod_section(states, ns)
    components = [f"app/{s}" for s in services(case["logs"], states, ns)] + [f"namespace/{ns}"] + \
                 [f"node/{n}" for n in nodes(states)]
    if gold["fault_object"] not in components:
        raise ValueError(f"{case_key}: fault object {gold['fault_object']} is not among the snapshot's components")
    parts = [f"# Incident in Online Boutique (Kubernetes namespace `{ns}`)",
             f"Reported symptom: {meta['query']}", "", *alert_section(case["alert"]), "", *pod_lines]
    for section in (pod_details(states, unhealthy, ns), drift_section(states, baseline), log_section(case["logs"]),
                    metric_section(case["metrics"]) if case["metrics"] else []):
        if section:
            parts += ["", *section]
    digest = scrub("\n".join(parts))
    if len(digest) > MAX_CHARS:
        digest = digest[:MAX_CHARS].rsplit("\n", 1)[0] + "\n(digest truncated)"
    return {
        "id": item_id(case_key),
        "benchmark": "cloudopsbench",
        "source": f"Cloud-OpsBench {case_key}",
        "system": "ob-k8s",
        "split": "train",
        "difficulty": meta.get("difficulty"),
        "prompt": digest + "\n\n" + instructions(components, faults),
        "candidates": components,
        "gold": [{"component": gold["fault_object"], "reason": gold["root_cause"]}],
    }
