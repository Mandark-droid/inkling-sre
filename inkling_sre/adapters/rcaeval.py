"""RCAEval case -> one prompt item with a compact, deterministic telemetry digest.

The digest never contains the case directory name, which encodes the answer. It shows:
- the system, its candidate components (services seen in the metrics) and the allowed fault labels;
- the time the anomaly was reported (RCAEval's inject time, which every RCAEval method is given);
- metrics: the columns that moved most after that time, by robust z-score against the period before;
- logs (RE2/RE3): message templates whose rate changed most, and templates seen only after the report;
- traces (RE2/RE3 where present): per-service error rate and p90 latency before vs after, and error call edges.

Build-time code: needs pandas and pyarrow. The eval reads the built JSONL, not this module.
"""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

SYSTEM_NAMES = {"ob": "Online Boutique", "ss": "Sock Shop", "tt": "Train Ticket"}
FAULTS = {
    "RE1": {"cpu": "CPU stress", "mem": "memory stress", "disk": "disk I/O stress", "delay": "network delay",
            "loss": "network packet loss"},
    "RE2": {"cpu": "CPU stress", "mem": "memory stress", "disk": "disk I/O stress", "delay": "network delay",
            "loss": "network packet loss", "socket": "socket exhaustion"},
    "RE3": {f"f{i}": f"code-level fault F{i}" for i in range(1, 6)},
}
MAX_CHARS = 22_000  # ~6k tokens
TOP_METRICS = 25
TOP_TEMPLATES = 12
TOP_TRACE_ROWS = 12


def item_id(case: str) -> str:
    return "rcaeval-" + hashlib.sha256(case.encode()).hexdigest()[:12]


def _robust_z(before: pd.Series, after: pd.Series) -> tuple[float, float, float]:
    before, after = before.dropna(), after.dropna()
    if before.empty or after.empty:
        return float("nan"), float("nan"), 0.0
    med_b, med_a = float(before.median()), float(after.median())
    mad = float((before - med_b).abs().median()) * 1.4826
    scale = max(mad, 1e-3 * abs(med_b), 1e-9)
    return med_b, med_a, abs(med_a - med_b) / scale


def _fmt(x: float) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    ax = abs(x)
    if ax >= 1e6 or (0 < ax < 1e-3):
        return f"{x:.3g}"
    return f"{x:.4g}"


def metric_section(metrics: pd.DataFrame, t0: int) -> tuple[list[str], list[str]]:
    """Returns (lines, components). Components are the services that metric columns are named after."""
    before, after = metrics[metrics["time"] < t0], metrics[metrics["time"] >= t0]
    rows = []
    for col in metrics.columns:
        if col == "time":
            continue
        b, a, z = _robust_z(before[col], after[col])
        if not math.isnan(b):
            rows.append((z, col, b, a))
    rows.sort(key=lambda r: (-r[0], r[1]))
    components = sorted({c.split("_", 1)[0] for c in metrics.columns if c != "time" and "_" in c})

    per_comp: dict[str, float] = {}
    for z, col, _, _ in rows:
        comp = col.split("_", 1)[0]
        per_comp[comp] = max(per_comp.get(comp, 0.0), z)

    lines = ["## Metrics (median before -> median after the report; robust z = shift in before-period MADs)"]
    for z, col, b, a in rows[:TOP_METRICS]:
        lines.append(f"- {col}: {_fmt(b)} -> {_fmt(a)} (z {min(z, 999):.1f})")
    lines.append("Largest shift per component: " + ", ".join(
        f"{c} {min(z, 999):.1f}" for c, z in sorted(per_comp.items(), key=lambda kv: (-kv[1], kv[0]))[:15]))
    return lines, components


_TEMPLATE_SUBS = [
    (re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I), "<uuid>"),
    (re.compile(r"\b[0-9a-f]{16,}\b", re.I), "<hex>"),
    (re.compile(r"\b(?=[A-Za-z0-9]*\d)(?=[A-Za-z0-9]*[A-Za-z])[A-Za-z0-9]{6,}\b"), "<id>"),
    (re.compile(r"\d+(\.\d+)?"), "<n>"),
]


def template(msg: str) -> str:
    msg = str(msg)[:200]
    for pat, rep in _TEMPLATE_SUBS:
        msg = pat.sub(rep, msg)
    return re.sub(r"\s+", " ", msg).strip()


def log_section(logs: pd.DataFrame, t0: int) -> list[str]:
    if logs.empty:
        return []
    logs = logs.assign(tpl=logs["message"].map(template), after=logs["timestamp"] >= t0)
    span_b = max(int(t0 - logs["timestamp"].min()), 60) / 60
    span_a = max(int(logs["timestamp"].max() - t0), 60) / 60
    counts = logs.groupby(["container_name", "tpl", "after"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=[False, True], fill_value=0)
    rate_b, rate_a = counts[False] / span_b, counts[True] / span_a
    change = np.log2((rate_a + 0.1) / (rate_b + 0.1))
    table = pd.DataFrame({"rate_b": rate_b, "rate_a": rate_a, "change": change})
    table = table[(counts[False] + counts[True]) >= 3]
    table = table.reindex(table["change"].abs().sort_values(ascending=False).index)

    lines = ["## Logs (per-minute rate before -> after, message templates)"]
    for (container, tpl), r in table.head(TOP_TEMPLATES).iterrows():
        lines.append(f"- [{container}] \"{tpl[:150]}\": {r.rate_b:.2f}/min -> {r.rate_a:.2f}/min")
    new = table[(table["rate_b"] == 0) & (table["rate_a"] > 0)]
    if not new.empty:
        lines.append("Templates seen only after the report: " + "; ".join(
            f"[{c}] \"{t[:150]}\"" for c, t in list(new.index)[:6]))
    return lines


def _is_error(code) -> bool:
    if code is None or (isinstance(code, float) and math.isnan(code)) or code is pd.NA:
        return False
    code = int(code)
    return not (code == 0 or 200 <= code < 400)


def trace_section(traces: pd.DataFrame, t0: int) -> list[str]:
    if traces.empty:
        return []
    t = traces.assign(
        ts=traces["startTimeMillis"] // 1000,
        err=traces["statusCode"].map(_is_error),
    )
    t["after"] = t["ts"] >= t0
    g = t.groupby(["serviceName", "after"]).agg(n=("err", "size"), err=("err", "mean"),
                                                 p90=("duration", lambda s: s.quantile(0.9)))
    g = g.unstack().fillna(0)
    rows = []
    for svc in g.index:
        eb, ea = g.loc[svc, ("err", False)], g.loc[svc, ("err", True)]
        pb, pa = g.loc[svc, ("p90", False)], g.loc[svc, ("p90", True)]
        ratio = (pa + 1) / (pb + 1)
        rows.append((max(abs(ea - eb) * 10, abs(math.log2(ratio))), svc, eb, ea, pb, pa))
    rows.sort(key=lambda r: (-r[0], r[1]))
    lines = ["## Traces (per service: error rate and p90 span duration in us, before -> after)"]
    for _, svc, eb, ea, pb, pa in rows[:TOP_TRACE_ROWS]:
        lines.append(f"- {svc}: errors {eb:.1%} -> {ea:.1%}; p90 {pb:.0f} -> {pa:.0f}")

    errs = t[t["err"] & t["after"]]
    if not errs.empty:
        parents = t[["spanID", "serviceName"]].rename(columns={"spanID": "parentSpanID", "serviceName": "caller"})
        edges = errs.merge(parents, on="parentSpanID", how="left")
        edges["caller"] = edges["caller"].fillna("(root)")
        top = edges.groupby(["caller", "serviceName"]).size().sort_values(ascending=False).head(8)
        lines.append("Error spans after the report, caller -> callee: " + "; ".join(
            f"{a} -> {b} ({n})" for (a, b), n in top.items()))
    return lines


def instructions(suite: str, components: list[str]) -> str:
    faults = FAULTS[suite]
    return "\n".join([
        "You are an SRE on call. Find the root cause of the incident from the telemetry digest above.",
        "Reason briefly from the evidence, then end your answer with exactly these two lines:",
        "ROOT_CAUSE_COMPONENT: <one component from the candidate list>",
        "FAULT_TYPE: <one fault label from the list>",
        "",
        "Candidate components: " + ", ".join(components),
        "Fault labels: " + "; ".join(f"{k} ({v})" for k, v in faults.items()),
    ])


def build_item(case_dir: Path, row: dict, split: str) -> dict:
    t0 = int(Path(case_dir, "inject_time.txt").read_text().strip())
    metrics = pd.read_parquet(case_dir / "metrics.parquet")
    m_lines, components = metric_section(metrics, t0)
    if row["root_cause_service"] not in components:
        components = sorted(set(components) | {row["root_cause_service"]})
    parts = [
        f"# Incident in {SYSTEM_NAMES[row['system']]} (microservices)",
        f"An anomaly was reported at unix time {t0}. Telemetry covers {int(metrics['time'].min())} to "
        f"{int(metrics['time'].max())}.",
        "",
        *m_lines,
    ]
    for name, section in (("logs.parquet", log_section), ("traces.parquet", trace_section)):
        path = case_dir / name
        if path.exists():
            frame = pd.read_parquet(path)
            if name == "logs.parquet":
                frame = frame.dropna(subset=["timestamp"])
            lines = section(frame, t0)
            if lines:
                parts += ["", *lines]
    digest = "\n".join(parts)
    if len(digest) > MAX_CHARS:
        digest = digest[:MAX_CHARS].rsplit("\n", 1)[0] + "\n(digest truncated)"
    prompt = digest + "\n\n" + instructions(row["suite"], components)
    return {
        "id": item_id(row["case"]),
        "benchmark": "rcaeval",
        "source": f"RCAEval {row['dataset']}",
        "system": row["system"],
        "split": split,
        "prompt": prompt,
        "candidates": components,
        "gold": [{"component": row["root_cause_service"], "reason": row["fault"]}],
    }
