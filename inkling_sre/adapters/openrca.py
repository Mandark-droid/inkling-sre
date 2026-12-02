"""OpenRCA (microsoft/OpenRCA) queries as prompt items.

One item is one OpenRCA query: a time window of a day's telemetry, the number of failures in it, and the fields asked
(task_1..task_7: some subset of occurrence time, component, reason). The prompt is a deterministic digest of that
window: metric series ranked by how far they move from the hour before the window (with the minute each first
moves), per-component trace latency and errors, and log templates whose rate changes. The candidate components and
reasons are OpenRCA's own lists (rca/baseline/rca_agent/prompt/basic_prompt_*.py, MIT). Times are UTC+8, as in
OpenRCA. Gold comes from the query's scoring points and is scored as OpenRCA's evaluate.py does (reward.py).

Data layout (the HF mirror's archives, extracted): <system dir>/{query.csv, record.csv, telemetry/<YYYY_MM_DD>/...}.
"""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from inkling_sre.adapters.rcaeval import _fmt, template

TZ = timezone(timedelta(hours=8))
BASELINE_S = 3600
MAX_CHARS = 22_000
TOP_METRICS = 30
PER_COMPONENT = 4
SUSTAIN = 3  # samples (minutes) a shift must hold to rank
TOP_TRACE_ROWS = 12
TOP_TEMPLATES = 12

TASK_FIELDS = {
    "task_1": ("time",), "task_2": ("reason",), "task_3": ("component",), "task_4": ("time", "reason"),
    "task_5": ("time", "component"), "task_6": ("component", "reason"), "task_7": ("time", "component", "reason"),
}
LINE = {"time": "ROOT_CAUSE_TIME: <YYYY-MM-DD HH:MM:SS>", "component": "ROOT_CAUSE_COMPONENT: <component>",
        "reason": "FAULT_TYPE: <reason>"}

_TELECOM_COMPONENTS = ([f"os_{i:03d}" for i in range(1, 23)] + [f"docker_{i:03d}" for i in range(1, 9)]
                       + [f"db_{i:03d}" for i in range(1, 14)])
_MARKET_SERVICES = ["frontend", "shippingservice", "checkoutservice", "currencyservice", "adservice", "emailservice",
                    "cartservice", "productcatalogservice", "recommendationservice", "paymentservice"]
_MARKET_COMPONENTS = ([f"node-{i}" for i in range(1, 7)]
                      + [f"{s}-{i}" for s in _MARKET_SERVICES for i in range(3)] + [f"{s}2-0" for s in _MARKET_SERVICES]
                      + _MARKET_SERVICES)
SYSTEMS = {
    "telecom": {
        "desc": "a telecom database system (OpenRCA Telecom)",
        "components": _TELECOM_COMPONENTS,
        "levels": "os_* are nodes, docker_* are containers (pods), db_* are database services.",
        "reasons": ["CPU fault", "network delay", "network loss", "db connection limit", "db close"],
    },
    "bank": {
        "desc": "a banking system (OpenRCA Bank)",
        "components": ["apache01", "apache02", "Tomcat01", "Tomcat02", "Tomcat04", "Tomcat03", "MG01", "MG02",
                       "IG01", "IG02", "Mysql01", "Mysql02", "Redis01", "Redis02"],
        "levels": "",
        "reasons": ["high CPU usage", "high memory usage", "network latency", "network packet loss",
                    "high disk I/O read usage", "high disk space usage", "high JVM CPU load",
                    "JVM Out of Memory (OOM) Heap"],
    },
    "market": {
        "desc": "an online-shop microservice system on Kubernetes (OpenRCA Market)",
        "components": _MARKET_COMPONENTS,
        "levels": ("node-* are nodes; <service>-<n> are pods; a bare service name means every pod of that service "
                   "is faulty. Container metric ids read <node>.<pod>: answer with the pod (e.g. cartservice-1) or the "
                   "node, never the <node>.<pod> id."),
        "reasons": ["container CPU load", "container memory load", "container network packet retransmission",
                    "container network packet corruption", "container network latency", "container packet loss",
                    "container process termination", "container read I/O load", "container write I/O load",
                    "node CPU load", "node CPU spike", "node memory consumption", "node disk read I/O consumption",
                    "node disk write I/O consumption", "node disk space consumption"],
    },
}

# ---------- queries ----------

_MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                       "september", "october", "november", "december"], 1)}
_DATE = re.compile(r"(january|february|march|april|may|june|july|august|september|october|november|december)"
                   r"\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})", re.I)
_HHMM = re.compile(r"\b(\d{1,2}):(\d{2})\b")


def parse_window(instruction: str) -> tuple[datetime, datetime]:
    """The query's time range, as timezone-aware UTC+8 datetimes. A range ending at or before its start crosses
    midnight."""
    d = _DATE.search(instruction)
    if not d:
        raise ValueError(f"no date in query: {instruction[:120]}")
    day = datetime(int(d.group(3)), _MONTHS[d.group(1).lower()], int(d.group(2)), tzinfo=TZ)
    times = _HHMM.findall(instruction[d.end():]) or _HHMM.findall(instruction)
    if len(times) < 2:
        raise ValueError(f"no time range in query: {instruction[:120]}")
    (h0, m0), (h1, m1) = times[:2]
    start = day + timedelta(hours=int(h0), minutes=int(m0))
    end = day + timedelta(hours=int(h1), minutes=int(m1))
    if end <= start:
        end += timedelta(days=1)
    return start, end


_SP = [
    ("component", re.compile(r"The (?:(\d+)-th|only) predicted root cause component is ([^\n]+)")),
    ("reason", re.compile(r"The (?:(\d+)-th|only) predicted root cause reason is ([^\n]+)")),
    ("time", re.compile(r"The (?:(\d+)-th|only) root cause occurrence time is within 1 minutes \(i\.e\., <=1min\) "
                        r"of ([^\n]+)")),
]


def parse_gold(scoring_points: str) -> list[dict]:
    """OpenRCA scoring points -> one dict per failure, in the order the points number them."""
    by_idx: dict[int, dict] = {}
    for field, pat in _SP:
        for idx, value in pat.findall(scoring_points):
            by_idx.setdefault(int(idx) if idx else 1, {})[field] = value.strip()
    return [by_idx[i] for i in sorted(by_idx)]


def item_id(dataset: str, row: int, instruction: str) -> str:
    return "openrca-" + hashlib.sha256(f"{dataset}/{row}/{instruction}".encode()).hexdigest()[:12]


def system_key(name: str) -> str:
    """'Telecom' -> telecom, 'Bank' -> bank, 'Market/cloudbed-1' -> market."""
    return name.split("/")[0].lower()


# ---------- telemetry (one day at a time) ----------


def _seconds(ts: pd.Series) -> pd.Series:
    ts = pd.to_numeric(ts, errors="coerce")
    return np.where(ts > 1e11, ts / 1000.0, ts)


def _read(path: Path, usecols=None) -> pd.DataFrame:
    try:
        return pd.read_csv(path, usecols=usecols, engine="pyarrow")
    except Exception:
        return pd.read_csv(path, usecols=usecols, low_memory=False)


def load_metrics(day_dir: Path) -> pd.DataFrame:
    """Every metric file of a day in long form: ts (s), cmdb_id, kpi, value."""
    frames = []
    for path in sorted((day_dir / "metric").glob("*.csv")):
        head = pd.read_csv(path, nrows=0).columns.tolist()
        if "value" in head:  # long files: Telecom (name, ms) and Bank/Market (kpi_name, s)
            kpi = "name" if "name" in head else "kpi_name"
            d = _read(path, ["timestamp", "cmdb_id", kpi, "value"]).rename(columns={kpi: "kpi"})
        else:  # wide app/service files: one row per service and time
            idc = next(c for c in ("serviceName", "service", "tc") if c in head)
            tsc = "startTime" if "startTime" in head else "timestamp"
            d = _read(path).rename(columns={idc: "cmdb_id", tsc: "timestamp"})
            d = d.melt(id_vars=["cmdb_id", "timestamp"], var_name="kpi", value_name="value")
        d["value"] = pd.to_numeric(d["value"], errors="coerce")
        d["ts"] = _seconds(d["timestamp"])
        d["kpi"] = path.stem.replace("metric_", "") + ":" + d["kpi"].astype(str)
        frames.append(d[["ts", "cmdb_id", "kpi", "value"]].dropna())
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["ts", "cmdb_id", "kpi", "value"])


def load_traces(day_dir: Path) -> pd.DataFrame:
    """ts (s), cmdb_id, duration, error (bool or NaN), target (Telecom dsName, else empty)."""
    frames = []
    for path in sorted((day_dir / "trace").glob("*.csv")):
        head = pd.read_csv(path, nrows=0).columns.tolist()
        tsc = "startTime" if "startTime" in head else "timestamp"
        durc = "elapsedTime" if "elapsedTime" in head else "duration"
        cols = [tsc, durc, "cmdb_id"] + [c for c in ("success", "status_code", "dsName") if c in head]
        d = _read(path, cols)
        out = pd.DataFrame({"ts": _seconds(d[tsc]), "cmdb_id": d["cmdb_id"].astype(str),
                            "duration": pd.to_numeric(d[durc], errors="coerce")})
        if "success" in d:
            out["error"] = ~d["success"].astype(str).str.lower().eq("true")
        elif "status_code" in d:
            code = pd.to_numeric(d["status_code"], errors="coerce")
            out["error"] = code.notna() & (code != 0) & ~code.between(200, 399)
        else:
            out["error"] = np.nan
        out["target"] = d["dsName"].astype("string").fillna("").astype(str) if "dsName" in d else ""
        frames.append(out.dropna(subset=["ts"]))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["ts", "cmdb_id", "duration", "error", "target"])


SKIP_LOGS = ("log_proxy",)  # Market's Istio access log: ~3 GB a day, and the traces carry the same calls


def load_logs(day_dir: Path, spans: list[tuple[float, float]] | None = None) -> pd.DataFrame:
    """ts (s), cmdb_id, tpl (message template). Read in chunks; with `spans`, only rows inside one of them are kept
    (and templated), which keeps multi-GB log files tractable."""
    frames = []
    paths = sorted((day_dir / "log").glob("*.csv")) if (day_dir / "log").exists() else []
    for path in paths:
        if path.stem in SKIP_LOGS:
            continue
        for chunk in pd.read_csv(path, usecols=["timestamp", "cmdb_id", "value"], chunksize=1_000_000):
            ts = pd.Series(_seconds(chunk["timestamp"]), index=chunk.index)
            keep = ts.notna()
            if spans:
                keep &= np.logical_or.reduce([(ts >= a) & (ts < b) for a, b in spans])
            if keep.any():
                c = chunk[keep]
                frames.append(pd.DataFrame({"ts": ts[keep], "cmdb_id": c["cmdb_id"].astype(str),
                                            "tpl": c["value"].astype(str).map(template)}))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["ts", "cmdb_id", "tpl"])


# ---------- window digest ----------


def _hm(ts: float) -> str:
    return datetime.fromtimestamp(ts, TZ).strftime("%H:%M:%S")


def _baseline_mask(ts: pd.Series, w0: float, w1: float) -> pd.Series:
    """The hour before the window, or the hour after it when the day's data starts inside the window."""
    before = (ts >= w0 - BASELINE_S) & (ts < w0)
    if before.sum() >= 10:
        return before
    return (ts >= w1) & (ts < w1 + BASELINE_S)


def metric_section(metrics: pd.DataFrame, w0: float, w1: float) -> list[str]:
    near = metrics[(metrics["ts"] >= w0 - BASELINE_S) & (metrics["ts"] < w1 + BASELINE_S)]
    if near.empty:
        return ["## Metrics", "(no metric data in this window)"]
    day_range = metrics.groupby(["cmdb_id", "kpi"], sort=False)["value"].agg(lambda v: float(v.max() - v.min()))
    rows = []
    for (cmdb, kpi), s in near.groupby(["cmdb_id", "kpi"], sort=False):
        win = s[(s["ts"] >= w0) & (s["ts"] < w1)].sort_values("ts")
        if win.empty:
            continue
        base = s.loc[_baseline_mask(s["ts"], w0, w1), "value"]
        if len(base) < 5:
            continue
        med = float(base.median())
        mad = float((base - med).abs().median()) * 1.4826
        # Floors: series that sit flat (often at 0) would otherwise turn any small step into an extreme z; 1% of
        # the series' range over the whole day keeps a step that is small for that series small.
        rng = float(day_range[(cmdb, kpi)])
        scale = max(mad, 1e-3 * abs(med), float(base.std() or 0) * 0.1, 0.01 * rng, 1e-9)
        z = ((win["value"] - med) / scale).abs().clip(upper=999)
        if len(z) < SUSTAIN:
            continue
        # Sustained shift: the SUSTAIN-th largest z, so a one-sample blip (common on series that sit at 0) does not
        # outrank a fault that holds for minutes.
        peak = float(np.sort(z.to_numpy())[-SUSTAIN])
        if peak < 3:
            continue
        i_peak = z.idxmax()
        onset = win.loc[z[z >= max(3.0, 0.5 * peak)].index[0], "ts"]
        rows.append((peak, str(cmdb), kpi, med, float(win.loc[i_peak, "value"]), float(win.loc[i_peak, "ts"]),
                     float(onset)))
    rows.sort(key=lambda r: (-r[0], r[6]))
    lines = ["## Metrics (series with the largest sustained shift vs the hour before the window: robust z held for 3+ samples, capped at 999)"]
    per, shown = {}, 0
    for peak, cmdb, kpi, med, val, t_peak, onset in rows:
        if per.get(cmdb, 0) >= PER_COMPONENT:
            continue
        per[cmdb] = per.get(cmdb, 0) + 1
        lines.append(f"- {cmdb} {kpi}: baseline {_fmt(med)}, peak {_fmt(val)} at {_hm(t_peak)} (z {peak:.0f}), "
                     f"first moves {_hm(onset)}")
        shown += 1
        if shown >= TOP_METRICS:
            break
    comp: dict[str, tuple[float, float]] = {}
    for peak, cmdb, kpi, med, val, t_peak, onset in rows:  # sorted: the first row per component is its strongest
        comp.setdefault(cmdb, (peak, onset))
    ranked = list(comp.items())[:20]
    if ranked:
        lines.append("Components by largest sustained shift (when their strongest series first moves): " + ", ".join(
            f"{c} {p:.0f} ({_hm(o)})" for c, (p, o) in ranked))
    return lines


def trace_section(traces: pd.DataFrame, w0: float, w1: float) -> list[str]:
    near = traces[(traces["ts"] >= w0 - BASELINE_S) & (traces["ts"] < w1 + BASELINE_S)]
    if near.empty:
        return []
    near = near.assign(minute=(near["ts"] // 60) * 60)
    base_mask = _baseline_mask(near["ts"], w0, w1)
    in_win = (near["ts"] >= w0) & (near["ts"] < w1)
    has_err = near["error"].notna().any()
    keys = [("cmdb_id", "component")]
    if (near["target"] != "").any():
        keys.append(("target", "called target"))
    lines = ["## Traces (per component: p90 duration and error rate, hour before -> window; minute of first rise)"]
    for col, label in keys:
        rows = []
        sub = near[near[col] != ""]
        for name, g in sub.groupby(col):
            b, w = g[base_mask.loc[g.index]], g[in_win.loc[g.index]]
            if len(b) < 20 or len(w) < 5:
                continue
            p90b, p90w = float(b["duration"].quantile(0.9)), float(w["duration"].quantile(0.9))
            eb = float(b["error"].astype(float).mean()) if has_err else 0.0
            ew = float(w["error"].astype(float).mean()) if has_err else 0.0
            lat = np.log2((p90w + 1) / (p90b + 1))
            per_min = w.groupby("minute")["duration"].quantile(0.9)
            rise = per_min[per_min > max(1.5 * p90b, p90b + 1)]
            emin = w[w["error"].astype(bool)].groupby("minute").size() if has_err else pd.Series(dtype=float)
            first = min([t for t in (rise.index.min() if len(rise) else None,
                                     emin.index.min() if len(emin) else None) if t is not None], default=None)
            rows.append((abs(lat) + 10 * abs(ew - eb), name, p90b, p90w, eb, ew, first))
        rows.sort(key=lambda r: -r[0])
        for _, name, p90b, p90w, eb, ew, first in rows[:TOP_TRACE_ROWS]:
            err = f", errors {eb:.1%} -> {ew:.1%}" if has_err else ""
            when = f", first rise {_hm(first)}" if first is not None else ""
            lines.append(f"- {label} {name}: p90 {_fmt(p90b)} -> {_fmt(p90w)}{err}{when}")
    return lines if len(lines) > 1 else []


def log_section(logs: pd.DataFrame, w0: float, w1: float) -> list[str]:
    near = logs[(logs["ts"] >= w0 - BASELINE_S) & (logs["ts"] < w1)]
    if near.empty:
        return []
    near = near.assign(win=near["ts"] >= w0)
    counts = near.groupby(["cmdb_id", "tpl", "win"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=[False, True], fill_value=0)
    rate_b, rate_w = counts[False] / (BASELINE_S / 60), counts[True] / ((w1 - w0) / 60)
    table = pd.DataFrame({"b": rate_b, "w": rate_w, "c": np.log2((rate_w + 0.1) / (rate_b + 0.1))})
    table = table[(counts[False] + counts[True]) >= 3]
    table = table.reindex(table["c"].abs().sort_values(ascending=False).index)
    first = near[near["win"]].groupby(["cmdb_id", "tpl"])["ts"].min()
    lines = ["## Logs (per-minute rate, hour before -> window, message templates)"]
    for (cmdb, tpl), r in table.head(TOP_TEMPLATES).iterrows():
        t = first.get((cmdb, tpl))
        when = f", first in window {_hm(t)}" if t is not None and r.w > 0 else ""
        lines.append(f"- [{cmdb}] \"{tpl[:150]}\": {r.b:.2f}/min -> {r.w:.2f}/min{when}")
    return lines


def instructions(system: str, task: str, n: int) -> str:
    spec = SYSTEMS[system]
    fields = TASK_FIELDS[task]
    block = "\n".join(LINE[f] for f in ("time", "component", "reason") if f in fields)
    many = (f"There are {n} failures: write one block per failure, blocks separated by a blank line."
            if n > 1 else "There is one failure: write one block.")
    parts = ["## Your answer",
             "Reason briefly from the evidence, then end with the answer block, nothing after it.", many,
             "```", block, "```"]
    if "component" in fields:
        parts.append("Candidate components: " + ", ".join(spec["components"]) + "."
                     + (f" {spec['levels']}" if spec["levels"] else ""))
    if "reason" in fields:
        parts.append("Candidate reasons (copy one exactly): " + "; ".join(spec["reasons"]) + ".")
    if "time" in fields:
        parts.append("ROOT_CAUSE_TIME is when the root cause began, in UTC+8 like every time above, written as "
                     "YYYY-MM-DD HH:MM:SS with nothing after it; within 60 s counts. It is usually not the window "
                     "start: look for when the evidence first moves.")
    return "\n".join(parts)


def build_item(dataset: str, row: int, query: dict, day: dict, split: str) -> dict:
    """`dataset` is the query file's directory under the data dir (Telecom, Bank, Market/cloudbed-1); `query` a
    query.csv row (task_index, instruction, scoring_points); `day` the day's loaded metrics/traces/logs."""
    system = system_key(dataset)
    gold = parse_gold(query["scoring_points"])
    task = query["task_index"]
    if not gold or any(set(g) != set(TASK_FIELDS[task]) for g in gold):
        raise ValueError(f"{system} row {row}: scoring points do not match {task}")
    start, end = parse_window(query["instruction"])
    w0, w1 = start.timestamp(), end.timestamp()
    spec = SYSTEMS[system]
    head = [f"You are diagnosing {spec['desc']}.", query["instruction"].strip(),
            f"Window: {start:%Y-%m-%d %H:%M} to {end:%H:%M} (UTC+8). Number of failures: {len(gold)}.", ""]
    body = (metric_section(day["metrics"], w0, w1) + [""] + trace_section(day["traces"], w0, w1) + [""]
            + log_section(day["logs"], w0, w1))
    tail = ["", instructions(system, task, len(gold))]
    budget = MAX_CHARS - len("\n".join(head + tail))
    text = "\n".join(body)
    if len(text) > budget:
        text = text[:budget].rsplit("\n", 1)[0] + "\n(truncated)"
    return {
        "id": item_id(dataset, row, query["instruction"]),
        "benchmark": "openrca",
        "source": f"OpenRCA ({system})",
        "system": system,
        "task": task,
        "split": split,
        "prompt": "\n".join(head) + text + "\n" + "\n".join(tail),
        "candidates": spec["components"],
        "gold": gold,
    }
