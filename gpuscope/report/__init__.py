"""``gpuscope report``: one self-contained HTML file per run.

The page shows the diagnosis findings, then everything on one shared time
axis: when each rank arrived at the gradient all-reduce, step time, each
attempt's lifetime (crashes, restarts, checkpoints), and GPU counters. The
data is embedded as JSON and drawn by inline JavaScript, so the file needs
no network and no dependencies to open.
"""

from __future__ import annotations

import json
from datetime import datetime
from importlib import resources
from pathlib import Path
from statistics import median

from ..diagnose import Finding, Thresholds, diagnose
from ..diagnose.timeline import aligned_steps, phase, timing_clock
from ..logs import RankLog, load_run
from ..telemetry.clock import PHASES

MAX_POINTS = 1500  # per series; longer runs are bucketed (max for lag, median otherwise)
GPU_METRICS = ("sm_clock_mhz", "temp_c", "util", "power_w")
SUMMARY_WARMUP = 5  # matches ``gpuscope summarize``
WARMUP = Thresholds().warmup  # first steps of each attempt (CUDA init, allocator growth) skew the scales


def build(log_dir: str | Path, findings: list[Finding] | None = None) -> dict:
    """Everything the page draws, with times in seconds since the run started."""
    run = load_run(log_dir)
    findings = diagnose(log_dir) if findings is None else findings
    clock = timing_clock(run)
    t0 = min(m["ts"] for log in run.values() for m in log.meta)
    rel = lambda ts: round(ts - t0, 3)  # noqa: E731

    rows = [(attempt, step, recs) for attempt, steps in aligned_steps(run, WARMUP).items() for step, recs in steps]
    rows.sort(key=lambda r: max(rec["ts"] for rec in r[2].values()))
    # Saving a checkpoint stalls the saving rank for a step or two; the straggler
    # detector skips those steps and so does the lag chart (ticks mark them instead).
    saving = {
        (e["attempt"], e["step"] + d) for log in run.values() for e in log.events
        if e["event"] == "checkpoint_save" for d in (0, 1)
    }
    lateness = {r: [] for r in run}
    step_time = []
    for attempt, step, recs in rows:
        t = rel(max(rec["ts"] for rec in recs.values()))
        backward = {r: phase(rec, clock, "backward") for r, rec in recs.items()}
        latest = max(backward.values())
        if (attempt, step) not in saving:
            for r in recs:
                lateness[r].append([t, round((latest - backward[r]) * 1000, 3), step, attempt])
        step_time.append([t, round(median(rec["step_time"] for rec in recs.values()) * 1000, 3), step, attempt])

    gpu = {}
    for metric in GPU_METRICS:
        series = {
            r: [[rel(s["ts"]), s[metric]] for s in log.gpu if s.get(metric) is not None]
            for r, log in run.items()
        }
        if any(series.values()):
            gpu[metric] = {r: _thin(points, median) for r, points in series.items()}

    attempts = sorted({a for log in run.values() for a in log.attempts()})
    restarts = [
        {"attempt": a, "t": rel(min(m["ts"] for log in run.values() for m in log.meta if m["restart_count"] == a))}
        for a in attempts[1:]
    ]
    checkpoints = sorted(
        rel(e["ts"]) for log in run.values() for e in log.events if e["event"] == "checkpoint_save"
    )

    return {
        "log_dir": str(log_dir),
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "clock": clock,
        "ranks": sorted(run),
        "summary": _summary(run, findings, step_time),
        "findings": [_finding(f, run, rel) for f in findings],
        "lateness": {r: _thin(points, max) for r, points in lateness.items()} if len(run) > 1 else {},
        "step_time": _thin(step_time, median),
        "phases": _phases(run, clock),
        "gpu": gpu,
        "lifecycle": {r: _lifecycle(log, rel) for r, log in run.items()},
        "restarts": restarts,
        "checkpoints": checkpoints,
        "end": max(rel(x["ts"]) for log in run.values() for x in (*log.steps, *log.events, *log.heartbeats, *log.gpu)),
    }


def render_html(data: dict) -> str:
    template = resources.files(__package__).joinpath("template.html").read_text()
    # Log text (exception messages) lands inside a <script> element. Escaping every
    # "<" keeps "</script>" or "<!--" from changing how the page parses; JSON.parse
    # turns \u003c back into "<".
    payload = json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
    return template.replace("__GPUSCOPE_DATA__", payload)


def write_report(log_dir: str | Path, out: str | Path | None = None) -> Path:
    path = Path(out) if out else Path(log_dir) / "report.html"
    path.write_text(render_html(build(log_dir)))
    return path


def _summary(run: dict[int, RankLog], findings: list[Finding], step_time: list) -> dict:
    attempts = {a for log in run.values() for a in log.attempts()}
    counts = {s: sum(f.severity == s for f in findings) for s in ("critical", "warning", "info")}
    return {
        "ranks": len(run),
        "attempts": len(attempts),
        "steps": max((s["step"] + 1 for log in run.values() for s in log.steps), default=0),
        "median_step_ms": round(median(p[1] for p in step_time), 1) if step_time else None,
        "findings": counts,
        "hostnames": sorted({m.get("hostname") for log in run.values() for m in log.meta if m.get("hostname")}),
    }


def _finding(f: Finding, run: dict[int, RankLog], rel) -> dict:
    """The finding plus the time span it covers, for shading the timeline."""
    out = f.to_dict()
    span = None
    if f.steps is not None and f.attempt is not None:
        first, last = f.steps
        records = [
            s for log in run.values() for s in log.in_attempt(log.steps, f.attempt) if first <= s["step"] <= last
        ]
        if records:
            span = [rel(min(s["ts"] - s["step_time"] for s in records)), rel(max(s["ts"] for s in records))]
        if f.kind in ("crash", "hang", "failure"):
            # From the step it failed at until the attempt's last sign of life.
            tail = [
                x["ts"] for log in run.values()
                for x in (*log.in_attempt(log.steps, f.attempt), *log.in_attempt(log.heartbeats, f.attempt),
                          *log.in_attempt(log.events, f.attempt))
            ]
            start = span[0] if span else None
            before = [s["ts"] for log in run.values() for s in log.in_attempt(log.steps, f.attempt) if s["step"] < first]
            start = rel(max(before)) if before else start
            span = [start, rel(max(tail))] if tail and start is not None else span
    out["span"] = span
    return out


def _phases(run: dict[int, RankLog], clock: str) -> dict:
    out = {}
    for r, log in run.items():
        steps = log.steps[SUMMARY_WARMUP:] or log.steps
        if steps:
            out[r] = {p: round(median(s[clock].get(p, 0.0) for s in steps) * 1000, 3) for p in PHASES}
    return out


def _lifecycle(log: RankLog, rel) -> list[dict]:
    lanes = []
    for meta in log.meta:
        a = meta["restart_count"]
        records = [*log.in_attempt(log.steps, a), *log.in_attempt(log.events, a), *log.in_attempt(log.heartbeats, a)]
        events = log.in_attempt(log.events, a)
        steps = log.in_attempt(log.steps, a)
        exit_ = next((e for e in events if e["event"] == "exit"), None)
        if any(e["event"] == "close" for e in events):
            outcome = "finished"
        elif exit_ is not None:
            outcome = "SIGTERM" if exit_["reason"] == "SIGTERM" else "exception"
        else:
            outcome = "no exit record"
        lanes.append({
            "attempt": a,
            "start": rel(meta["ts"]),
            "end": rel(max([meta["ts"], *(x["ts"] for x in records)])),
            "outcome": outcome,
            "steps": [steps[0]["step"], steps[-1]["step"]] if steps else None,
            "error": exit_.get("error") if exit_ else None,
        })
    return lanes


def _thin(points: list[list], agg) -> list[list]:
    """At most MAX_POINTS points, bucketing consecutive points (keeps spikes with max)."""
    if len(points) <= MAX_POINTS:
        return points
    size = -(-len(points) // MAX_POINTS)
    out = []
    for i in range(0, len(points), size):
        bucket = points[i:i + size]
        value = agg(p[1] for p in bucket)
        out.append([bucket[-1][0], value, *bucket[-1][2:]])
    return out
