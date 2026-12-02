"""``gpuscope diagnose``: turn telemetry logs into findings.

Reads only the per-rank telemetry (never ``ground_truth.jsonl``), so it
works the same on real failures as on injected ones.
"""

from __future__ import annotations

from pathlib import Path
from statistics import median

from ..logs import load_run
from .failures import find_failures
from .findings import SEVERITY_ORDER, Finding, Thresholds
from .gpu_health import find_gpu_issues
from .stragglers import find_input_bound, find_stragglers
from .timeline import aligned_steps, phase, timing_clock

__all__ = ["Finding", "Thresholds", "diagnose", "render"]


def diagnose(log_dir: str | Path, thresholds: Thresholds | None = None) -> list[Finding]:
    th = thresholds or Thresholds()
    run = load_run(log_dir)
    clock = timing_clock(run)
    findings = [
        *find_failures(run),
        *find_stragglers(run, clock, th),
        *find_input_bound(run, clock, th),
        *find_gpu_issues(run, th),
    ]
    _link(findings, run, clock, th)
    return sorted(findings, key=lambda f: (SEVERITY_ORDER[f.severity], f.attempt, f.rank if f.rank is not None else -1))


def _link(findings: list[Finding], run, clock: str, th: Thresholds) -> None:
    """Connect symptoms to causes across detectors."""
    stragglers = [f for f in findings if f.kind == "straggler"]
    for t in (f for f in findings if f.kind == "throttling"):
        for s in stragglers:
            if s.rank == t.rank and s.cause == "compute":
                s.evidence.append(f"its GPU is throttled: {t.evidence[0]}")
                s.metrics["throttled"] = True
    for u in (f for f in findings if f.kind == "underutilized"):
        others = [s for s in stragglers if s.rank != u.rank]
        if others:
            u.cause = "waiting"
            u.evidence.append(f"it spends much of each step waiting at the all-reduce for straggler rank {others[0].rank}")
        elif _data_fraction(run, u.rank, clock, th) > th.input_fraction:
            u.cause = "data"
            u.evidence.append("it is starved of input: data loading takes a large share of each step")
        else:
            u.cause = "low_work"
            u.evidence.append("little GPU work per step: a larger batch or model would use it better")


def _data_fraction(run, rank: int, clock: str, th: Thresholds) -> float:
    values = [
        (phase(rec[rank], clock, "data") + phase(rec[rank], clock, "prep")) / max(rec[rank]["step_time"], 1e-9)
        for rows in aligned_steps(run, th.warmup).values() for _, rec in rows
    ]
    return median(values) if values else 0.0


LABEL = {"critical": "CRITICAL", "warning": "WARNING ", "info": "INFO    "}


def render(findings: list[Finding], log_dir: str | Path) -> str:
    run = load_run(log_dir)
    attempts = len({a for log in run.values() for a in log.attempts()})
    lines = [
        f"gpuscope diagnose: {log_dir}",
        f"{len(run)} ranks, {attempts} attempt(s), timing: {timing_clock(run)}",
        "",
    ]
    if not any(f.severity != "info" for f in findings):
        lines.append("No problems found.")
        lines.append("")
    for f in findings:
        where = []
        if f.steps:
            a, b = f.steps
            where.append(f"step {a}" if a == b else f"steps {a}-{b}")
        if attempts > 1:
            where.append(f"attempt {f.attempt}")
        suffix = f"  ({', '.join(where)})" if where else ""
        lines.append(f"[{LABEL[f.severity]}] {f.title}{suffix}")
        if f.cause:
            detail = f.metrics.get("cause_detail")
            lines.append(f"    cause: {f.cause}" + (f" ({detail})" if detail else ""))
        for e in f.evidence:
            lines.append(f"    - {e}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
