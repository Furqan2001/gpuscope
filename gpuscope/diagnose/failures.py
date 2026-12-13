"""Crash and hang analysis for each launch attempt.

Each rank leaves, per attempt, a ``close`` event (clean shutdown), an
``exit`` event (exception or SIGTERM, with where it was), or nothing (SIGKILL,
OOM kill, segfault, or a NCCL watchdog abort). Heartbeats record where each
rank was until the end. Positions use the GPU's progress when available: on
CUDA the Python loop runs ahead of the device, so the GPU position is where
a rank is really stuck.

When an attempt fails, in order:

  1. a rank that raised a non-communication exception: crash
  2. a rank stuck for a while *outside* the all-reduce while peers sit
     inside it waiting: hang (peers may have died without records, e.g. a
     NCCL timeout abort)
  3. a rank that left no exit record while peers did: crash (killed)
  4. otherwise: failure with no clear culprit
"""

from __future__ import annotations

import re

from ..logs import RankLog
from .findings import Finding

COMMUNICATION_ERROR = re.compile(
    r"timed out|timeout|connection (closed|reset|refused)|broken pipe|nccl|gloo|watchdog"
    r"|ProcessGroup|DistBackendError|DistNetworkError|DistError",
    re.IGNORECASE,
)
WAITING_PHASES = {"backward"}  # where DDP ranks block on the gradient all-reduce
MIN_STALL_S = 2.0  # a hang needs a rank stuck at least this long outside the collective


def find_failures(run: dict[int, RankLog]) -> list[Finding]:
    attempts = sorted({a for log in run.values() for a in log.attempts()})
    findings = []
    for attempt in attempts:
        state = {r: _final_state(log, attempt) for r, log in run.items()}
        state = {r: s for r, s in state.items() if s is not None}
        if not state or all(s["closed"] for s in state.values()):
            continue
        found = _classify(state, attempt)
        next_attempt = attempt + 1 if attempt + 1 in attempts else None
        for f in found:
            _add_recovery(f, run, state, attempt, next_attempt)
        findings += found
    return findings


def position(record: dict | None) -> tuple[int | None, str | None]:
    """(step, phase) a record says the rank was in, preferring the GPU's view."""
    if not record:
        return None, None
    if record.get("gpu_phase") is not None:
        return record["gpu_step"], record["gpu_phase"]
    return record.get("step"), record.get("phase")


def _final_state(log: RankLog, attempt: int) -> dict | None:
    if attempt not in log.attempts():
        return None
    events = log.in_attempt(log.events, attempt)
    exit_ = next((e for e in events if e["event"] == "exit"), None)
    beats = log.in_attempt(log.heartbeats, attempt)
    steps = log.in_attempt(log.steps, attempt)
    trail = beats + ([exit_] if exit_ else [])
    times = [x["ts"] for x in (trail[-1] if trail else None, steps[-1] if steps else None) if x]
    trail = _drop_teardown(trail)
    last = trail[-1] if trail else None
    step, phase = position(last)
    return {
        "closed": any(e["event"] == "close" for e in events),
        "exit": exit_,
        "last_seen": last,
        "step": step,
        "phase": phase,
        "stuck": _stuck_for(trail),
        "last_ts": max(times or [m["ts"] for m in log.meta if m["restart_count"] == attempt]),
        "progress": step if step is not None else (steps[-1]["step"] + 1 if steps else 0),
        "last_logged_step": steps[-1]["step"] if steps else None,
    }


def _drop_teardown(trail: list[dict]) -> list[dict]:
    """Ignore a final record that moved off a long-held position.

    When NCCL aborts a stuck collective, the kernel returns and the stream
    runs on for a moment before the process dies; a heartbeat in that window
    shows the teardown (e.g. "optimizer"), not where the rank was stuck.
    """
    if len(trail) >= 2 and position(trail[-1]) != position(trail[-2]) and _stuck_for(trail[:-1]) >= MIN_STALL_S:
        return trail[:-1]
    return trail


def _stuck_for(trail: list[dict]) -> float:
    """How long the rank sat at its final position: the CPU's own count, or
    the span of trailing heartbeats reporting the same GPU position."""
    if not trail:
        return 0.0
    last = trail[-1]
    stuck = last.get("since") or 0.0
    if last.get("gpu_phase") is not None:
        first = last
        for record in reversed(trail):
            if position(record) != position(last):
                break
            first = record
        stuck = max(stuck, last["ts"] - first["ts"])
    return stuck


def _where(s: dict) -> str:
    if s["phase"] is not None:
        on_gpu = " (GPU)" if s["last_seen"] and s["last_seen"].get("gpu_phase") else ""
        return f"in {s['phase']} at step {s['step']}{on_gpu}"
    if s["last_logged_step"] is not None:
        return f"after logging step {s['last_logged_step']}"
    return "before the first step"


def _classify(state: dict[int, dict], attempt: int) -> list[Finding]:
    ranks = sorted(state)
    exits = {r: s["exit"] for r, s in state.items() if s["exit"]}

    def others(culprits):
        return [f"rank {r}: " + _describe(state[r]) for r in ranks if r not in culprits]

    raised = [
        r for r, e in exits.items()
        if e["reason"] == "exception" and not COMMUNICATION_ERROR.search(e.get("error", ""))
    ]
    if raised:
        r = min(raised, key=lambda q: exits[q]["ts"])
        return [Finding(
            kind="crash", severity="critical", title=f"rank {r} crashed with an exception",
            rank=r, attempt=attempt, cause="exception", steps=(state[r]["step"],) * 2,
            evidence=[f"rank {r} raised {exits[r]['error']} {_where(state[r])}", *others({r})],
        )]

    pending = [r for r in ranks if not state[r]["closed"]]
    outside = [r for r in pending if state[r]["phase"] not in WAITING_PHASES and state[r]["stuck"] >= MIN_STALL_S]
    waiting = [r for r in pending if state[r]["phase"] in WAITING_PHASES]
    if outside and waiting:
        r = max(outside, key=lambda q: state[q]["stuck"])
        s = state[r]
        evidence = [
            f"rank {r} made no progress for {s['stuck']:.1f} s in {s['phase']} at step {s['step']}",
            f"rank(s) {', '.join(map(str, waiting))} were blocked in the all-reduce waiting for it",
        ]
        stalled_at = s["last_ts"] - s["stuck"]
        gave_up = [state[q]["last_ts"] for q in waiting]
        metrics = {"detection_s": round(min(gave_up) - stalled_at, 3)}
        evidence.append(f"peers gave up {metrics['detection_s']:.1f} s after the stall")
        return [Finding(
            kind="hang", severity="critical", title=f"rank {r} hung",
            rank=r, attempt=attempt, cause=f"stuck in {s['phase']}", steps=(s["step"],) * 2,
            evidence=evidence + others({r} | set(waiting)), metrics=metrics,
        )]

    silent = [r for r in pending if not state[r]["exit"]]
    if silent and len(silent) < len(ranks):
        # Prefer silent ranks that were not themselves waiting in the collective.
        culprits = [r for r in silent if state[r]["phase"] not in WAITING_PHASES] or silent
        waited_at = [state[q]["step"] for q in ranks if q not in culprits and state[q]["phase"] in WAITING_PHASES]
        findings = []
        for r in culprits:
            step = max(waited_at) if waited_at else state[r]["progress"]
            evidence = [
                f"rank {r} left no exit record (SIGKILL, OOM kill, or segfault); last seen {_where(state[r])}",
            ]
            if waited_at:
                evidence.append(f"peers were waiting for it in the all-reduce of step {step}")
            findings.append(Finding(
                kind="crash", severity="critical", title=f"rank {r} died abruptly",
                rank=r, attempt=attempt, cause="killed", steps=(step, step),
                evidence=evidence + others(set(culprits)),
            ))
        return findings

    return [Finding(
        kind="failure", severity="critical", title=f"attempt {attempt} failed; culprit unclear",
        attempt=attempt, evidence=[f"rank {r}: " + _describe(state[r]) for r in ranks],
    )]


def _describe(s: dict) -> str:
    e = s["exit"]
    if s["closed"]:
        return "shut down cleanly"
    if e is None:
        return f"no exit record; last seen {_where(s)}"
    reason = "stopped by SIGTERM" if e["reason"] == "SIGTERM" else f"raised {e.get('error', '')[:90]}"
    return f"{reason} {_where(s)}"


def _add_recovery(f: Finding, run, state, attempt: int, next_attempt: int | None) -> None:
    if next_attempt is None:
        f.evidence.append("job did not restart after this failure")
        return
    failed_at = min(s["last_ts"] for s in state.values())
    starts = [m["ts"] for log in run.values() for m in log.meta if m["restart_count"] == next_attempt]
    resume = next(
        (e for log in run.values() for e in log.events
         if e["event"] == "resume" and e.get("attempt") == next_attempt), None,
    )
    first_steps = [s["ts"] for log in run.values() for s in log.in_attempt(log.steps, next_attempt)]
    progress = max(s["progress"] for s in state.values())
    resumed_from = resume["step"] if resume else 0
    f.metrics.update({
        "restart_s": round(min(starts) - failed_at, 3) if starts else None,
        "back_to_training_s": round(min(first_steps) - failed_at, 3) if first_steps else None,
        "resumed_from_step": resumed_from,
        "steps_redone": max(0, progress - resumed_from),
    })
    line = f"recovered: restarted after {f.metrics['restart_s']:.1f} s"
    if f.metrics["back_to_training_s"] is not None:
        line += f", training again after {f.metrics['back_to_training_s']:.1f} s"
    line += f", resumed from step {resumed_from} ({f.metrics['steps_redone']} steps redone)"
    f.evidence.append(line)
