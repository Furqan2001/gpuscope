"""Crash and hang analysis for each launch attempt.

Each rank leaves, per attempt, either a ``close`` event (clean shutdown), an
``exit`` event (exception or SIGTERM, with the step and phase it was in), or
nothing (SIGKILL, OOM kill, segfault). When an attempt fails:

  1. a rank whose exit is a non-communication exception raised it first: crash
  2. a rank that left no exit record while peers did died abruptly: crash
  3. otherwise everyone was stopped; the rank that was stuck *outside* the
     collective (peers wait inside it, in "backward") is the hung one: hang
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


def _final_state(log: RankLog, attempt: int) -> dict | None:
    if attempt not in log.attempts():
        return None
    events = log.in_attempt(log.events, attempt)
    exit_ = next((e for e in events if e["event"] == "exit"), None)
    beats = log.in_attempt(log.heartbeats, attempt)
    steps = log.in_attempt(log.steps, attempt)
    last = exit_ or (beats[-1] if beats else None)
    return {
        "closed": any(e["event"] == "close" for e in events),
        "exit": exit_,
        "last_seen": last,
        "last_ts": max([x["ts"] for x in [exit_, beats[-1] if beats else None, steps[-1] if steps else None] if x]
                       or [log.in_attempt(log.meta, attempt)[0]["ts"]]),
        "progress": last["step"] if last else (steps[-1]["step"] + 1 if steps else 0),
        "last_logged_step": steps[-1]["step"] if steps else None,
    }


def _where(s: dict) -> str:
    seen = s["last_seen"]
    if seen and seen.get("phase") is not None:
        return f"in {seen['phase']} at step {seen['step']}"
    if s["last_logged_step"] is not None:
        return f"after logging step {s['last_logged_step']}"
    return "before the first step"


def _classify(state: dict[int, dict], attempt: int) -> list[Finding]:
    ranks = sorted(state)
    exits = {r: s["exit"] for r, s in state.items() if s["exit"]}
    peers_line = lambda culprits: [  # noqa: E731
        f"rank {r}: " + _describe_exit(state[r]) for r in ranks if r not in culprits
    ]

    raised = [
        r for r, e in exits.items()
        if e["reason"] == "exception" and not COMMUNICATION_ERROR.search(e.get("error", ""))
    ]
    if raised:
        r = min(raised, key=lambda q: exits[q]["ts"])
        return [Finding(
            kind="crash", severity="critical", title=f"rank {r} crashed with an exception",
            rank=r, attempt=attempt, cause="exception", steps=(exits[r]["step"], exits[r]["step"]),
            evidence=[f"rank {r} raised {exits[r]['error']} {_where(state[r])}", *peers_line({r})],
        )]

    silent = [r for r in ranks if not state[r]["closed"] and not state[r]["exit"]]
    if silent and len(silent) < len(ranks):
        # Peers blocked in the all-reduce were waiting for the dead rank at that step.
        waited_at = [e["step"] for e in exits.values() if e.get("phase") in WAITING_PHASES]
        findings = []
        for r in silent:
            step = max(waited_at) if waited_at else state[r]["progress"]
            evidence = [
                f"rank {r} left no exit record (SIGKILL, OOM kill, or segfault);"
                f" last seen {_where(state[r])}",
            ]
            if waited_at:
                evidence.append(f"peers were waiting for it in the all-reduce of step {step}")
            findings.append(Finding(
                kind="crash", severity="critical", title=f"rank {r} died abruptly",
                rank=r, attempt=attempt, cause="killed", steps=(step, step),
                evidence=evidence + peers_line(set(silent)),
            ))
        return findings

    stopped = [r for r in ranks if state[r]["exit"]]
    outside = [r for r in stopped if state[r]["exit"].get("phase") not in WAITING_PHASES]
    if outside and len(outside) < len(stopped):
        r = max(outside, key=lambda q: state[q]["exit"].get("since") or 0)
        e = state[r]["exit"]
        waiting = [q for q in stopped if q not in outside]
        timeouts = [state[q]["exit"] for q in waiting if state[q]["exit"]["reason"] == "exception"]
        evidence = [
            f"rank {r} made no progress for {e.get('since', 0):.1f} s in {e['phase']} at step {e['step']}",
            f"rank(s) {', '.join(map(str, waiting))} were blocked in the all-reduce waiting for it",
        ]
        metrics = {}
        if timeouts:
            stalled_at = e["ts"] - (e.get("since") or 0)
            metrics["detection_s"] = round(min(t["ts"] for t in timeouts) - stalled_at, 3)
            evidence.append(f"peers' collective timeout fired {metrics['detection_s']:.1f} s after the stall")
        return [Finding(
            kind="hang", severity="critical", title=f"rank {r} hung",
            rank=r, attempt=attempt, cause=f"stuck in {e['phase']}", steps=(e["step"], e["step"]),
            evidence=evidence, metrics=metrics,
        )]

    return [Finding(
        kind="failure", severity="critical", title=f"attempt {attempt} failed; culprit unclear",
        attempt=attempt, evidence=[f"rank {r}: " + _describe_exit(state[r]) for r in ranks],
    )]


def _describe_exit(s: dict) -> str:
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
