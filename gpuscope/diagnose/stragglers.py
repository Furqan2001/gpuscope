"""Straggler and input-bound detection from per-step phase timings.

In synchronous data parallelism every rank meets at the gradient all-reduce,
so all ranks show the same step time and a slow rank cannot be spotted from
step time alone. What differs is *where* ranks spend that time: ranks that
arrive early wait inside the all-reduce, which lands in their ``backward``
phase. So for each step

    lateness(r) = max over ranks of backward  -  backward(r)

estimates how much later rank r arrived than the earliest rank. A straggler
has high lateness; its peers have ~0. The extra time then shows up in one of
the straggler's own phases, which names the cause.
"""

from __future__ import annotations

from statistics import median

from ..logs import RankLog
from .findings import Finding, Thresholds
from .timeline import aligned_steps, phase, rolling_median

LOCAL_PHASES = ("data", "prep", "forward", "optimizer", "other")
CAUSE = {  # phase -> (category, description)
    "data": ("data", "data loading"),
    "prep": ("data", "host-to-device copy"),
    "forward": ("compute", "forward compute"),
    "backward": ("compute", "backward compute"),
    "optimizer": ("compute", "optimizer step"),
    "other": ("host", "host code outside the step (logging, syncs)"),
}


def find_stragglers(run: dict[int, RankLog], clock: str, th: Thresholds) -> list[Finding]:
    ranks = sorted(run)
    if len(ranks) < 2:
        return []
    findings = []
    for attempt, rows in aligned_steps(run, th.warmup).items():
        # Checkpoint saves stall the saving rank for a step or two by design; they are
        # logged events, not stragglers, and would otherwise split real episodes.
        saving = {
            e["step"] + d for log in run.values() for e in log.in_attempt(log.events, attempt)
            if e["event"] == "checkpoint_save" for d in (0, 1)
        }
        rows = [row for row in rows if row[0] not in saving]
        if len(rows) < th.min_steps:
            continue
        lateness = []  # per row: {rank: seconds}
        for _, records in rows:
            backward = {r: phase(records[r], clock, "backward") for r in ranks}
            latest = max(backward.values())
            lateness.append({r: latest - backward[r] for r in ranks})
        smoothed = {r: rolling_median([row[r] for row in lateness], th.window) for r in ranks}
        step_time = [median(rec["step_time"] for rec in records.values()) for _, records in rows]

        # Hysteresis: a rank is flagged above min_slowdown and stays flagged until it
        # drops below half of it, so a slowdown hovering at the threshold (e.g. a
        # GPU throttling for the whole run) is one episode, not a string of fragments.
        flagged: list[int | None] = []
        imbalance = []  # per row: estimated slowdown caused by the latest rank
        for i in range(len(rows)):
            top = max(ranks, key=lambda r: smoothed[r][i])
            lag = smoothed[top][i]
            imbalance.append(lag / max(step_time[i] - lag, 1e-9) if lag > th.min_lateness else 0.0)
            limit = th.min_slowdown / 2 if flagged and flagged[-1] == top else th.min_slowdown
            flagged.append(top if imbalance[i] > limit else None)

        episodes = _episodes(flagged, th)
        for rank, start, end in episodes:
            findings.append(_describe(
                rows, lateness, step_time, imbalance, episodes, rank, start, end, attempt, clock, ranks, th,
            ))
    return findings


def _episodes(flagged: list[int | None], th: Thresholds) -> list[tuple[int, int, int]]:
    """Runs of the same flagged rank, bridging gaps of up to ``max_gap`` steps."""
    episodes = []
    i = 0
    while i < len(flagged):
        rank = flagged[i]
        if rank is None:
            i += 1
            continue
        start = end = i
        j = i + 1
        while j < len(flagged) and j - end <= th.max_gap + 1:
            if flagged[j] == rank:
                end = j
            elif flagged[j] is not None:
                break
            j += 1
        if end - start + 1 >= th.min_steps:
            episodes.append((rank, start, end))
        i = end + 1
    return episodes


def _describe(rows, lateness, step_time, imbalance, episodes, rank, start, end, attempt, clock, ranks, th) -> Finding:
    seg = range(start, end + 1)
    peers = [r for r in ranks if r != rank]
    lag = median(lateness[i][rank] for i in seg)
    step = median(step_time[i] for i in seg)
    # Prefer measured balanced steps (away from any episode, ranks arriving together)
    # as the baseline: lateness misses slowdown inside the straggler's own backward
    # compute. Without enough of them (a rank slow all run), estimate from the lag.
    margin = th.window // 2
    busy = {i for _, a, b in episodes for i in range(a - margin, b + margin + 1)}
    balanced = [
        step_time[i] for i in range(len(rows)) if i not in busy and imbalance[i] < th.min_slowdown / 4
    ]
    measured = len(balanced) >= th.min_steps
    healthy = median(balanced) if measured else step - lag
    slowdown = step / max(healthy, 1e-9) - 1

    # Extra time in each of the straggler's own phases, relative to its peers.
    excess = {}
    for p in LOCAL_PHASES:
        excess[p] = median(
            phase(rows[i][1][rank], clock, p) - median(phase(rows[i][1][q], clock, p) for q in peers)
            for i in seg
        )
    # Whatever lateness the local phases do not explain was spent in backward compute.
    excess["backward"] = lag - sum(max(v, 0.0) for v in excess.values())
    culprit = max(excess, key=excess.get)
    category, description = CAUSE[culprit]
    share = max(0.0, min(1.0, excess[culprit] / lag)) if lag > 0 else 0.0

    own = median(phase(rows[i][1][rank], clock, culprit) for i in seg) if culprit != "backward" else None
    peer = (
        median(median(phase(rows[i][1][q], clock, culprit) for q in peers) for i in seg)
        if culprit != "backward" else None
    )
    first_step, last_step = rows[start][0], rows[end][0]
    evidence = [
        f"rank {rank} reaches the gradient all-reduce {lag * 1000:.1f} ms/step after the earliest rank",
        f"peers wait in all-reduce for it, slowing every step by {slowdown:.0%}"
        + (
            f" ({step * 1000:.1f} ms/step vs ~{healthy * 1000:.1f} ms healthy)" if measured
            else f" (estimated from the lag: no balanced steps to compare against)"
        ),
    ]
    if own is not None:
        evidence.append(
            f"its {culprit} phase takes {own * 1000:.1f} ms/step vs {peer * 1000:.1f} ms on peers"
            f" ({share:.0%} of the lag)"
        )
    else:
        evidence.append(f"its own phases explain little of the lag; backward compute is the likely source")
    return Finding(
        kind="straggler",
        severity="warning",
        title=f"rank {rank} is a straggler",
        rank=rank,
        attempt=attempt,
        cause=category,
        steps=(first_step, last_step),
        evidence=evidence,
        metrics={
            "lateness_ms": round(lag * 1000, 3),
            "slowdown": round(slowdown, 4),
            "cause_phase": culprit,
            "cause_detail": description,
            "cause_share": round(share, 3),
        },
    )


def find_input_bound(run: dict[int, RankLog], clock: str, th: Thresholds) -> list[Finding]:
    """Every rank waiting on input: a pipeline problem, not one bad rank."""
    findings = []
    for attempt, rows in aligned_steps(run, th.warmup).items():
        if len(rows) < th.min_steps:
            continue
        fractions = {}
        for r in sorted(run):
            fractions[r] = median(
                (phase(rec[r], clock, "data") + phase(rec[r], clock, "prep")) / max(rec[r]["step_time"], 1e-9)
                for _, rec in rows
            )
        if min(fractions.values()) > th.input_fraction:
            avg = median(fractions.values())
            findings.append(Finding(
                kind="input_bound",
                severity="warning",
                title="training is input-bound",
                attempt=attempt,
                cause="data",
                steps=(rows[0][0], rows[-1][0]),
                evidence=[
                    f"all {len(run)} ranks spend ~{avg:.0%} of each step waiting for input",
                    "more DataLoader workers, pin_memory, or prefetching would help",
                ],
                metrics={"data_fraction": {str(r): round(f, 3) for r, f in fractions.items()}},
            ))
    return findings
