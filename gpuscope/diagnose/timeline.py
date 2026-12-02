"""Step records aligned across ranks."""

from __future__ import annotations

from collections import defaultdict
from statistics import median

from ..logs import RankLog


def timing_clock(run: dict[int, RankLog]) -> str:
    """GPU-stream timings when every rank has them, else CPU wall time."""
    has_gpu = all(log.steps and log.steps[-1].get("gpu") is not None for log in run.values())
    return "gpu" if has_gpu else "wall"


def aligned_steps(run: dict[int, RankLog], warmup: int) -> dict[int, list[tuple[int, dict[int, dict]]]]:
    """Per attempt: ``[(step, {rank: record}), ...]`` for steps every rank logged,
    in order, skipping the first ``warmup`` steps of each attempt."""
    by_key: dict[tuple[int, int], dict[int, dict]] = defaultdict(dict)
    for rank, log in run.items():
        for record in log.steps:
            by_key[(record.get("attempt", 0), record["step"])][rank] = record
    ranks = set(run)
    out: dict[int, list] = defaultdict(list)
    for (attempt, step), records in sorted(by_key.items()):
        if set(records) == ranks:
            out[attempt].append((step, records))
    return {a: rows[warmup:] for a, rows in out.items()}


def phase(record: dict, clock: str, name: str) -> float:
    return record[clock].get(name, 0.0)


def rolling_median(values: list[float], window: int) -> list[float]:
    """Centered rolling median, so episode boundaries are not shifted."""
    half = window // 2
    return [median(values[max(0, i - half): i + half + 1]) for i in range(len(values))]
