"""Load the per-rank JSONL logs written by ``gpuscope.attach``."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class RankLog:
    rank: int
    meta: list[dict] = field(default_factory=list)  # one per (re)start
    steps: list[dict] = field(default_factory=list)
    gpu: list[dict] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)
    heartbeats: list[dict] = field(default_factory=list)

    def attempts(self) -> list[int]:
        return [m["restart_count"] for m in self.meta]

    def in_attempt(self, records: list[dict], attempt: int) -> list[dict]:
        return [r for r in records if r.get("attempt") == attempt]


def load_run(log_dir: str | Path) -> dict[int, RankLog]:
    """Parse every ``rank*.jsonl`` under ``log_dir``, keyed by rank.

    A truncated final line (rank killed mid-write) is skipped, not fatal.
    """
    ranks: dict[int, RankLog] = {}
    files = sorted(Path(log_dir).glob("rank*.jsonl"))
    if not files:
        raise FileNotFoundError(f"no rank*.jsonl files in {log_dir}")
    for path in files:
        by_type = defaultdict(list)
        for line in path.read_text().splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            by_type[record.get("type")].append(record)
        rank = int(path.stem.removeprefix("rank"))
        ranks[rank] = RankLog(
            rank, by_type["meta"], by_type["step"], by_type["gpu"], by_type["event"], by_type["hb"]
        )
    return dict(sorted(ranks.items()))


def samples_during(samples: list[dict], steps: list[dict]) -> list[dict]:
    """Samples taken while ``steps`` were running, excluding startup and
    shutdown idle time that would drag averages down."""
    if not steps:
        return []
    start = steps[0]["ts"] - steps[0]["step_time"]
    end = steps[-1]["ts"]
    return [s for s in samples if start <= s["ts"] <= end]
