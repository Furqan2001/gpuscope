from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

SEVERITY_ORDER = {"critical": 0, "warning": 1, "info": 2}


@dataclass
class Finding:
    kind: str  # straggler | input_bound | throttling | underutilized | power_capped | crash | hang | failure
    severity: str  # critical | warning | info
    title: str
    rank: int | None = None
    attempt: int = 0
    cause: str | None = None  # short category, e.g. "data", "compute", "killed"
    steps: tuple[int, int] | None = None  # inclusive step range
    evidence: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["steps"] = list(self.steps) if self.steps else None
        return d


@dataclass
class Thresholds:
    warmup: int = 3  # steps skipped at the start of each attempt
    window: int = 5  # rolling-median window (steps) for straggler lateness
    min_steps: int = 5  # shortest straggler episode reported
    max_gap: int = 2  # healthy steps tolerated inside one episode
    min_lateness: float = 0.001  # seconds; below this a lag is noise
    min_slowdown: float = 0.10  # lag as a fraction of healthy step time
    input_fraction: float = 0.20  # data share of step time that counts as input-bound
    min_util: float = 60.0  # mean GPU util % below which a GPU is underutilized
    clock_gap: float = 0.10  # SM clock this far below peers counts as throttled
    throttle_fraction: float = 0.20  # share of samples with a hard throttle reason
