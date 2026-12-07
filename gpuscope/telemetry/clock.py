"""Per-step phase timing.

A training step is split into phases by *markers* recorded at known points in
the loop: loader request/ready, forward start/end, optimizer start/end. Each
segment between two consecutive markers is attributed to the phase named by the
marker that opens it:

    DATA_REQUEST ─ data ─▶ DATA_READY ─ prep ─▶ FWD_START ─ forward ─▶ FWD_END
    ─ backward ─▶ OPT_START ─ optimizer ─▶ OPT_END ─ other ─▶ (next step)

"backward" therefore covers loss bookkeeping, the backward pass, and any
gradient all-reduce time DDP could not hide behind compute. With gradient
accumulation the pattern repeats inside one step and segments are summed.

On CUDA every marker also records an event on the current stream, giving two
views of each phase:

    wall - CPU time between markers (what the Python loop experienced)
    gpu  - stream time between markers (what the device experienced; a gap
           during "data" means the GPU sat idle waiting for input)

GPU timings are resolved lazily once their events complete, so timing never
forces a device synchronize in the hot loop.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Callable

import torch

DATA_REQUEST = "data_request"
DATA_READY = "data_ready"
FWD_START = "fwd_start"
FWD_END = "fwd_end"
OPT_START = "opt_start"
OPT_END = "opt_end"

PHASE_OPENED_BY = {
    DATA_REQUEST: "data",
    DATA_READY: "prep",
    FWD_START: "forward",
    FWD_END: "backward",
    OPT_START: "optimizer",
    OPT_END: "other",
}
PHASES = ("data", "prep", "forward", "backward", "optimizer", "other")


@dataclass
class _Marker:
    name: str
    wall: float
    event: torch.cuda.Event | None


@dataclass
class _Step:
    index: int
    markers: list[_Marker]
    extra: dict[str, Any] = field(default_factory=dict)


class StepClock:
    """Collects markers and turns completed steps into timing records.

    Records are emitted one step late: the most recent step stays pending so
    that metrics logged right after ``optimizer.step()`` still attach to it.
    """

    def __init__(
        self,
        use_cuda: bool,
        max_pending: int = 64,
        timer: Callable[[], float] = time.perf_counter,
    ):
        self.use_cuda = use_cuda
        self.max_pending = max_pending
        self._timer = timer
        self._unix_offset = time.time() - timer()
        self._markers: list[_Marker] = []
        self._extra: dict[str, Any] = {}
        self._pending: deque[_Step] = deque()
        self._step_just_ended = False
        self.step = 0
        # Read from other threads (heartbeat, exit recorder); a tuple assignment is atomic.
        self.last_mark: tuple[str, float] | None = None

    def mark(self, name: str) -> None:
        event = None
        if self.use_cuda:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
        now = self._timer()
        self._markers.append(_Marker(name, now, event))
        self.last_mark = (name, now)
        if name != OPT_END:
            self._step_just_ended = False

    def position(self) -> dict[str, Any]:
        """Where the loop is right now: step in progress, phase, and seconds
        since the last marker (how long it has been stuck there).

        On CUDA the Python loop can run steps ahead of the device, so this also
        reports ``gpu_step``/``gpu_phase``: the newest marker the GPU stream has
        actually reached. A rank whose GPU is blocked in an all-reduce shows
        ``gpu_phase="backward"`` even while Python is queuing later steps.
        Safe to call from other threads.
        """
        mark = self.last_mark
        if mark is None:
            pos = {"step": self.step, "phase": None, "since": None}
        else:
            name, wall = mark
            pos = {
                "step": self.step,
                "phase": PHASE_OPENED_BY.get(name, "other"),
                "since": round(self._timer() - wall, 3),
            }
        if self.use_cuda:
            pos.update(self._gpu_position())
        return pos

    def _gpu_position(self) -> dict[str, Any]:
        # list() copies under the GIL, so concurrent appends cannot break iteration.
        candidates = [(s.index, m) for s in list(self._pending) for m in s.markers]
        candidates += [(self.step, m) for m in list(self._markers)]
        for index, marker in reversed(candidates):
            if marker.event is not None and marker.event.query():
                return {"gpu_step": index, "gpu_phase": PHASE_OPENED_BY.get(marker.name, "other")}
        return {"gpu_step": None, "gpu_phase": None}

    def log(self, metrics: dict[str, Any]) -> None:
        """Attach metrics to the step in progress, or to the step that just
        ended if no marker has been recorded since its optimizer step."""
        if self._step_just_ended and self._pending:
            self._pending[-1].extra.update(metrics)
        else:
            self._extra.update(metrics)

    def end_step(self) -> list[dict[str, Any]]:
        """Close the current step (call right after the OPT_END marker)."""
        markers = self._markers
        # The closing marker also opens the next step's leading segment.
        self._markers = [markers[-1]]
        self._pending.append(_Step(self.step, markers, self._extra))
        self._extra = {}
        self._step_just_ended = True
        self.step += 1
        return self._drain(keep_last=True)

    def flush(self) -> list[dict[str, Any]]:
        """Resolve every pending step, blocking on the device if needed."""
        return self._drain(keep_last=False, block=True)

    def _drain(self, keep_last: bool, block: bool = False) -> list[dict[str, Any]]:
        records = []
        while len(self._pending) > (1 if keep_last else 0):
            step = self._pending[0]
            last_event = step.markers[-1].event
            if last_event is not None and not last_event.query():
                if not block and len(self._pending) <= self.max_pending:
                    break
                last_event.synchronize()
            self._pending.popleft()
            records.append(self._resolve(step))
        return records

    def _resolve(self, step: _Step) -> dict[str, Any]:
        markers = step.markers
        wall: dict[str, float] = defaultdict(float)
        gpu: dict[str, float] | None = defaultdict(float) if markers[0].event else None
        for a, b in zip(markers, markers[1:]):
            phase = PHASE_OPENED_BY.get(a.name, "other")
            wall[phase] += b.wall - a.wall
            if gpu is not None:
                gpu[phase] += a.event.elapsed_time(b.event) / 1000.0
        record: dict[str, Any] = {
            "step": step.index,
            "ts": round(markers[-1].wall + self._unix_offset, 6),
            "step_time": round(markers[-1].wall - markers[0].wall, 6),
            "wall": _rounded(wall),
            "gpu": _rounded(gpu) if gpu is not None else None,
        }
        if step.extra:
            record["extra"] = step.extra
        return record


def _rounded(phases: dict[str, float]) -> dict[str, float]:
    return {p: round(phases[p], 6) for p in PHASES if p in phases}
