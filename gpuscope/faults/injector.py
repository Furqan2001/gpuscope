"""Executes faults at the hook points ``Scope`` exposes.

The injector writes what it did to ``ground_truth.jsonl``, never to the
per-rank telemetry logs, so diagnosis sees only what a real failure would
leave behind.
"""

from __future__ import annotations

import json
import os
import signal
import time
from pathlib import Path

import torch

from .spec import Crash, Fault, Hang, Straggler

GROUND_TRUTH_FILE = "ground_truth.jsonl"


class FaultInjector:
    def __init__(self, faults: list[Fault], rank: int, attempt: int, device: torch.device, log_dir: str | Path):
        self.faults = [f for f in faults if f.rank == rank and f.attempt == attempt]
        self.rank = rank
        self.attempt = attempt
        self.device = device
        self.path = Path(log_dir) / GROUND_TRUTH_FILE
        self._recorded: set[Fault] = set()
        self._last_data_step = -1
        self._burner: _Burner | None = None

    def before_data(self, step: int) -> None:
        """Called when the loop asks for a batch (at most once per step)."""
        if not self.faults or step == self._last_data_step:
            return
        self._last_data_step = step
        for fault in self.faults:
            if isinstance(fault, Crash) and step == fault.step:
                self._record(fault, step)
                if fault.mode == "exception":
                    raise RuntimeError(f"gpuscope: injected crash on rank {self.rank} at step {step}")
                os.kill(os.getpid(), signal.SIGKILL)
            elif isinstance(fault, Hang) and step == fault.step:
                self._record(fault, step)
                while True:
                    time.sleep(3600)
            elif isinstance(fault, Straggler) and fault.where == "data" and _in_window(fault, step):
                self._record(fault, step)
                time.sleep(fault.delay)

    def before_forward(self, step: int) -> None:
        for fault in self.faults:
            if isinstance(fault, Straggler) and fault.where == "compute" and _in_window(fault, step):
                self._record(fault, step)
                if self._burner is None:
                    self._burner = _Burner(self.device)
                self._burner.burn(fault.delay)

    def _record(self, fault: Fault, step: int) -> None:
        """Log a fault's onset once. Fsynced, since the next line may be a SIGKILL."""
        if fault in self._recorded:
            return
        self._recorded.add(fault)
        record = {
            "fault": fault.kind,
            **{k: v for k, v in vars(fault).items()},
            "onset_step": step,
            "attempt": self.attempt,
            "ts": round(time.time(), 6),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a") as f:
            f.write(json.dumps(record) + "\n")
            f.flush()
            os.fsync(f.fileno())


def _in_window(fault: Straggler, step: int) -> bool:
    return fault.step <= step and (fault.until is None or step < fault.until)


class _Burner:
    """Adds roughly ``seconds`` of real work on the device.

    On CUDA the matmuls are only enqueued, so the extra time lands on the GPU
    stream like a genuinely slower GPU, without a host sync. The per-matmul
    cost is measured once on first use.
    """

    def __init__(self, device: torch.device, size: int = 1024):
        self.device = device
        self.a = torch.randn(size, size, device=device)
        self.b = torch.randn(size, size, device=device)
        self.seconds_per_mm = None
        if device.type == "cuda":
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.mm(self.a, self.b)  # warm up
            start.record()
            for _ in range(20):
                torch.mm(self.a, self.b)
            end.record()
            end.synchronize()
            self.seconds_per_mm = start.elapsed_time(end) / 1000 / 20

    def burn(self, seconds: float) -> None:
        if self.seconds_per_mm is not None:
            for _ in range(max(1, round(seconds / self.seconds_per_mm))):
                torch.mm(self.a, self.b)
        else:
            deadline = time.perf_counter() + seconds
            while time.perf_counter() < deadline:
                torch.mm(self.a, self.b)
