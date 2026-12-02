"""``gpuscope.attach`` - instrument an existing training loop.

    scope = gpuscope.attach(model, optimizer, log_dir="runs/exp1")
    for batch in scope.track(loader):
        ...  # unchanged training code
    scope.close()

Phase boundaries come from hooks, not from edits to the loop: forward
pre/post hooks on the model and step pre/post hooks on the optimizer. The
only change to user code is wrapping the data iterable with ``track``.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Iterable, Iterator, TypeVar

import torch

from .dist import RankInfo
from .faults import Fault, FaultInjector
from .faults import from_env as faults_from_env
from .telemetry.clock import (
    DATA_READY,
    DATA_REQUEST,
    FWD_END,
    FWD_START,
    OPT_END,
    OPT_START,
    StepClock,
)
from .telemetry.lifecycle import ExitRecorder, Heartbeat
from .telemetry.nvml import GpuSampler, nvml_available
from .telemetry.writer import JsonlWriter

T = TypeVar("T")


class Scope:
    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        log_dir: str | Path,
        gpu_sample_interval: float = 1.0,
        faults: list[Fault] | None = None,
        heartbeat_interval: float = 1.0,
    ):
        self.info = RankInfo.detect()
        self.device = _model_device(model)
        use_cuda = self.device.type == "cuda"

        self._writer = JsonlWriter(Path(log_dir) / f"rank{self.info.rank}.jsonl")
        self._clock = StepClock(use_cuda=use_cuda)
        self._faults = FaultInjector(
            list(faults or []) + faults_from_env(),
            rank=self.info.rank, attempt=self.info.restart_count,
            device=self.device, log_dir=log_dir,
        )
        self._hooks = [
            model.register_forward_pre_hook(lambda *_: self._on_forward_start()),
            model.register_forward_hook(lambda *_: self._clock.mark(FWD_END)),
            optimizer.register_step_pre_hook(lambda *_: self._clock.mark(OPT_START)),
            optimizer.register_step_post_hook(lambda *_: self._on_step_end()),
        ]

        self._sampler = None
        if use_cuda and gpu_sample_interval > 0 and nvml_available():
            self._sampler = GpuSampler(
                self.device.index or 0, gpu_sample_interval, self._writer.write, self.info.rank
            )

        self._writer.write(
            {
                "type": "meta",
                "ts": round(time.time(), 6),
                **self.info.as_dict(),
                "pid": os.getpid(),
                "device": str(self.device),
                "device_name": torch.cuda.get_device_name(self.device) if use_cuda else None,
                "torch": torch.__version__,
                "nvml": self._sampler is not None,
            }
        )
        base = {"rank": self.info.rank, "attempt": self.info.restart_count}
        self._heartbeat = (
            Heartbeat(self._clock.position, self._writer.write, base, heartbeat_interval)
            if heartbeat_interval > 0 else None
        )
        self._exits = ExitRecorder(self._clock.position, self._writer.write, base)
        self._exits.install()
        if self._sampler:
            self._sampler.start()
        if self._heartbeat:
            self._heartbeat.start()
        self._closed = False

    def track(self, iterable: Iterable[T]) -> Iterator[T]:
        """Yield from ``iterable`` while timing how long each batch takes."""
        self._on_data_request()
        iterator = iter(iterable)  # may spawn DataLoader workers: count it as data
        while True:
            try:
                batch = next(iterator)
            except StopIteration:
                return
            self._clock.mark(DATA_READY)
            yield batch
            self._on_data_request()

    def log(self, **metrics: Any) -> None:
        """Attach scalars (e.g. loss) to the current step's record.

        Tensors are stored as-is and only converted when the step is written,
        after its GPU work has finished, so logging never forces a sync.
        """
        self._clock.log(metrics)

    def resume_from(self, step: int) -> None:
        """Number subsequent step records from ``step`` (e.g. after loading a
        checkpoint), so logs from a restarted job line up with the original."""
        self._clock.step = step
        self.event("resume", step=step)

    def event(self, name: str, **fields: Any) -> None:
        """Record a one-off event (checkpoint saved, job resumed, ...)."""
        self._writer.write(
            {
                "type": "event",
                "event": name,
                "rank": self.info.rank,
                "attempt": self.info.restart_count,
                "ts": round(time.time(), 6),
                **fields,
            }
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for hook in self._hooks:
            hook.remove()
        self._write_steps(self._clock.flush())
        if self._heartbeat:
            self._heartbeat.stop()
        if self._sampler:
            self._sampler.stop()
        self._exits.uninstall()
        self.event("close", step=self._clock.step)  # marks a clean shutdown
        self._writer.close()

    def __enter__(self) -> "Scope":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _on_data_request(self) -> None:
        self._clock.mark(DATA_REQUEST)
        self._faults.before_data(self._clock.step)

    def _on_forward_start(self) -> None:
        self._clock.mark(FWD_START)
        self._faults.before_forward(self._clock.step)

    def _on_step_end(self) -> None:
        self._clock.mark(OPT_END)
        self._write_steps(self._clock.end_step())

    def _write_steps(self, records: list[dict[str, Any]]) -> None:
        for record in records:
            self._writer.write(
                {"type": "step", "rank": self.info.rank, "attempt": self.info.restart_count, **record}
            )


def attach(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    log_dir: str | Path = "runs/gpuscope",
    gpu_sample_interval: float = 1.0,
    faults: list[Fault] | None = None,
    heartbeat_interval: float = 1.0,
) -> Scope:
    """Start recording per-step and per-GPU telemetry for this rank.

    ``faults`` (plus any in ``$GPUSCOPE_FAULT``) are injected for testing.
    """
    return Scope(model, optimizer, log_dir, gpu_sample_interval, faults, heartbeat_interval)


def _model_device(model: torch.nn.Module) -> torch.device:
    param = next(model.parameters(), None)
    return param.device if param is not None else torch.device("cpu")
