"""Periodic checkpoints for resuming after a crash.

    ckpt = gpuscope.Checkpointer("runs/exp1/ckpt", every=50, scope=scope,
                                 model=model, optimizer=optimizer)
    start = ckpt.load()          # completed steps in the latest checkpoint, or 0
    scope.resume_from(start)
    for step in range(start, total):
        ...
        ckpt.maybe_save(step + 1)

Under DDP every rank holds identical weights, so only rank 0 writes. Saves
go to a temporary file that is renamed into place, so a rank killed
mid-save leaves the previous checkpoint intact. Every rank loads from the
same directory, which must be shared storage on multi-node jobs.
"""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch.nn.parallel import DistributedDataParallel

from ..dist import RankInfo

if TYPE_CHECKING:
    from ..scope import Scope

_NAME = re.compile(r"step_(\d+)\.pt$")


class Checkpointer:
    def __init__(
        self,
        directory: str | Path,
        every: int,
        *,
        scope: "Scope | None" = None,
        keep: int = 2,
        **objects: Any,
    ):
        """``objects`` are anything with ``state_dict``/``load_state_dict``
        (model, optimizer, LR scheduler, grad scaler, ...)."""
        if not objects:
            raise ValueError("pass at least one object to checkpoint, e.g. model=model")
        self.directory = Path(directory)
        self.every = every
        self.keep = keep
        self.scope = scope
        self.objects = {name: _unwrap(obj) for name, obj in objects.items()}
        self.is_writer = RankInfo.detect().rank == 0

    def latest(self) -> tuple[int, Path] | None:
        found = [
            (int(m.group(1)), p)
            for p in self.directory.glob("step_*.pt")
            if (m := _NAME.search(p.name))
        ]
        return max(found) if found else None

    def load(self) -> int:
        """Restore the newest checkpoint; return how many steps it had completed."""
        latest = self.latest()
        if latest is None:
            return 0
        step, path = latest
        start = time.perf_counter()
        state = torch.load(path, map_location="cpu", weights_only=True)
        for name, obj in self.objects.items():
            obj.load_state_dict(state["objects"][name])
        self._event("checkpoint_load", step=step, duration=time.perf_counter() - start)
        return step

    def maybe_save(self, step: int) -> bool:
        """Save if ``step`` (completed steps) is a multiple of ``every``."""
        if self.every <= 0 or step % self.every != 0:
            return False
        self.save(step)
        return True

    def save(self, step: int) -> None:
        if not self.is_writer:
            return
        start = time.perf_counter()
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"step_{step:08d}.pt"
        tmp = path.with_suffix(".pt.tmp")
        state = {"step": step, "objects": {n: o.state_dict() for n, o in self.objects.items()}}
        torch.save(state, tmp)
        os.replace(tmp, path)
        self._prune()
        self._event(
            "checkpoint_save", step=step, duration=time.perf_counter() - start,
            bytes=path.stat().st_size,
        )

    def _prune(self) -> None:
        found = sorted(
            (int(m.group(1)), p) for p in self.directory.glob("step_*.pt") if (m := _NAME.search(p.name))
        )
        for _, path in found[: -self.keep]:
            path.unlink(missing_ok=True)

    def _event(self, name: str, **fields: Any) -> None:
        if self.scope is not None:
            self.scope.event(name, **{k: round(v, 6) if isinstance(v, float) else v for k, v in fields.items()})


def _unwrap(obj: Any) -> Any:
    """Save the bare module so checkpoints load with or without DDP."""
    return obj.module if isinstance(obj, DistributedDataParallel) else obj
