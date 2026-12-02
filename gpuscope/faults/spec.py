"""Fault descriptions and the ``GPUSCOPE_FAULT`` string format.

    GPUSCOPE_FAULT="crash:rank=1:step=30"
    GPUSCOPE_FAULT="straggler:rank=0:step=10:until=40:delay=0.2:where=compute"
    GPUSCOPE_FAULT="hang:rank=2:step=50;straggler:rank=1:step=5:delay=0.05"

Faults are separated by ``;`` and fields by ``:``. Every fault targets one
rank, starts at a training step, and by default only fires on the first
launch (``attempt=0``) so a restarted job does not hit the same crash again.
"""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass
from typing import ClassVar

ENV_VAR = "GPUSCOPE_FAULT"


@dataclass(frozen=True)
class Fault:
    kind: ClassVar[str]
    rank: int
    step: int
    attempt: int = 0  # torchrun restart count during which the fault is armed


@dataclass(frozen=True)
class Crash(Fault):
    """The rank dies at the start of ``step``: SIGKILL (like an OOM kill) or
    an uncaught Python exception."""

    kind: ClassVar[str] = "crash"
    mode: str = "kill"  # "kill" | "exception"


@dataclass(frozen=True)
class Hang(Fault):
    """The rank stops making progress at the start of ``step`` but stays
    alive, so its peers block in the next collective until it times out."""

    kind: ClassVar[str] = "hang"


@dataclass(frozen=True)
class Straggler(Fault):
    """The rank adds ``delay`` seconds per step from ``step`` until ``until``
    (exclusive; forever if unset), either while loading data or as extra
    device work during the forward pass."""

    kind: ClassVar[str] = "straggler"
    delay: float = 0.1
    until: int | None = None
    where: str = "data"  # "data" | "compute"


KINDS: dict[str, type[Fault]] = {cls.kind: cls for cls in (Crash, Hang, Straggler)}


def parse(spec: str) -> list[Fault]:
    faults = []
    for part in filter(None, (p.strip() for p in spec.split(";"))):
        kind, *fields = part.split(":")
        if kind not in KINDS:
            raise ValueError(f"unknown fault {kind!r} in {part!r}; expected one of {sorted(KINDS)}")
        cls = KINDS[kind]
        types = {f.name: f.type for f in dataclasses.fields(cls)}
        kwargs = {}
        for field in fields:
            key, sep, value = field.partition("=")
            if not sep or key not in types:
                raise ValueError(f"bad field {field!r} for {kind}; expected one of {sorted(types)}")
            kwargs[key] = _convert(value, types[key])
        try:
            faults.append(cls(**kwargs))
        except TypeError as e:
            raise ValueError(f"{part!r}: {e}") from None
    return faults


def from_env() -> list[Fault]:
    return parse(os.environ.get(ENV_VAR, ""))


def _convert(value: str, annotation: str) -> int | float | str:
    if annotation.startswith("int"):
        return int(value)
    if annotation.startswith("float"):
        return float(value)
    return value
