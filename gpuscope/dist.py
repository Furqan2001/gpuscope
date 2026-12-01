"""Who am I in the job? Works with or without an initialized process group."""

from __future__ import annotations

import os
import socket
from dataclasses import asdict, dataclass

import torch.distributed as dist


@dataclass(frozen=True)
class RankInfo:
    rank: int
    local_rank: int
    world_size: int
    hostname: str
    restart_count: int

    @classmethod
    def detect(cls) -> "RankInfo":
        if dist.is_available() and dist.is_initialized():
            rank, world_size = dist.get_rank(), dist.get_world_size()
        else:
            rank = int(os.environ.get("RANK", 0))
            world_size = int(os.environ.get("WORLD_SIZE", 1))
        return cls(
            rank=rank,
            local_rank=int(os.environ.get("LOCAL_RANK", rank)),
            world_size=world_size,
            hostname=socket.gethostname(),
            # Set by torchrun; increments each time the job is relaunched.
            restart_count=int(os.environ.get("TORCHELASTIC_RESTART_COUNT", 0)),
        )

    def as_dict(self) -> dict:
        return asdict(self)
