"""Who am I in the job? Works with or without an initialized process group."""

from __future__ import annotations

import os
import socket
from dataclasses import asdict, dataclass
from datetime import timedelta

import torch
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


def init_distributed(
    backend: str,
    timeout: timedelta = timedelta(minutes=10),
    device_id: torch.device | None = None,
) -> None:
    """``dist.init_process_group`` that survives torchrun restarts.

    Under torchrun, worker ranks bootstrap through the elastic agent's store,
    which outlives restarts. Keys left by a dead attempt then leak into the
    next one: gloo connection info (a relaunched rank stalls connecting to a
    peer that no longer exists) and NCCL's timeout dump signal, which NCCL
    writes past any key prefix (the new attempt then blocks at shutdown
    until NCCL's heartbeat monitor kills it, ~8 minutes later).

    So each attempt gets a fresh store: rank 0 starts one on a free port and
    publishes its address in the agent store under a per-attempt key.
    """
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    agent_store, rank, world_size = next(dist.rendezvous("env://", rank, world_size, timeout=timeout))
    attempt = os.environ.get("TORCHELASTIC_RESTART_COUNT", "0")
    bootstrap = dist.PrefixStore(f"gpuscope/attempt_{attempt}", agent_store)
    host = os.environ["MASTER_ADDR"]
    if rank == 0:
        store = dist.TCPStore(host, 0, world_size, is_master=True, timeout=timeout, wait_for_workers=False)
        bootstrap.set("store_port", str(store.port))
    else:
        port = int(bootstrap.get("store_port"))
        store = dist.TCPStore(host, port, world_size, is_master=False, timeout=timeout)
    dist.init_process_group(
        backend,
        store=store,
        rank=rank,
        world_size=world_size,
        timeout=timeout,
        device_id=device_id,
    )
