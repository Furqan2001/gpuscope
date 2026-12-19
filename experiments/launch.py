"""Launch one torchrun job, the way every experiment does."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "examples" / "train_gpt.py"
TORCHRUN = [sys.executable, "-m", "torch.distributed.run"]  # the torchrun script may not sit next to python


@dataclass
class Job:
    returncode: int
    seconds: float
    stdout: str
    stderr: str


def torchrun(script_args: list[str], nproc: int, *, env: dict | None = None, max_restarts: int = 0,
             timeout: float = 600) -> Job:
    """Run ``script_args`` (script path first) on ``nproc`` local ranks.

    c10d rendezvous on a fresh port gives each restart a fresh store; static
    rendezvous (--master_addr) reuses one, and restarted ranks can read the
    dead attempt's addresses and hang.
    """
    env = {**os.environ, **(env or {})}
    if sys.platform == "darwin":
        env["GLOO_SOCKET_IFNAME"] = "lo0"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cmd = [
        *TORCHRUN, "--nnodes=1", f"--nproc_per_node={nproc}", f"--max-restarts={max_restarts}",
        "--rdzv-backend=c10d", f"--rdzv-endpoint=127.0.0.1:{port}", "--local-addr=127.0.0.1",
        *map(str, script_args),
    ]
    start = time.time()
    result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
    return Job(result.returncode, round(time.time() - start, 1), result.stdout, result.stderr)
