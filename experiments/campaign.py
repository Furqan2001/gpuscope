"""Run many randomized fault-injection scenarios of the example trainer.

    python experiments/campaign.py --runs 40 --out runs/campaign            # CPU, 2-4 ranks
    python experiments/campaign.py --device cuda --runs 20 --out runs/gpu   # all local GPUs
    python experiments/score.py runs/campaign

Each run gets its own directory with telemetry, ``ground_truth.jsonl``
(written by the injector) and ``scenario.json``. Runs execute one at a time:
concurrent runs would compete for CPU and distort the timings being judged.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TORCHRUN = [sys.executable, "-m", "torch.distributed.run"]  # the torchrun script may not sit next to python

KINDS = ["clean"] * 2 + ["straggler_data"] * 3 + ["straggler_compute"] * 3 + ["crash_kill", "crash_exception", "hang"]
PRESETS = {  # step times differ ~10x, so delays scale with them
    "cpu": {"model": "tiny", "delays_ms": [0.5, 1, 2, 4, 8], "timeout": 4},
    "cuda": {"model": "small", "delays_ms": [2, 5, 10, 20, 40], "timeout": 20},
}


def scenario(rng: random.Random, steps: int, cfg: dict) -> dict:
    kind = rng.choice(KINDS)
    nproc = cfg["nproc"] or rng.choice([2, 3, 4])
    rank = rng.randrange(nproc)
    s: dict = {
        "kind": kind, "nproc": nproc, "steps": steps, "device": cfg["device"], "model": cfg["model"],
        "args": [], "fault": "", "max_restarts": 0,
    }
    if kind.startswith("straggler"):
        onset = rng.randint(10, 25)
        until = onset + rng.randint(15, 30) if rng.random() < 0.7 else None
        delay = rng.choice(cfg["delays_ms"]) / 1000
        where = kind.split("_")[1]
        s["fault"] = f"straggler:rank={rank}:step={onset}:delay={delay}:where={where}" + (
            f":until={until}" if until else ""
        )
        s["delay_ms"] = delay * 1000
    elif kind.startswith("crash") or kind == "hang":
        step = rng.randint(15, 40)
        s["fault"] = (
            f"hang:rank={rank}:step={step}" if kind == "hang"
            else f"crash:rank={rank}:step={step}:mode={kind.split('_')[1]}"
        )
        s["max_restarts"] = 1
        s["args"] = ["--ckpt-every", "10", "--timeout", str(cfg["timeout"])]
    return s


def run(s: dict, out: Path) -> dict:
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    env = {**os.environ, "GPUSCOPE_FAULT": s["fault"]}
    if sys.platform == "darwin":
        env["GLOO_SOCKET_IFNAME"] = "lo0"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cmd = [
        *TORCHRUN, "--nnodes=1", f"--nproc_per_node={s['nproc']}", f"--max-restarts={s['max_restarts']}",
        "--rdzv-backend=c10d", f"--rdzv-endpoint=127.0.0.1:{port}", "--local-addr=127.0.0.1",
        str(ROOT / "examples" / "train_gpt.py"), "--device", s["device"], "--model", s["model"],
        "--steps", str(s["steps"]),
        "--log-dir", str(out), *s["args"],
    ]
    start = time.time()
    result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
    s = {**s, "returncode": result.returncode, "seconds": round(time.time() - start, 1)}
    (out / "scenario.json").write_text(json.dumps(s, indent=2))
    (out / "torchrun.log").write_text(result.stderr[-20000:])
    return s


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=int, default=40)
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="runs/campaign")
    p.add_argument("--device", choices=sorted(PRESETS), default="cpu")
    p.add_argument("--nproc", type=int, help="ranks per run (default: 2-4 on CPU, every GPU on CUDA)")
    args = p.parse_args()
    cfg = {**PRESETS[args.device], "device": args.device, "nproc": args.nproc}
    if args.device == "cuda" and not cfg["nproc"]:
        import torch

        cfg["nproc"] = torch.cuda.device_count()
    rng = random.Random(args.seed)
    for i in range(args.runs):
        s = run(scenario(rng, args.steps, cfg), Path(args.out) / f"run_{i:03d}")
        print(f"[{i + 1}/{args.runs}] {s['kind']:<18} nproc={s['nproc']} rc={s['returncode']} {s['seconds']}s  {s['fault']}",
              flush=True)


if __name__ == "__main__":
    main()
