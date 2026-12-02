"""Build telemetry logs that follow DDP's timing rules, without running DDP.

Each rank runs its own timeline: other -> data -> prep -> forward -> backward
compute -> [all-reduce] -> optimizer. The all-reduce completes when the last
rank arrives; ranks that arrive early wait, and that wait is recorded in
their "backward" phase. A rank's optimizer/other time therefore delays its
arrival at the *next* step's all-reduce, as in real DDP.
"""

import json
import random
from pathlib import Path


def write_run(
    log_dir: Path,
    world: int,
    steps: int,
    local=lambda rank, step: {},
    gpu=None,
    clock="wall",
    seed=0,
):
    """``local(rank, step)`` returns extra seconds per phase for that rank/step;
    ``gpu(rank, step)`` returns NVML sample fields (or None)."""
    rng = random.Random(seed)
    base = {"data": 0.0003, "prep": 0.00005, "forward": 0.003, "backward": 0.005, "optimizer": 0.001, "other": 0.0001}
    log_dir.mkdir(parents=True, exist_ok=True)
    files = {r: open(log_dir / f"rank{r}.jsonl", "w") for r in range(world)}
    end = {r: 1000.0 for r in range(world)}
    for r in range(world):
        files[r].write(json.dumps({"type": "meta", "ts": end[r], "rank": r, "world_size": world, "restart_count": 0}) + "\n")
    for step in range(steps):
        phases, arrival, start = {}, {}, dict(end)
        for r in range(world):
            p = {k: v * rng.uniform(0.95, 1.05) for k, v in base.items()}
            for k, extra in local(r, step).items():
                p[k] += extra
            phases[r] = p
            arrival[r] = start[r] + p["other"] + p["data"] + p["prep"] + p["forward"] + p["backward"]
        reduced = max(arrival.values())
        for r, p in phases.items():
            p["backward"] += reduced - arrival[r]
            end[r] = reduced + p["optimizer"]
            step_time = end[r] - start[r]
            rec = {"type": "step", "rank": r, "attempt": 0, "step": step, "ts": end[r], "step_time": step_time,
                   "wall": p, "gpu": p if clock == "gpu" else None}
            files[r].write(json.dumps(rec) + "\n")
            if gpu:
                sample = gpu(r, step)
                if sample:
                    files[r].write(json.dumps({"type": "gpu", "rank": r, "ts": end[r] - step_time / 2, **sample}) + "\n")
    for r in range(world):
        files[r].write(json.dumps({"type": "event", "event": "close", "rank": r, "attempt": 0, "ts": end[r] + 0.1, "step": steps}) + "\n")
        files[r].close()


def healthy_gpu(rank, step, **over):
    sample = {"util": 97, "mem_used_mb": 4000, "power_w": 68, "temp_c": 60, "sm_clock_mhz": 1050,
              "throttle": ["sw_power_cap"]}
    sample.update(over)
    return sample
