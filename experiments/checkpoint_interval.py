"""Checkpoint interval vs. Young/Daly, with real crashes and restarts.

    python experiments/checkpoint_interval.py --out runs/ckpt_interval
    python experiments/checkpoint_interval.py --device cpu --model tiny --steps 300 --mtbf-steps 80 \\
        --intervals 5 20 80 --seeds 1 --out runs/ckpt_cpu   # smoke test

Checkpointing often wastes time saving; checkpointing rarely wastes time
redoing lost work after each crash. Given the cost of one checkpoint C and
the mean time between failures M, Young (1974) puts the best interval at
sqrt(2CM), and Daly (2006) adds higher-order terms.

Each run trains a fixed number of steps with one checkpoint interval while
failures strike as a Poisson process: every attempt runs an exponentially
distributed number of steps (mean --mtbf-steps) before rank 0 is SIGKILLed,
and torchrun restarts the job from its last checkpoint. Failures arrive in
compute time (steps executed), never during a save or a restart. Every
interval replays the same random draws (common random numbers), so
differences between intervals come from the interval, not from luck. Rank 0
is the one killed because it writes the checkpoints: a crash at step s then
always comes after the save at s has finished, so where a restart resumes
is exact.

C, the step time and the restart cost R are measured from each run's own
telemetry, never assumed. They feed the Young and Daly formulas and a
simulation of the same failure process, which give predicted optima to
compare with the measured one.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from launch import TRAIN, torchrun

from gpuscope.logs import load_run

WARMUP = 3  # first steps after each (re)start run slow (CUDA init, allocator growth)


def draws(seed: int, mtbf_steps: float, n: int = 1000) -> list[int]:
    """Steps each attempt survives, exponentially distributed."""
    rng = random.Random(seed)
    return [max(1, math.ceil(rng.expovariate(1 / mtbf_steps))) for _ in range(n)]


def crash_steps(survive: list[int], interval: int, total: int) -> list[int]:
    """Step at which each attempt crashes. Attempt j starts from the last
    checkpoint before the previous crash and survives ``survive[j]`` steps.
    A crash at step s fires before step s runs, after the save at s."""
    steps, start = [], 0
    for d in survive:
        crash = start + d
        if crash >= total:
            return steps
        steps.append(crash)
        start = crash // interval * interval
    raise ValueError(f"interval {interval} never finishes {total} steps within {len(survive)} failures")


def simulate(interval: int, total: int, mtbf_steps: float, step_s: float, ckpt_s: float, restart_s: float,
             trials: int = 4000, seed: int = 0) -> dict:
    """Expected cost of the failure process above, from the measured unit costs."""
    rng = random.Random(seed)
    executed = saves = failures = 0
    for _ in range(trials):
        start = 0
        while True:
            crash = start + max(1, math.ceil(rng.expovariate(1 / mtbf_steps)))
            if crash >= total:
                executed += total - start
                saves += total // interval - start // interval
                break
            executed += crash - start
            saves += crash // interval - start // interval
            failures += 1
            start = crash // interval * interval
    executed, saves, failures = executed / trials, saves / trials, failures / trials
    return {
        "time_s": executed * step_s + saves * ckpt_s + failures * restart_s,
        "overhead_s": saves * ckpt_s + (executed - total) * step_s,
        "failures": failures,
    }


def young(ckpt_s: float, mtbf_s: float) -> float:
    return math.sqrt(2 * ckpt_s * mtbf_s)


def daly(ckpt_s: float, mtbf_s: float) -> float:
    """Daly (2006), eq. 37: the higher-order estimate, valid for C < 2M."""
    if ckpt_s >= 2 * mtbf_s:
        return mtbf_s
    x = ckpt_s / (2 * mtbf_s)
    return math.sqrt(2 * ckpt_s * mtbf_s) * (1 + math.sqrt(x) / 3 + x / 9) - ckpt_s


def run(args: argparse.Namespace, interval: int, seed: int, out: Path) -> dict:
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    crashes = crash_steps(draws(seed, args.mtbf_steps), interval, args.steps)
    fault = ";".join(f"crash:rank=0:step={s}:attempt={j}:mode=kill" for j, s in enumerate(crashes))
    cmd = [TRAIN, "--device", args.device, "--model", args.model, "--steps", args.steps,
           "--ckpt-every", interval, "--log-dir", out, "--log-every", 100]
    job = torchrun(cmd, args.nproc, env={"GPUSCOPE_FAULT": fault}, max_restarts=len(crashes), timeout=3600)
    shutil.rmtree(out / "ckpt", ignore_errors=True)  # a few hundred MB per run on GPU
    (out / "torchrun.log").write_text(job.stderr[-20000:])
    result = {"interval": interval, "seed": seed, "crashes": crashes, "returncode": job.returncode,
              "seconds": job.seconds}
    if job.returncode == 0:
        result.update(measure(out, crashes, interval, args.steps))
    (out / "scenario.json").write_text(json.dumps(result, indent=2))
    return result


def measure(log_dir: Path, crashes: list[int], interval: int, total: int) -> dict:
    """Unit costs and the time budget of one run, from rank 0's telemetry
    (ranks move in lockstep, and rank 0 does the saving)."""
    log = load_run(log_dir)[0]
    truth = [json.loads(l) for l in (log_dir / "ground_truth.jsonl").read_text().splitlines()]
    crash_ts = {t["attempt"]: t["ts"] for t in truth}
    resumes = [e["step"] for e in log.events if e["event"] == "resume"]
    expected = [s // interval * interval for s in crashes]
    saves = [e for e in log.events if e["event"] == "checkpoint_save"]
    saving = {(e["attempt"], e["step"] + d) for e in saves for d in (0, 1)}

    by_attempt = {a: log.in_attempt(log.steps, a) for a in log.attempts()}
    steady = [s for a, steps in by_attempt.items() for s in steps[WARMUP:] if (a, s["step"]) not in saving]
    step_s = median(s["step_time"] for s in steady)
    # A save lands in the step record that follows it (the "other" phase) and
    # can shift a little into the next one; the excess over a normal step is its cost.
    times = {(a, s["step"]): s["step_time"] for a, steps in by_attempt.items() for s in steps}
    ckpt_costs = [
        times[(e["attempt"], e["step"])] + times[(e["attempt"], e["step"] + 1)] - 2 * step_s
        for e in saves if (e["attempt"], e["step"]) in times and (e["attempt"], e["step"] + 1) in times
    ]
    # Restart: from the kill until the next attempt is back at full speed.
    restarts = []
    for j in range(len(crashes)):
        steps = by_attempt.get(j + 1, [])
        if j in crash_ts and len(steps) > WARMUP:
            restarts.append(steps[WARMUP]["ts"] - crash_ts[j] - (WARMUP + 1) * step_s)
    starts = [0, *resumes]
    executed = sum(c - s for c, s in zip(crashes, starts)) + total - starts[-1]
    end = max(s["ts"] for steps in by_attempt.values() for s in steps)
    return {
        "resumes_ok": resumes == expected,
        "step_s": step_s,
        "ckpt_s": median(ckpt_costs) if ckpt_costs else None,
        "save_s": median(e["duration"] for e in saves) if saves else None,
        "restart_s": median(restarts) if restarts else None,
        "job_s": end - log.meta[0]["ts"],
        "saves": len(saves),
        "executed": executed,
        "redone": executed - total,
        "overhead_s": len(saves) * (median(ckpt_costs) if ckpt_costs else 0) + (executed - total) * step_s,
    }


def summarize(results: list[dict], config: dict) -> str:
    args = argparse.Namespace(**config)
    ok = [r for r in results if r["returncode"] == 0]
    if not ok:
        return "no successful runs"
    step_s = median(r["step_s"] for r in ok)
    ckpt_s = median(r["ckpt_s"] for r in ok if r["ckpt_s"] is not None)
    restarts = [r["restart_s"] for r in ok if r["restart_s"] is not None]
    restart_s = median(restarts) if restarts else 0.0
    mtbf_s = args.mtbf_steps * step_s
    lines = [
        f"measured: step {step_s * 1000:.1f} ms, checkpoint cost C {ckpt_s * 1000:.0f} ms"
        f" (raw save {median(r['save_s'] for r in ok if r['save_s']) * 1000:.0f} ms),"
        f" restart R {restart_s:.1f} s; MTBF M = {args.mtbf_steps:g} steps = {mtbf_s:.1f} s of compute",
    ]
    bad = [f"k={r['interval']} seed={r['seed']}" for r in ok if not r["resumes_ok"]]
    if bad:
        lines.append(f"WARNING: resumed from an unexpected checkpoint in {', '.join(bad)}")
    lines += [
        "",
        "| interval (steps) | failures | steps redone | checkpoint + rework (s) | job time (s) | simulated overhead (s) | simulated job time (s) |",
        "|---|---|---|---|---|---|---|",
    ]
    by_k = defaultdict(list)
    for r in ok:
        by_k[r["interval"]].append(r)
    measured = {}
    for k in sorted(by_k):
        rs = by_k[k]
        sim = simulate(k, args.steps, args.mtbf_steps, step_s, ckpt_s, restart_s)
        measured[k] = mean(r["overhead_s"] for r in rs)
        lines.append(
            f"| {k} | {mean(len(r['crashes']) for r in rs):.1f} | {mean(r['redone'] for r in rs):.0f} |"
            f" {measured[k]:.1f} | {mean(r['job_s'] for r in rs):.1f} | {sim['overhead_s']:.1f} |"
            f" {sim['time_s']:.1f} |"
        )
    grid = range(1, min(args.steps, 8 * args.mtbf_steps) + 1)
    sim_best = min(grid, key=lambda k: simulate(k, args.steps, args.mtbf_steps, step_s, ckpt_s, restart_s,
                                                  trials=1000)["overhead_s"])
    lines += [
        "",
        f"best measured interval: {min(measured, key=measured.get)} steps (of {', '.join(map(str, sorted(measured)))});"
        f" {len(ok) // len(by_k)} seed(s) each",
        f"Young sqrt(2CM): {young(ckpt_s, mtbf_s) / step_s:.1f} steps; Daly: {daly(ckpt_s, mtbf_s) / step_s:.1f} steps;"
        f" simulated optimum: {sim_best} steps",
    ]
    failed = [f"k={r['interval']} seed={r['seed']} (exit {r['returncode']})" for r in results if r["returncode"] != 0]
    if failed:
        lines.append(f"failed: {', '.join(failed)}")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--nproc", type=int, default=2)
    p.add_argument("--model", default="small")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--mtbf-steps", type=float, default=200, help="mean steps an attempt survives")
    p.add_argument("--intervals", nargs="+", type=int, default=[5, 10, 20, 40, 80, 160])
    p.add_argument("--seeds", type=int, default=3, help="failure sequences, each replayed at every interval")
    p.add_argument("--out", default="runs/ckpt_interval")
    p.add_argument("--summarize", action="store_true", help="only re-print the table from results.json")
    args = p.parse_args()
    out = Path(args.out)
    if args.summarize:
        saved = json.loads((out / "results.json").read_text())
        print(summarize(saved["runs"], saved["config"]))
        return
    config = {"steps": args.steps, "mtbf_steps": args.mtbf_steps, "model": args.model, "nproc": args.nproc,
              "device": args.device}
    results = []
    total = len(args.intervals) * args.seeds
    for seed in range(args.seeds):
        for k in args.intervals:
            r = run(args, k, seed, out / f"seed{seed}" / f"every_{k:03d}")
            results.append(r)
            status = (f"{len(r['crashes'])} crashes, {r['redone']} steps redone, job {r['job_s']:.1f}s"
                      if r["returncode"] == 0 else f"FAILED (exit {r['returncode']})")
            print(f"[{len(results)}/{total}] every {k:>3} steps, seed {seed}: {status}  ({r['seconds']}s)", flush=True)
            (out / "results.json").write_text(json.dumps({"config": config, "runs": results}, indent=2))
    print()
    print(summarize(results, config))


if __name__ == "__main__":
    main()
