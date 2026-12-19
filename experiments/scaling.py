"""How much faster is DDP training on every GPU than on one?

    python experiments/scaling.py --out runs/scaling                       # every local GPU
    python experiments/scaling.py --device cpu --nproc 2 --models tiny --precisions fp32 \\
        --transports default --steps 30 --repeats 1 --out runs/scaling_cpu  # smoke test

Weak scaling: the per-GPU batch is fixed, so N GPUs process N times the
samples per step and perfect scaling keeps the step time flat. Efficiency
compares the N-GPU job with each GPU training on its own (one single-GPU run
per GPU, which also shows how far apart the GPUs themselves are):

    efficiency = throughput(N GPUs) / sum of single-GPU throughputs

The runs carry gpuscope telemetry, so the phase times show where the lost
time goes. A single GPU has no gradient all-reduce, so the extra "backward"
time with N GPUs is communication DDP could not hide behind the backward
pass, plus any wait for a slower peer. The rank that reached the all-reduce
last waited least, so its extra backward time is the closest to pure
communication; that is what "comm" reports.

Configurations run interleaved, one repeat after another, so slow drifts
(a GPU heating up over the session) spread over all of them.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path
from statistics import median

from allreduce_bench import TRANSPORTS
from launch import TRAIN, torchrun

from gpuscope.diagnose.timeline import timing_clock
from gpuscope.logs import load_run, samples_during
from gpuscope.telemetry.clock import PHASES

BLOCK_SIZE = {"tiny": 64, "small": 256, "medium": 256}  # tokens per sample, from examples/model.py


def configs(args: argparse.Namespace, nproc: int) -> list[dict]:
    out = []
    for model in args.models:
        for precision in args.precisions:
            base = {"model": model, "precision": precision}
            gpus = range(nproc) if args.device == "cuda" else [None]
            out += [{**base, "nproc": 1, "gpu": g, "transport": None} for g in gpus]
            out += [{**base, "nproc": nproc, "gpu": None, "transport": t} for t in args.transports]
    return out


def name(c: dict) -> str:
    where = f"gpu{c['gpu']}" if c["gpu"] is not None else c["transport"] or "single"
    return f"{c['model']}_{c['precision']}_n{c['nproc']}_{where}"


def run(c: dict, args: argparse.Namespace, out: Path) -> dict:
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    env = dict(TRANSPORTS[c["transport"]]) if c["transport"] else {}
    if c["gpu"] is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(c["gpu"])
    cmd = [TRAIN, "--device", args.device, "--model", c["model"], "--steps", args.steps,
           "--batch-size", args.batch_size, "--log-dir", out, "--log-every", args.steps]
    if c["precision"] == "amp":
        cmd.append("--amp")
    job = torchrun(cmd, c["nproc"], env=env, timeout=1800)
    (out / "torchrun.log").write_text(job.stderr[-20000:])
    if job.returncode != 0:
        print(f"  failed (exit {job.returncode}):\n{job.stderr[-2000:]}")
        return {**c, "ok": False}
    return {**c, "ok": True, "seconds": job.seconds, **measure(out, args.warmup, args.batch_size * BLOCK_SIZE[c["model"]])}


def measure(log_dir: Path, warmup: int, tokens_per_rank: int) -> dict:
    run = load_run(log_dir)
    clock = timing_clock(run)
    per_rank = {}
    for rank, log in run.items():
        steps = log.steps[warmup:]
        samples = samples_during(log.gpu, steps)
        clocks = [g["sm_clock_mhz"] for g in samples if g.get("sm_clock_mhz")]
        temps = [g["temp_c"] for g in samples if g.get("temp_c") is not None]
        per_rank[rank] = {
            "step_ms": median(s["step_time"] for s in steps) * 1000,
            "phases_ms": {p: round(median(s[clock].get(p, 0.0) for s in steps) * 1000, 3) for p in PHASES},
            "sm_clock_mhz": median(clocks) if clocks else None,
            "temp_c": median(temps) if temps else None,
        }
    # Ranks finish every step together; the slowest rank's median sets the pace.
    step_ms = max(r["step_ms"] for r in per_rank.values())
    return {
        "clock": clock,
        "step_ms": round(step_ms, 3),
        "tokens_per_s": round(len(run) * tokens_per_rank / (step_ms / 1000)),
        "ranks": per_rank,
    }


def summarize(results: list[dict]) -> str:
    ok = [r for r in results if r["ok"]]
    groups = defaultdict(list)
    for r in ok:
        groups[(r["model"], r["precision"])].append(r)
    lines = [
        "| model | precision | GPUs | transport | step (ms) | tokens/s | efficiency | backward (ms) | comm (ms) | SM clock (MHz) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for (model, precision), rs in groups.items():
        singles = defaultdict(list)
        for r in rs:
            if r["nproc"] == 1:
                singles[r["gpu"]].append(r)
        if not singles:
            continue
        single_tps = {g: median(r["tokens_per_s"] for r in v) for g, v in singles.items()}
        single_backward = median(r["ranks"][0]["phases_ms"]["backward"] for v in singles.values() for r in v)
        for g, v in sorted(singles.items(), key=lambda kv: str(kv[0])):
            lines.append(
                f"| {model} | {precision} | 1{f' (GPU {g})' if g is not None else ''} | - | {_med(v, 'step_ms'):.1f} |"
                f" {single_tps[g]:,.0f} | - | {median(r['ranks'][0]['phases_ms']['backward'] for r in v):.1f} | - |"
                f" {_clocks(v)} |"
            )
        multi = defaultdict(list)
        for r in rs:
            if r["nproc"] > 1:
                multi[r["transport"]].append(r)
        for transport, v in multi.items():
            n = v[0]["nproc"]
            # Ideal: every GPU at its own single-GPU speed. Without one per GPU (CPU), N x the one we have.
            ideal = sum(single_tps.values()) if len(single_tps) == n else n * median(single_tps.values())
            tps = median(r["tokens_per_s"] for r in v)
            backward = median(median(x["phases_ms"]["backward"] for x in r["ranks"].values()) for r in v)
            comm = median(min(x["phases_ms"]["backward"] for x in r["ranks"].values()) - single_backward for r in v)
            lines.append(
                f"| {model} | {precision} | {n} | {transport} | {_med(v, 'step_ms'):.1f} | {tps:,.0f} |"
                f" {tps / ideal:.0%} | {backward:.1f} | {comm:.1f} | {_clocks(v)} |"
            )
    failed = [name(r) for r in results if not r["ok"]]
    if failed:
        lines += ["", f"failed: {', '.join(failed)}"]
    return "\n".join(lines)


def _med(rs: list[dict], key: str) -> float:
    return median(r[key] for r in rs)


def _clocks(rs: list[dict]) -> str:
    ranks = sorted({k for r in rs for k in r["ranks"]})
    values = []
    for k in ranks:
        cs = [r["ranks"][k]["sm_clock_mhz"] for r in rs if k in r["ranks"] and r["ranks"][k]["sm_clock_mhz"]]
        values.append(f"{median(cs):.0f}" if cs else "-")
    return " / ".join(values)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--nproc", type=int, help="ranks in the multi-GPU runs (default: every GPU)")
    p.add_argument("--models", nargs="+", default=["small", "medium"])
    p.add_argument("--precisions", nargs="+", choices=["fp32", "amp"], default=["fp32", "amp"])
    p.add_argument("--transports", nargs="+", choices=sorted(TRANSPORTS), default=["default", "socket"])
    p.add_argument("--steps", type=int, default=80)
    p.add_argument("--warmup", type=int, default=15, help="initial steps left out of the medians")
    p.add_argument("--batch-size", type=int, default=16, help="per GPU")
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--out", default="runs/scaling")
    p.add_argument("--summarize", action="store_true", help="only re-print the table from results.json")
    args = p.parse_args()
    out = Path(args.out)
    if args.summarize:
        print(summarize(json.loads((out / "results.json").read_text())))
        return
    nproc = args.nproc
    if nproc is None:
        import torch

        nproc = torch.cuda.device_count() if args.device == "cuda" else 2
    plan = configs(args, nproc)
    results = []
    total = len(plan) * args.repeats
    for rep in range(args.repeats):
        for c in plan:
            r = run(c, args, out / f"rep{rep}" / name(c))
            results.append({**r, "repeat": rep})
            done = f"{r['step_ms']:.1f} ms/step, {r['tokens_per_s']:,} tokens/s, {r['seconds']}s" if r["ok"] else "FAILED"
            print(f"[{len(results)}/{total}] {name(c):<28} {done}", flush=True)
            (out / "results.json").write_text(json.dumps(results, indent=2))
    print()
    print(summarize(results))


if __name__ == "__main__":
    main()
