"""Command-line entry point: ``gpuscope <command> <log_dir>``."""

from __future__ import annotations

import argparse
from statistics import mean, median

from .logs import load_run
from .telemetry.clock import PHASES


def summarize(log_dir: str, warmup: int) -> None:
    run = load_run(log_dir)
    use_gpu = all(
        log.steps and log.steps[-1].get("gpu") is not None for log in run.values()
    )
    clock = "gpu" if use_gpu else "wall"
    print(f"run: {log_dir}   ranks: {len(run)}   timing: {clock}   (first {warmup} steps skipped)")
    print()
    header = f"{'rank':>4} {'steps':>6} {'step_ms':>9}" + "".join(f"{p:>10}" for p in PHASES)
    print(header)
    print("-" * len(header))
    for rank, log in run.items():
        steps = log.steps[warmup:]
        if not steps:
            print(f"{rank:>4} {'0':>6}")
            continue
        step_ms = median(s["step_time"] for s in steps) * 1000
        row = f"{rank:>4} {len(steps):>6} {step_ms:>9.1f}"
        for phase in PHASES:
            row += f"{median(s[clock].get(phase, 0.0) for s in steps) * 1000:>10.1f}"
        print(row)
    print("\nphase columns are median ms per step")

    if any(log.gpu for log in run.values()):
        print(
            f"\n{'rank':>4} {'util%':>6} {'mem_mb':>8} {'power_w':>8} {'temp_c':>7}"
            f" {'sm_mhz':>7}  throttle"
        )
        for rank, log in run.items():
            gpu = _during(log.gpu, log.steps[warmup:])
            if not gpu:
                continue
            reasons = sorted({r for g in gpu for r in (g["throttle"] or []) if r != "gpu_idle"})
            print(
                f"{rank:>4} {_mean(gpu, 'util'):>6.0f} {_max(gpu, 'mem_used_mb'):>8.0f}"
                f" {_mean(gpu, 'power_w'):>8.1f} {_max(gpu, 'temp_c'):>7.0f}"
                f" {_mean(gpu, 'sm_clock_mhz'):>7.0f}  {', '.join(reasons) or '-'}"
            )
        print("\nGPU columns cover the summarized steps only (util/power/clock mean, mem/temp max)")


def _during(samples: list[dict], steps: list[dict]) -> list[dict]:
    """GPU samples taken while ``steps`` were running, excluding startup and
    shutdown idle time that would drag averages down."""
    if not steps:
        return []
    start = steps[0]["ts"] - steps[0]["step_time"]
    end = steps[-1]["ts"]
    return [s for s in samples if start <= s["ts"] <= end]


def _mean(samples: list[dict], key: str) -> float:
    values = [s[key] for s in samples if s.get(key) is not None]
    return mean(values) if values else float("nan")


def _max(samples: list[dict], key: str) -> float:
    values = [s[key] for s in samples if s.get(key) is not None]
    return max(values) if values else float("nan")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="gpuscope")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("summarize", help="per-rank phase timing table")
    p.add_argument("log_dir")
    p.add_argument("--warmup", type=int, default=5, help="initial steps to skip")
    args = parser.parse_args(argv)
    if args.command == "summarize":
        summarize(args.log_dir, args.warmup)


if __name__ == "__main__":
    main()
