"""Command-line entry point: ``gpuscope <command> <log_dir>``."""

from __future__ import annotations

import argparse
import json
from statistics import mean, median

from .logs import load_run, samples_during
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
            gpu = samples_during(log.gpu, log.steps[warmup:])
            if not gpu:
                continue
            reasons = sorted({r for g in gpu for r in (g["throttle"] or []) if r != "gpu_idle"})
            print(
                f"{rank:>4} {_mean(gpu, 'util'):>6.0f} {_max(gpu, 'mem_used_mb'):>8.0f}"
                f" {_mean(gpu, 'power_w'):>8.1f} {_max(gpu, 'temp_c'):>7.0f}"
                f" {_mean(gpu, 'sm_clock_mhz'):>7.0f}  {', '.join(reasons) or '-'}"
            )
        print("\nGPU columns cover the summarized steps only (util/power/clock mean, mem/temp max)")

    _print_lifecycle(run)


def _print_lifecycle(run) -> None:
    """Restarts and checkpoints, as seen by the lowest rank."""
    log = next(iter(run.values()))
    saves = [e for e in log.events if e["event"] == "checkpoint_save"]
    if len(log.meta) < 2 and not saves:
        return
    t0 = log.meta[0]["ts"]
    print(f"\nattempts (rank {log.rank})")
    for meta in log.meta:
        attempt = meta["restart_count"]
        steps = [s["step"] for s in log.steps if s.get("attempt") == attempt]
        span = f"steps {steps[0]}-{steps[-1]}" if steps else "no steps"
        line = f"  #{attempt}  {span:<16} started +{meta['ts'] - t0:.1f}s"
        load = next(
            (e for e in log.events if e["event"] == "checkpoint_load" and e["attempt"] == attempt), None
        )
        if load:
            line += f"  resumed from step {load['step']} (load {load['duration'] * 1000:.0f} ms)"
        print(line)
    if saves:
        ms = median(e["duration"] for e in saves) * 1000
        print(f"checkpoints: {len(saves)} saved, median {ms:.0f} ms, {saves[-1]['bytes'] / 2**20:.1f} MB each")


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
    p = sub.add_parser("diagnose", help="detect stragglers, throttling, crashes and hangs")
    p.add_argument("log_dir")
    p.add_argument("--json", action="store_true", help="machine-readable findings")
    p = sub.add_parser("report", help="self-contained HTML report: findings, timeline, GPU counters")
    p.add_argument("log_dir")
    p.add_argument("-o", "--out", help="output file (default: <log_dir>/report.html)")
    args = parser.parse_args(argv)
    if args.command == "summarize":
        summarize(args.log_dir, args.warmup)
    elif args.command == "diagnose":
        from .diagnose import diagnose, render

        findings = diagnose(args.log_dir)
        if args.json:
            print(json.dumps([f.to_dict() for f in findings], indent=2))
        else:
            print(render(findings, args.log_dir), end="")
    elif args.command == "report":
        from .report import write_report

        print(f"wrote {write_report(args.log_dir, args.out)}")


if __name__ == "__main__":
    main()
