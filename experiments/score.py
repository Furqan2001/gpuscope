"""Score ``gpuscope diagnose`` against injected ground truth.

    python experiments/score.py runs/campaign [--json results.json]

A fault counts as detected when a finding of the same kind names the same
rank (and, for stragglers, overlaps the injected step window). Further
findings for the same fault (a straggler episode reported in pieces) count
as fragments, not false positives. Findings that match no injected fault are
false positives. Informational findings are ignored.

Real hardware also slows down on its own: a GPU that runs hotter than its
peer clocks lower under the same power cap. These are listed separately as
*uninjected hardware slowdowns*, never as detections:

  - throttling findings, which restate an NVML clock/throttle reading and
    are never injected;
  - compute straggler findings on a rank whose NVML SM clock ran measurably
    below its peers'. The clock comes from NVML, independent of the phase
    timing the straggler detector uses, so the two signals corroborate.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from gpuscope.diagnose import diagnose
from gpuscope.logs import load_run, samples_during

EXPECTED_CAUSE = {
    ("straggler", "data"): "data",
    ("straggler", "compute"): "compute",
    ("crash", "kill"): "killed",
    ("crash", "exception"): "exception",
    ("hang", None): "stuck in data",
}


CLOCK_GAP = 0.10  # a rank's median SM clock this far below its peers' counts as slow
WARMUP = 3  # initial steps per attempt left out, as the detector does


def slow_gpus(run_dir: Path) -> set[tuple[int, int]]:
    """(rank, attempt) pairs whose GPU clock ran measurably below their peers'."""
    run = load_run(run_dir)
    slow = set()
    for attempt in sorted({a for log in run.values() for a in log.attempts()}):
        clocks = {}
        for rank, log in run.items():
            steps = log.in_attempt(log.steps, attempt)[WARMUP:]
            samples = samples_during(log.gpu, steps)  # selected by time
            values = [g["sm_clock_mhz"] for g in samples if g.get("sm_clock_mhz")]
            if values:
                clocks[rank] = median(values)
        for rank, clock in clocks.items():
            peers = [c for r, c in clocks.items() if r != rank]
            if peers and clock < (1 - CLOCK_GAP) * median(peers):
                slow.add((rank, attempt))
    return slow


def load_truth(run_dir: Path) -> list[dict]:
    path = run_dir / "ground_truth.jsonl"
    return [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []


def score_run(run_dir: Path) -> dict:
    scenario = json.loads((run_dir / "scenario.json").read_text())
    truths = load_truth(run_dir)
    findings = [f for f in diagnose(run_dir) if f.severity != "info"]
    last_step = scenario["steps"] - 1
    matched: set[int] = set()
    outcomes = []
    for t in truths:
        kind = t["fault"]
        sub = t.get("where") if kind == "straggler" else t.get("mode")
        outcome = {"kind": f"{kind}_{sub}" if sub else kind, "rank": t["rank"], "detected": False,
                   "cause_ok": None, "onset_error": None, "delay_ms": (t.get("delay") or 0) * 1000,
                   "nproc": scenario["nproc"]}
        for i, f in enumerate(findings):
            if i in matched or f.kind != kind or f.rank != t["rank"] or f.attempt != t["attempt"]:
                continue
            if kind == "straggler":
                end = (t["until"] - 1) if t.get("until") else last_step
                if f.steps[1] < t["onset_step"] or f.steps[0] > end:
                    continue
                outcome["onset_error"] = f.steps[0] - t["onset_step"]
                outcome["end_error"] = f.steps[1] - end
            matched.add(i)
            if kind == "straggler":  # later pieces of the same episode
                pieces = [
                    j for j, g in enumerate(findings)
                    if j not in matched and g.kind == kind and g.rank == t["rank"] and g.attempt == t["attempt"]
                    and g.steps[1] >= t["onset_step"] and g.steps[0] <= end
                ]
                matched.update(pieces)
                outcome["fragments"] = len(pieces)
            outcome["detected"] = True
            outcome["cause_ok"] = f.cause == EXPECTED_CAUSE[(kind, sub)]
            outcome["metrics"] = f.metrics
            break
        outcomes.append(outcome)
    slow = slow_gpus(run_dir)
    false_positives, hardware = [], []
    for i, f in enumerate(findings):
        if i in matched:
            continue
        entry = {"kind": f.kind, "rank": f.rank, "attempt": f.attempt, "title": f.title}
        explained = f.kind == "throttling" or (
            f.kind == "straggler" and f.cause == "compute" and (f.rank, f.attempt) in slow
        )
        (hardware if explained else false_positives).append(entry)
    return {
        "run": run_dir.name, "scenario": scenario["kind"], "outcomes": outcomes,
        "false_positives": false_positives, "hardware_slowdowns": hardware,
    }


def summarize(results: list[dict]) -> str:
    by_kind = defaultdict(list)
    for r in results:
        for o in r["outcomes"]:
            by_kind[o["kind"]].append(o)
    lines = ["| fault | injected | detected | right cause | median onset error (steps) |", "|---|---|---|---|---|"]
    for kind in sorted(by_kind):
        os_ = by_kind[kind]
        det = [o for o in os_ if o["detected"]]
        onset = [abs(o["onset_error"]) for o in det if o["onset_error"] is not None]
        lines.append(
            f"| {kind} | {len(os_)} | {len(det)} ({len(det) / len(os_):.0%}) |"
            f" {sum(o['cause_ok'] for o in det)}/{len(det)} | {median(onset) if onset else '-'} |"
        )

    stragglers = [o for o in sum(by_kind.values(), []) if o["kind"].startswith("straggler")]
    if stragglers:
        lines += ["", "| straggler delay | injected | detected |", "|---|---|---|"]
        for d in sorted({o["delay_ms"] for o in stragglers}):
            group = [o for o in stragglers if o["delay_ms"] == d]
            hits = sum(o["detected"] for o in group)
            lines.append(f"| {d:g} ms | {len(group)} | {hits} ({hits / len(group):.0%}) |")

    recoveries = [o["metrics"] for o in sum(by_kind.values(), []) if o["detected"] and "restart_s" in o.get("metrics", {})]
    if recoveries:
        restart = median(m["restart_s"] for m in recoveries if m["restart_s"] is not None)
        redone = median(m["steps_redone"] for m in recoveries)
        lines += ["", f"recovery: median restart {restart:.1f} s, median {redone} steps redone ({len(recoveries)} failures)"]
    hangs = [o["metrics"]["detection_s"] for o in by_kind.get("hang", []) if o["detected"] and "detection_s" in o["metrics"]]
    if hangs:
        lines.append(f"hang detection: median {median(hangs):.1f} s from stall to peers' timeout")

    fragmented = [o for o in sum(by_kind.values(), []) if o.get("fragments")]
    if fragmented:
        lines.append(f"fragmented: {len(fragmented)} straggler episode(s) reported in more than one piece")
    fps = [fp for r in results for fp in r["false_positives"]]
    clean = [r for r in results if r["scenario"] == "clean"]
    lines += [
        "",
        f"false positives: {len(fps)} across {len(results)} runs"
        f" ({sum(bool(r['false_positives']) for r in clean)}/{len(clean)} clean runs flagged)",
    ]
    for r in results:
        for fp in r["false_positives"]:
            lines.append(f"  - {r['run']} ({r['scenario']}): {fp['title']}")
    hardware = [(r, h) for r in results for h in r.get("hardware_slowdowns", [])]
    if hardware:
        runs = sorted({r["run"] for r, _ in hardware})
        lines += [
            "",
            f"uninjected hardware slowdowns: {len(hardware)} finding(s) in {len(runs)} run(s)"
            f" (throttling, or compute stragglers on a GPU clocked >= {CLOCK_GAP:.0%} below its peers by NVML)",
        ]
        for r, h in hardware:
            lines.append(f"  - {r['run']} ({r['scenario']}): {h['title']}")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("campaign_dir")
    p.add_argument("--json", help="also write per-run results here")
    args = p.parse_args()
    runs = sorted(d for d in Path(args.campaign_dir).iterdir() if (d / "scenario.json").exists())
    results = [score_run(d) for d in runs]
    print(summarize(results))
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
