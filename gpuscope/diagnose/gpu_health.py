"""Throttling and utilization from NVML samples.

Power-capped clocks alone are not flagged: power-limited GPUs (e.g. the 70 W
T4) sit at their power cap under any real load. A GPU is called throttled
when it reports a thermal/hardware slowdown, or runs clearly slower than its
peers in the same job.
"""

from __future__ import annotations

from statistics import mean, median

from ..logs import RankLog, samples_during
from .findings import Finding, Thresholds

HARD_THROTTLE = {"sw_thermal", "hw_thermal", "hw_slowdown", "hw_power_brake"}


def gpu_stats(run: dict[int, RankLog], th: Thresholds) -> dict[int, dict]:
    stats = {}
    for rank, log in run.items():
        samples = []
        for attempt in log.attempts():
            steps = log.in_attempt(log.steps, attempt)[th.warmup:]
            samples += samples_during(log.in_attempt(log.gpu, attempt) or log.gpu, steps)
        if not samples:
            continue
        reasons = [set(s.get("throttle") or []) for s in samples]
        stats[rank] = {
            "samples": len(samples),
            "util": _mean(samples, "util"),
            "clock": _median(samples, "sm_clock_mhz"),
            "temp_max": max((s["temp_c"] for s in samples if s.get("temp_c") is not None), default=None),
            "power": _mean(samples, "power_w"),
            "hard_fraction": sum(bool(r & HARD_THROTTLE) for r in reasons) / len(samples),
            "hard_reasons": sorted(set().union(*reasons) & HARD_THROTTLE),
            "power_cap_fraction": sum("sw_power_cap" in r for r in reasons) / len(samples),
            "ts": (samples[0]["ts"], samples[-1]["ts"]),
        }
    return stats


def find_gpu_issues(run: dict[int, RankLog], th: Thresholds) -> list[Finding]:
    stats = gpu_stats(run, th)
    findings = []
    for rank, s in stats.items():
        evidence = []
        cause = None
        if s["hard_fraction"] >= th.throttle_fraction:
            cause = "thermal" if any("thermal" in r for r in s["hard_reasons"]) else "hardware"
            evidence.append(
                f"{', '.join(s['hard_reasons'])} slowdown reported in {s['hard_fraction']:.0%} of samples"
                f" (max {s['temp_max']} C)"
            )
        peers = [stats[q]["clock"] for q in stats if q != rank and stats[q]["clock"]]
        if peers and s["clock"]:
            peer_clock = median(peers)
            gap = 1 - s["clock"] / peer_clock
            if gap > th.clock_gap:
                cause = cause or "clock"
                evidence.append(f"SM clock {s['clock']:.0f} MHz vs {peer_clock:.0f} MHz on peers ({gap:.0%} lower)")
        if evidence:
            findings.append(Finding(
                kind="throttling", severity="warning", title=f"GPU on rank {rank} is throttled",
                rank=rank, cause=cause, evidence=evidence,
                metrics={"sm_clock_mhz": s["clock"], "temp_max_c": s["temp_max"]},
            ))
        if s["util"] is not None and s["util"] < th.min_util:
            findings.append(Finding(
                kind="underutilized", severity="warning", title=f"GPU on rank {rank} is underutilized",
                rank=rank, evidence=[f"mean utilization {s['util']:.0f}% during training"],
                metrics={"util": round(s["util"], 1)},
            ))

    capped = [r for r, s in stats.items() if s["power_cap_fraction"] >= 0.5]
    if capped and len(capped) == len(stats) and not any(f.kind == "throttling" for f in findings):
        clocks = [stats[r]["clock"] for r in capped if stats[r]["clock"]]
        findings.append(Finding(
            kind="power_capped", severity="info", title="GPUs are running at their power limit",
            evidence=[
                f"all {len(capped)} GPUs report sw_power_cap; median SM clock {median(clocks):.0f} MHz",
                "expected at full load on power-limited GPUs; not treated as a fault",
            ],
        ))
    return findings


def _mean(samples, key):
    values = [s[key] for s in samples if s.get(key) is not None]
    return mean(values) if values else None


def _median(samples, key):
    values = [s[key] for s in samples if s.get(key) is not None]
    return median(values) if values else None
