import json

import pytest

from gpuscope.diagnose import diagnose, render
from synthetic import healthy_gpu, write_run


def kinds(findings):
    return sorted(f.kind for f in findings)


@pytest.mark.parametrize("world", [2, 4, 8])
def test_healthy_run_has_no_findings(tmp_path, world):
    write_run(tmp_path, world=world, steps=60)
    findings = diagnose(tmp_path)
    assert findings == []
    assert "No problems found." in render(findings, tmp_path)


@pytest.mark.parametrize("world", [2, 4, 8])
@pytest.mark.parametrize(
    "phase, cause",
    [("data", "data"), ("prep", "data"), ("forward", "compute"), ("optimizer", "compute"), ("other", "host")],
)
def test_straggler_rank_cause_and_episode(tmp_path, world, phase, cause):
    slow = world - 1

    def local(rank, step):
        return {phase: 0.004} if rank == slow and 20 <= step < 40 else {}

    write_run(tmp_path, world=world, steps=60, local=local)
    (f,) = diagnose(tmp_path)
    assert (f.kind, f.rank, f.cause) == ("straggler", slow, cause)
    assert abs(f.steps[0] - 20) <= 2 and abs(f.steps[1] - 39) <= 2


def test_known_limit_backward_only_slowdown_is_invisible(tmp_path):
    """A rank slow *only* in backward compute arrives last, but its peers'
    wait also lands in backward, so every rank records the same backward
    time. Phase timing cannot separate the two; a real slow GPU also slows
    forward (next test), and per-bucket all-reduce timing would close this gap."""
    write_run(tmp_path, world=3, steps=40, local=lambda r, s: {"backward": 0.004} if r == 1 and s >= 10 else {})
    assert diagnose(tmp_path) == []


def test_uniformly_slow_rank_is_caught_through_forward(tmp_path):
    write_run(tmp_path, world=3, steps=40,
              local=lambda r, s: {"forward": 0.0015, "backward": 0.0025} if r == 1 and s >= 10 else {})
    (f,) = diagnose(tmp_path)
    assert (f.rank, f.cause) == (1, "compute")


def test_small_lag_below_threshold_is_ignored(tmp_path):
    # 0.3 ms on a ~9.5 ms step is ~3%, under the 10% default.
    write_run(tmp_path, world=4, steps=60, local=lambda r, s: {"data": 0.0003} if r == 2 else {})
    assert diagnose(tmp_path) == []


def test_everyone_slow_on_data_is_input_bound_not_a_straggler(tmp_path):
    write_run(tmp_path, world=4, steps=40, local=lambda r, s: {"data": 0.004})
    assert kinds(diagnose(tmp_path)) == ["input_bound"]


def test_power_cap_alone_is_informational(tmp_path):
    write_run(tmp_path, world=2, steps=40, gpu=healthy_gpu, clock="gpu")
    findings = diagnose(tmp_path)
    assert kinds(findings) == ["power_capped"]
    assert "No problems found." in render(findings, tmp_path)


def test_thermal_throttled_gpu_explains_compute_straggler(tmp_path):
    def gpu(rank, step):
        if rank == 1:
            return healthy_gpu(rank, step, sm_clock_mhz=780, temp_c=87, throttle=["sw_power_cap", "hw_thermal"])
        return healthy_gpu(rank, step)

    def local(rank, step):  # throttled GPU computes ~50% slower
        return {"forward": 0.0015, "backward": 0.0025} if rank == 1 and step >= 15 else {}

    write_run(tmp_path, world=2, steps=40, local=local, gpu=gpu, clock="gpu")
    findings = {f.kind: f for f in diagnose(tmp_path)}
    assert set(findings) == {"straggler", "throttling"}
    # Impact from healthy-step baseline includes the hidden backward slowdown (~40%).
    assert findings["straggler"].metrics["slowdown"] > 0.3
    assert findings["throttling"].rank == 1 and findings["throttling"].cause == "thermal"
    assert findings["straggler"].rank == 1 and findings["straggler"].metrics["throttled"]
    assert any("throttled" in e for e in findings["straggler"].evidence)


def test_underutilized_gpu_waiting_for_straggler(tmp_path):
    def gpu(rank, step):
        return healthy_gpu(rank, step, util=45 if rank == 0 else 95)

    write_run(tmp_path, world=2, steps=40, local=lambda r, s: {"data": 0.01} if r == 1 else {},
              gpu=gpu, clock="gpu")
    under = next(f for f in diagnose(tmp_path) if f.kind == "underutilized")
    assert (under.rank, under.cause) == (0, "waiting")


def _events(path, records):
    with open(path, "a") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def _failed_attempt(tmp_path, world, exits):
    """A one-attempt run that ended without close events, plus given exit records."""
    write_run(tmp_path, world=world, steps=12)
    for r in range(world):  # drop the clean-close events
        p = tmp_path / f"rank{r}.jsonl"
        p.write_text("".join(l + "\n" for l in p.read_text().splitlines() if '"close"' not in l))
    for rank, record in exits.items():
        _events(tmp_path / f"rank{rank}.jsonl", [{"type": "event", "event": "exit", "rank": rank, "attempt": 0, "ts": 2000.0, **record}])


def test_silent_rank_is_the_crash_culprit(tmp_path):
    waiting = {"reason": "SIGTERM", "step": 12, "phase": "backward", "since": 0.03}
    _failed_attempt(tmp_path, 3, {0: waiting, 2: waiting})
    (f,) = diagnose(tmp_path)
    assert (f.kind, f.rank, f.cause, f.steps) == ("crash", 1, "killed", (12, 12))
    assert "job did not restart" in f.evidence[-1]


def test_exception_beats_communication_errors(tmp_path):
    _failed_attempt(tmp_path, 3, {
        0: {"reason": "exception", "error": "RuntimeError: Connection closed by peer", "step": 12, "phase": "backward", "since": 0.1},
        1: {"reason": "exception", "error": "torch.OutOfMemoryError: CUDA out of memory", "step": 12, "phase": "forward", "since": 0.0},
        2: {"reason": "SIGTERM", "step": 12, "phase": "backward", "since": 0.2},
    })
    (f,) = diagnose(tmp_path)
    assert (f.kind, f.rank, f.cause) == ("crash", 1, "exception")


def test_rank_stuck_outside_the_collective_is_the_hang(tmp_path):
    _failed_attempt(tmp_path, 4, {
        0: {"reason": "exception", "error": "RuntimeError: Timed out waiting 5000ms for recv", "step": 12, "phase": "backward", "since": 5.0},
        1: {"reason": "exception", "error": "RuntimeError: Timed out waiting 5000ms for recv", "step": 12, "phase": "backward", "since": 5.0},
        2: {"reason": "SIGTERM", "step": 12, "phase": "data", "since": 5.4},
        3: {"reason": "exception", "error": "RuntimeError: Timed out waiting 5000ms for recv", "step": 12, "phase": "backward", "since": 5.0},
    })
    (f,) = diagnose(tmp_path)
    assert (f.kind, f.rank, f.cause) == ("hang", 2, "stuck in data")


def test_mildly_throttled_gpu_is_still_reported_by_clock(tmp_path):
    """~25% slower GPU: lateness alone stays under the straggler threshold,
    but the clock gap to peers flags it."""
    def gpu(rank, step):
        return healthy_gpu(rank, step, sm_clock_mhz=800 if rank == 1 else 1050)

    write_run(tmp_path, world=2, steps=40, local=lambda r, s: {"forward": 0.00075, "backward": 0.00125} if r == 1 else {},
              gpu=gpu, clock="gpu")
    throttled = [f for f in diagnose(tmp_path) if f.kind == "throttling"]
    assert [(f.rank, f.cause) for f in throttled] == [(1, "clock")]


def _heartbeats(path, rank, start, seconds, **pos):
    _events(path, [
        {"type": "hb", "rank": rank, "attempt": 0, "ts": start + i, **pos} for i in range(int(seconds) + 1)
    ])


def test_gpu_hang_with_watchdog_aborted_peers(tmp_path):
    """NCCL: peers' GPUs sit in the all-reduce while Python runs ahead, then the
    watchdog aborts them without an exit record. The hung rank is the one
    stuck outside the collective, not the silent ones."""
    _failed_attempt(tmp_path, 2, {
        1: {"reason": "SIGTERM", "step": 12, "phase": "data", "since": 20.4, "gpu_step": 12, "gpu_phase": "data"},
    })
    _heartbeats(tmp_path / "rank0.jsonl", 0, 1980.0, 19, step=14, phase="forward", since=0.0,
                gpu_step=12, gpu_phase="backward")
    (f,) = diagnose(tmp_path)
    assert (f.kind, f.rank, f.cause) == ("hang", 1, "stuck in data")


def test_gpu_crash_uses_gpu_position_of_waiting_peers(tmp_path):
    """Python on the surviving rank is two steps ahead; its GPU is waiting
    in the all-reduce of the step the dead rank never reached."""
    _failed_attempt(tmp_path, 2, {
        0: {"reason": "SIGTERM", "step": 14, "phase": "forward", "since": 0.01, "gpu_step": 12, "gpu_phase": "backward"},
    })
    (f,) = diagnose(tmp_path)
    assert (f.kind, f.rank, f.cause, f.steps) == ("crash", 1, "killed", (12, 12))


def test_gpu_hang_ignores_the_abort_teardown_heartbeat(tmp_path):
    """Seen on Kaggle: when NCCL aborts the stuck all-reduce, the peer's stream
    runs on into the optimizer and one last heartbeat records that just before
    the process dies. The long stall, not the teardown, is where it was."""
    _failed_attempt(tmp_path, 2, {
        1: {"reason": "SIGTERM", "step": 12, "phase": "data", "since": 20.4, "gpu_step": 12, "gpu_phase": "data"},
    })
    _heartbeats(tmp_path / "rank0.jsonl", 0, 1980.0, 19, step=13, phase="other", since=0.0,
                gpu_step=12, gpu_phase="backward")
    _events(tmp_path / "rank0.jsonl", [{"type": "hb", "rank": 0, "attempt": 0, "ts": 2000.0, "step": 13,
                                        "phase": "other", "since": 20.0, "gpu_step": 12, "gpu_phase": "optimizer"}])
    (f,) = diagnose(tmp_path)
    assert (f.kind, f.rank, f.cause) == ("hang", 1, "stuck in data")


def test_rank_slow_all_run_is_one_episode_despite_checkpoints(tmp_path):
    """Seen on Kaggle: a hotter GPU clocks ~25% lower for the whole run, near the
    straggler threshold, while rank 0 pauses to save a checkpoint every 10
    steps. That is one episode, and with no balanced steps to compare against
    the slowdown is estimated from the lag."""
    write_run(tmp_path, world=2, steps=60, clock="gpu", local=lambda r, s: (
        {"forward": 0.0011} if r == 1 else {"other": 0.02} if s % 10 == 1 and s > 1 else {}
    ))
    _events(tmp_path / "rank0.jsonl", [
        {"type": "event", "event": "checkpoint_save", "rank": 0, "attempt": 0, "ts": 1000.0, "step": s}
        for s in range(10, 60, 10)
    ])
    (f,) = diagnose(tmp_path)
    assert (f.kind, f.rank, f.cause) == ("straggler", 1, "compute")
    assert "estimated from the lag" in f.evidence[1]
