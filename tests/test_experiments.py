"""The experiment scripts' own logic (no jobs launched)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

from allreduce_bench import transports_used  # noqa: E402
from checkpoint_interval import crash_steps, daly, simulate, young  # noqa: E402


def test_each_attempt_resumes_from_the_checkpoint_before_the_last_crash():
    # Attempt 0 dies at 37 and resumes from 30; attempt 1 survives 25 more steps.
    assert crash_steps([37, 25, 8, 1000], interval=10, total=100) == [37, 55, 58]
    assert crash_steps([100], interval=10, total=100) == []  # step 100 is never run


def test_simulated_optimum_matches_young_when_checkpoints_are_cheap():
    step_s, ckpt_s, mtbf_steps = 0.1, 0.1, 400
    best = min(range(5, 60), key=lambda k: simulate(k, 2000, mtbf_steps, step_s, ckpt_s, 5.0,
                                                    trials=1500)["overhead_s"])
    predicted = young(ckpt_s, mtbf_steps * step_s) / step_s  # ~28 steps
    assert abs(best - predicted) / predicted < 0.35  # the cost curve is flat near its minimum
    assert abs(daly(ckpt_s, mtbf_steps * step_s) - young(ckpt_s, mtbf_steps * step_s)) < ckpt_s


def test_transport_read_from_nccl_log():
    log = (
        "abc:1:1 [0] NCCL INFO Channel 00/0 : 0[0] -> 1[1] via P2P/CUMEM/read\n"
        "abc:2:2 [1] NCCL INFO Channel 01/0 : 1[1] -> 0[0] via SHM/direct/direct\n"
        "abc:2:2 [1] NCCL INFO Channel 00/0 : 1[1] -> 0[0] [send] via NET/Socket/0\n"
        "NCCL INFO comm 0x1 rank 0 nranks 2 - Init COMPLETE\n"
    )
    assert transports_used(log) == ["NET/Socket/0", "P2P/CUMEM/read", "SHM/direct/direct"]
