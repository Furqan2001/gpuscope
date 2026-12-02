"""Multi-process DDP on CPU (gloo): the same code paths that run on GPUs."""

import os
import sys
import time

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

import gpuscope
from gpuscope.faults import Straggler
from gpuscope.logs import load_run

STEPS = 12


def _worker(rank, world_size, store_path, log_dir, slow_rank, delay, faults):
    if sys.platform == "darwin":
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{store_path}", rank=rank, world_size=world_size)
    torch.manual_seed(0)
    model = DDP(torch.nn.Sequential(torch.nn.Linear(64, 256), torch.nn.ReLU(), torch.nn.Linear(256, 1)))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    def batches():
        for _ in range(STEPS):
            if rank == slow_rank:
                time.sleep(delay)  # this rank's "data loader" is slow
            yield torch.randn(32, 64), torch.randn(32, 1)

    with gpuscope.attach(model, optimizer, log_dir=log_dir, faults=faults) as scope:
        for x, y in scope.track(batches()):
            loss = torch.nn.functional.mse_loss(model(x), y)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            scope.log(loss=loss.detach())
    dist.destroy_process_group()


def _launch(tmp_path, world_size, slow_rank=-1, delay=0.0, faults=()):
    log_dir = tmp_path / "logs"
    mp.spawn(
        _worker,
        args=(world_size, str(tmp_path / "store"), str(log_dir), slow_rank, delay, list(faults)),
        nprocs=world_size,
    )
    return load_run(log_dir)


@pytest.mark.parametrize("world_size", [2, 4])
def test_every_rank_logs_every_step(tmp_path, world_size):
    run = _launch(tmp_path, world_size)
    assert sorted(run) == list(range(world_size))
    for rank, log in run.items():
        assert len(log.meta) == 1 and log.meta[0]["world_size"] == world_size
        assert [s["step"] for s in log.steps] == list(range(STEPS))
        assert all("loss" in s["extra"] for s in log.steps)


def test_slow_rank_makes_the_others_wait_in_backward(tmp_path):
    """The premise of straggler detection: the slow rank spends its time in
    "data", while healthy ranks spend the same time blocked in all-reduce,
    which shows up in their "backward" phase."""
    delay = 0.05
    run = _launch(tmp_path, world_size=3, slow_rank=1, delay=delay)

    def median_phase(rank, phase):
        values = sorted(s["wall"][phase] for s in run[rank].steps[2:])
        return values[len(values) // 2]

    assert median_phase(1, "data") > 0.8 * delay
    for healthy in (0, 2):
        assert median_phase(healthy, "data") < 0.2 * delay
        assert median_phase(healthy, "backward") > median_phase(1, "backward") + 0.5 * delay


@pytest.mark.parametrize("where, slow_phase", [("data", "data"), ("compute", "forward")])
def test_injected_straggler_shows_in_its_phase_and_as_peer_wait(tmp_path, where, slow_phase):
    delay = 0.04
    fault = Straggler(rank=2, step=3, delay=delay, where=where)
    run = _launch(tmp_path, world_size=3, faults=[fault])

    def median_phase(rank, phase):
        values = sorted(s["wall"][phase] for s in run[rank].steps[4:])
        return values[len(values) // 2]

    assert median_phase(2, slow_phase) > 0.8 * delay
    for healthy in (0, 1):
        assert median_phase(healthy, "backward") > median_phase(2, "backward") + 0.5 * delay
    # Telemetry never mentions the fault; only the ground-truth file does.
    assert all("fault" not in line for line in (tmp_path / "logs" / "rank2.jsonl").read_text().splitlines())
    assert (tmp_path / "logs" / "ground_truth.jsonl").exists()
