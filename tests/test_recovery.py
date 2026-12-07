"""End-to-end: inject a fault into the example under torchrun and check the
job recovers from its checkpoint. Each test launches a real multi-process job."""

import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from gpuscope.diagnose import diagnose
from gpuscope.logs import load_run

ROOT = Path(__file__).resolve().parents[1]
TORCHRUN = [sys.executable, "-m", "torch.distributed.run"]  # the torchrun script may not sit next to python


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _run_example(log_dir, fault, *args, nproc=2, max_restarts=2, timeout=120):
    env = {**os.environ, "GPUSCOPE_FAULT": fault}
    if sys.platform == "darwin":
        env["GLOO_SOCKET_IFNAME"] = "lo0"
    cmd = [
        *TORCHRUN, "--nnodes=1", f"--nproc_per_node={nproc}", f"--max-restarts={max_restarts}",
        # c10d rendezvous gives each restart a fresh store; static rendezvous
        # (--master_addr) reuses one, and restarted ranks can read the dead
        # attempt's addresses and hang.
        "--rdzv-backend=c10d", f"--rdzv-endpoint=127.0.0.1:{_free_port()}", "--local-addr=127.0.0.1",
        str(ROOT / "examples" / "train_gpt.py"), "--device", "cpu", "--log-dir", str(log_dir), *args,
    ]
    return subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)


def _ground_truth(log_dir):
    return [json.loads(l) for l in (log_dir / "ground_truth.jsonl").read_text().splitlines()]


def _attempt_steps(log, attempt):
    return [s["step"] for s in log.steps if s["attempt"] == attempt]


@pytest.mark.parametrize("mode", ["kill", "exception"])
def test_crashed_rank_job_restarts_and_resumes_from_checkpoint(tmp_path, mode):
    result = _run_example(tmp_path, f"crash:rank=1:step=13:mode={mode}", "--steps", "24", "--ckpt-every", "5")
    assert result.returncode == 0, result.stderr[-2000:]

    (truth,) = _ground_truth(tmp_path)
    assert (truth["fault"], truth["rank"], truth["onset_step"]) == ("crash", 1, 13)

    for log in load_run(tmp_path).values():
        assert [m["restart_count"] for m in log.meta] == [0, 1]
        resume = next(e for e in log.events if e["event"] == "resume")
        assert resume["step"] == 10  # last checkpoint before the crash
        assert _attempt_steps(log, 1) == list(range(10, 24))

    (finding,) = diagnose(tmp_path)
    assert (finding.kind, finding.rank, finding.attempt) == ("crash", 1, 0)
    assert finding.cause == ("killed" if mode == "kill" else "exception")
    assert finding.metrics["resumed_from_step"] == 10


def test_hung_rank_times_out_instead_of_blocking_forever(tmp_path):
    result = _run_example(
        tmp_path, "hang:rank=1:step=8", "--steps", "16", "--ckpt-every", "4", "--timeout", "3",
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert "Timed out" in result.stderr
    log = load_run(tmp_path)[0]
    assert [m["restart_count"] for m in log.meta] == [0, 1]
    assert _attempt_steps(log, 1) == list(range(8, 16))

    (finding,) = diagnose(tmp_path)
    assert (finding.kind, finding.rank, finding.cause) == ("hang", 1, "stuck in data")
    assert 2.5 < finding.metrics["detection_s"] < 6  # ~ the 3 s collective timeout


def test_job_fails_once_restarts_are_exhausted(tmp_path):
    # attempt=0 and attempt=1 both crash, but only one restart is allowed.
    result = _run_example(
        tmp_path, "crash:rank=0:step=3;crash:rank=0:step=3:attempt=1",
        "--steps", "10", max_restarts=1,
    )
    assert result.returncode != 0
    assert len(_ground_truth(tmp_path)) == 2
