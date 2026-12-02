import json

import pytest
import torch

from gpuscope.faults import Crash, FaultInjector, Hang, Straggler, parse


def test_parse_multiple_faults_with_typed_fields():
    faults = parse("crash:rank=1:step=30;straggler:rank=0:step=5:until=9:delay=0.25:where=compute")
    assert faults == [
        Crash(rank=1, step=30),
        Straggler(rank=0, step=5, until=9, delay=0.25, where="compute"),
    ]


def test_parse_empty_is_no_faults():
    assert parse("") == []


@pytest.mark.parametrize("spec", ["explode:rank=0:step=1", "crash:rank=0", "crash:rank=0:step=1:colour=red"])
def test_parse_rejects_bad_specs(spec):
    with pytest.raises(ValueError):
        parse(spec)


def test_injector_only_arms_faults_for_its_rank_and_attempt(tmp_path):
    faults = [Hang(rank=1, step=3), Crash(rank=0, step=3, attempt=1), Straggler(rank=0, step=1, delay=0.0)]
    injector = FaultInjector(faults, rank=0, attempt=0, device=torch.device("cpu"), log_dir=tmp_path)
    assert injector.faults == [Straggler(rank=0, step=1, delay=0.0)]


def test_straggler_window_and_ground_truth_recorded_once(tmp_path):
    fault = Straggler(rank=0, step=2, until=4, delay=0.0)
    injector = FaultInjector([fault], rank=0, attempt=0, device=torch.device("cpu"), log_dir=tmp_path)
    for step in range(6):
        injector.before_data(step)
    (record,) = [json.loads(l) for l in (tmp_path / "ground_truth.jsonl").read_text().splitlines()]
    assert record["fault"] == "straggler" and record["rank"] == 0 and record["onset_step"] == 2


def test_exception_crash_raises(tmp_path):
    injector = FaultInjector(
        [Crash(rank=0, step=1, mode="exception")], rank=0, attempt=0,
        device=torch.device("cpu"), log_dir=tmp_path,
    )
    injector.before_data(0)
    with pytest.raises(RuntimeError, match="injected crash"):
        injector.before_data(1)
