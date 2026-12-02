import torch

from gpuscope import Checkpointer


def _model_and_opt(seed):
    torch.manual_seed(seed)
    model = torch.nn.Linear(4, 2)
    opt = torch.optim.Adam(model.parameters())
    model(torch.randn(3, 4)).sum().backward()
    opt.step()
    return model, opt


def test_round_trip_restores_weights_optimizer_and_step(tmp_path, monkeypatch):
    monkeypatch.setenv("RANK", "0")
    model, opt = _model_and_opt(0)
    Checkpointer(tmp_path, every=5, model=model, optimizer=opt).save(10)

    fresh, fresh_opt = _model_and_opt(1)
    step = Checkpointer(tmp_path, every=5, model=fresh, optimizer=fresh_opt).load()
    assert step == 10
    assert torch.equal(fresh.weight, model.weight)
    assert fresh_opt.state_dict()["state"][0]["exp_avg"].equal(opt.state_dict()["state"][0]["exp_avg"])


def test_maybe_save_respects_interval_and_keeps_latest(tmp_path, monkeypatch):
    monkeypatch.setenv("RANK", "0")
    model, _ = _model_and_opt(0)
    ckpt = Checkpointer(tmp_path, every=5, keep=2, model=model)
    saved = [s for s in range(1, 21) if ckpt.maybe_save(s)]
    assert saved == [5, 10, 15, 20]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["step_00000015.pt", "step_00000020.pt"]


def test_partial_save_is_ignored(tmp_path, monkeypatch):
    monkeypatch.setenv("RANK", "0")
    model, _ = _model_and_opt(0)
    ckpt = Checkpointer(tmp_path, every=5, model=model)
    ckpt.save(5)
    (tmp_path / "step_00000010.pt.tmp").write_bytes(b"truncated by a crash")
    assert ckpt.load() == 5


def test_only_rank_zero_writes(tmp_path, monkeypatch):
    monkeypatch.setenv("RANK", "1")
    model, _ = _model_and_opt(0)
    Checkpointer(tmp_path, every=1, model=model).save(1)
    assert list(tmp_path.iterdir()) == []


def test_no_checkpoint_means_start_from_zero(tmp_path):
    model, _ = _model_and_opt(0)
    assert Checkpointer(tmp_path / "missing", every=5, model=model).load() == 0
