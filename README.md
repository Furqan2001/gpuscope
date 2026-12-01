# GPUScope

Telemetry and fault diagnosis for PyTorch distributed (DDP) training.

> **Status: early development.** Per-rank telemetry works and is tested on
> CPU (gloo, 2-8 ranks). The GPU path (NCCL, NVML) is written but not yet
> validated on hardware. Fault injection, recovery and diagnosis are next.

## What it records

Attach it to an existing training loop:

```python
import gpuscope

scope = gpuscope.attach(model, optimizer, log_dir="runs/exp1")
for x, y in scope.track(loader):      # the only change to the loop
    loss = model(x, y)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    scope.log(loss=loss.detach())     # optional extra metrics
scope.close()
```

Each rank writes `runs/exp1/rank<N>.jsonl` with:

- **Per-step phase timing**: `data`, `prep`, `forward`, `backward`,
  `optimizer`, `other`. Boundaries come from model and optimizer hooks, so
  the training code is not modified. On CUDA, each phase is measured both on
  the CPU (`wall`) and on the GPU stream (`gpu`) using CUDA events resolved
  lazily, so timing adds no device synchronization.
- **GPU counters** (CUDA + `nvidia-ml-py`): utilization, memory, power,
  temperature, SM clock, and clock throttle reasons, sampled in a background
  thread.
- **Run metadata**: rank, local rank, world size, hostname, and torchrun
  restart count, so a relaunched job appends a new segment to the same log.

In DDP, time a rank spends waiting at gradient all-reduce lands in its
`backward` phase. A slow rank therefore shows up as inflated `backward` on
every *other* rank (see `tests/test_ddp_gloo.py`).

## Quickstart (CPU, no GPU needed)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
make test
make demo NPROC=4          # 4-rank DDP on CPU, then prints a summary
```

## On GPUs (e.g. Kaggle T4 x2)

```bash
pip install -e ".[gpu]"
torchrun --standalone --nproc_per_node=2 examples/train_gpt.py --model small --amp
gpuscope summarize runs/demo
```

## Layout

```
gpuscope/
  scope.py          attach() / Scope: hooks, data tracking, lifecycle
  telemetry/
    clock.py        marker-based phase timing (wall + CUDA events)
    nvml.py         background GPU counter sampler
    writer.py       crash-safe JSONL writer
  logs.py           log loader
  cli.py            gpuscope summarize
examples/           small GPT + synthetic data + DDP training script
tests/              unit tests and multi-process gloo tests
```

## Roadmap

1. ~~Per-rank telemetry~~
2. Fault injection (crash, straggler, desync) and checkpoint-based recovery
3. `gpuscope diagnose`: straggler / throttling / underutilization detection with root-cause attribution
4. HTML report
5. Experiments on 2x T4: scaling, AllReduce bandwidth, detector accuracy, checkpoint interval vs. Young/Daly
