# GPUScope

Telemetry and fault diagnosis for PyTorch distributed (DDP) training.

> **Status: early development.** Per-rank telemetry, fault injection and
> checkpoint recovery work and are tested on CPU (gloo, 2-4 ranks).
> Telemetry is validated on 2x T4 (NCCL, NVML). Automated diagnosis is next.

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

## Fault injection and recovery

Faults are opt-in and set through an environment variable (or the `faults=`
argument to `attach`), so the training script needs no changes:

```bash
GPUSCOPE_FAULT="crash:rank=1:step=30"                         # SIGKILL, like an OOM kill
GPUSCOPE_FAULT="crash:rank=1:step=30:mode=exception"          # uncaught Python error
GPUSCOPE_FAULT="hang:rank=1:step=30"                          # alive but stuck
GPUSCOPE_FAULT="straggler:rank=1:step=10:delay=0.05"          # slow data loading
GPUSCOPE_FAULT="straggler:rank=1:step=10:until=50:delay=0.05:where=compute"  # slow device
```

Faults fire only on the first launch by default (`attempt=0`), so a restarted
job does not crash again at the same step. What was injected is written to
`ground_truth.jsonl`, never to the rank logs, so diagnosis sees only what a
real failure leaves behind.

Recovery uses three pieces:

```python
gpuscope.init_distributed("nccl", timeout=timedelta(seconds=60))  # stuck collectives error out
scope = gpuscope.attach(model, optimizer, log_dir="runs/exp1")
ckpt = gpuscope.Checkpointer("runs/exp1/ckpt", every=50, scope=scope,
                             model=model, optimizer=optimizer)
step = ckpt.load()            # 0 on a fresh start
scope.resume_from(step)
...
ckpt.maybe_save(step)         # rank 0 writes; atomic rename, keeps the last 2
```

plus `torchrun --max-restarts=N` to relaunch failed jobs. `make demo-crash`
kills rank 1 at step 35 and prints the recovery:

```
attempts (rank 0)
  #0  steps 0-33       started +0.0s
  #1  steps 30-59      started +1.7s  resumed from step 30 (load 7 ms)
checkpoints: 6 saved, median 11 ms, 1.4 MB each
```

`init_distributed` is a thin wrapper over `dist.init_process_group` that
namespaces the rendezvous store by restart count. Under torchrun the workers'
store outlives restarts, and without this a relaunched rank intermittently
read the dead attempt's connection keys and stalled until its timeout
(several times across a few dozen local runs; 0 of 15 with the fix).

## Quickstart (CPU, no GPU needed)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
make test
make demo NPROC=4          # 4-rank DDP on CPU, then prints a summary
make demo-crash NPROC=2    # crash a rank, recover from checkpoint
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
  dist.py           rank info, restart-safe init_distributed()
  telemetry/
    clock.py        marker-based phase timing (wall + CUDA events)
    nvml.py         background GPU counter sampler
    writer.py       crash-safe JSONL writer
  faults/           opt-in crash / hang / straggler injection + ground truth
  recovery/         atomic checkpointing and resume
  logs.py           log loader
  cli.py            gpuscope summarize
examples/           small GPT + synthetic data + DDP training script
tests/              unit tests and multi-process gloo tests
```

## Roadmap

1. ~~Per-rank telemetry~~
2. ~~Fault injection (crash, hang, straggler) and checkpoint-based recovery~~
3. `gpuscope diagnose`: straggler / throttling / underutilization detection with root-cause attribution
4. HTML report
5. Experiments on 2x T4: scaling, AllReduce bandwidth, detector accuracy, checkpoint interval vs. Young/Daly
