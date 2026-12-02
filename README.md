# GPUScope

Telemetry and fault diagnosis for PyTorch distributed (DDP) training.

> **Status: early development.** Telemetry, fault injection, recovery and
> automated diagnosis work and are tested on CPU (gloo, 2-8 ranks).
> Telemetry is validated on 2x T4 (NCCL, NVML); diagnosis on GPUs is next.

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

## Diagnosis

`gpuscope diagnose <log_dir>` reads only the telemetry and reports what went
wrong, on which rank, and why (`--json` for machine-readable output):

```
[CRITICAL] rank 1 died abruptly  (step 25, attempt 0)
    cause: killed
    - rank 1 left no exit record (SIGKILL, OOM kill, or segfault); last seen after logging step 23
    - peers were waiting for it in the all-reduce of step 25
    - rank 0: stopped by SIGTERM in backward at step 25
    - recovered: restarted after 1.4 s, training again after 1.4 s, resumed from step 20 (5 steps redone)

[WARNING ] rank 2 is a straggler  (steps 15-44)
    cause: data (data loading)
    - rank 2 reaches the gradient all-reduce 6.7 ms/step after the earliest rank
    - peers wait in all-reduce for it, slowing every step by 19% (16.9 ms/step vs ~14.3 ms healthy)
    - its data phase takes 6.6 ms/step vs 0.3 ms on peers (94% of the lag)
```

| Finding | How it is detected |
|---|---|
| **straggler** | Ranks that arrive early at the gradient all-reduce wait inside it, which lands in their `backward` phase. *Lateness* = max backward across ranks minus a rank's own backward, smoothed over 5 steps; a rank whose lateness exceeds 10% of the step is a straggler. The phase holding its extra time names the cause (data, compute, host). |
| **input_bound** | Every rank spends >20% of the step waiting for data: a pipeline problem rather than one bad rank. |
| **crash** | Each rank leaves an exit record (exception, or SIGTERM from torchrun with the step and phase it was in) unless it was killed outright. A non-communication exception, or a rank that left *no* record while its peers did, is the culprit. |
| **hang** | Everyone was stopped, but one rank was stuck *outside* the all-reduce (its peers were blocked inside it). Heartbeats record where each rank is once a second, even when stuck. |
| **throttling** | Thermal/hardware slowdown reasons from NVML, or an SM clock >10% below peers. Power capping alone is reported as informational, since power-limited GPUs like the T4 sit at their cap under any load. |
| **underutilized** | Mean GPU utilization <60%, attributed to waiting for a straggler, data starvation, or too little work per step. |

### Accuracy (CPU, 40 randomized runs)

`make campaign` runs randomized faults on 2-4 CPU ranks and scores the
diagnosis against `ground_truth.jsonl`:

| fault | injected | detected | right cause | median onset error |
|---|---|---|---|---|
| crash (SIGKILL) | 2 | 2 | 2/2 | - |
| crash (exception) | 3 | 3 | 3/3 | - |
| hang | 1 | 1 | 1/1 | - |
| straggler (compute) | 10 | 10 | 10/10 | 0 steps |
| straggler (data) | 16 | 15 | 15/15 | 0 steps |

0 false positives across all 40 runs (8 of them fault-free). The one miss
was a 0.5 ms delay on an ~8 ms step (~6%), under the 10% threshold. Median
recovery: restart 1.9 s after the failure; hangs surface 4.0 s after the
stall (the configured collective timeout). These are CPU results with small
samples for crashes and hangs; GPU results are pending.

### Known limits

- A rank slowed **only** in backward compute is invisible to phase timing:
  its peers' all-reduce wait also lands in backward, so all ranks record the
  same backward time. A genuinely slow GPU also slows forward, which is
  caught (and the throttling detector flags its clock), but timing each
  all-reduce bucket would close the gap.
- Stragglers below ~10% slowdown are deliberately not reported, and episodes
  near the threshold can be reported in pieces.
- A killed rank's final step record is lost (records are written one step
  late so metrics logged after `optimizer.step()` attach to the right step).

## Quickstart (CPU, no GPU needed)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
make test
make demo NPROC=4          # 4-rank DDP on CPU, then prints a summary
make demo-crash NPROC=2    # crash a rank, recover from checkpoint
make campaign              # 40 randomized faults, then accuracy tables
```

## On GPUs (e.g. Kaggle T4 x2)

```bash
pip install -e ".[gpu]"
torchrun --standalone --nproc_per_node=2 examples/train_gpt.py --model small --amp
gpuscope summarize runs/demo
gpuscope diagnose runs/demo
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
    lifecycle.py    heartbeats and exit records (exception / SIGTERM)
  faults/           opt-in crash / hang / straggler injection + ground truth
  recovery/         atomic checkpointing and resume
  diagnose/         stragglers, input-bound, GPU health, crash/hang analysis
  logs.py           log loader
  cli.py            gpuscope summarize / diagnose
examples/           small GPT + synthetic data + DDP training script
experiments/        fault campaign runner and scorer
tests/              unit, synthetic-log, multi-process and end-to-end tests
```

## Roadmap

1. ~~Per-rank telemetry~~
2. ~~Fault injection (crash, hang, straggler) and checkpoint-based recovery~~
3. ~~`gpuscope diagnose`: straggler / throttling / underutilization / crash / hang detection with root-cause attribution~~
4. HTML report
5. Experiments on 2x T4: scaling, AllReduce bandwidth, detector accuracy, checkpoint interval vs. Young/Daly
