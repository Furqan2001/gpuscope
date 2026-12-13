# GPUScope

Telemetry and fault diagnosis for PyTorch distributed (DDP) training.

> **Status: early development.** Telemetry, fault injection, recovery and
> automated diagnosis are tested on CPU (gloo, 2-8 ranks) and validated on a
> single node with 2x T4 over PCIe (NCCL, NVML; Kaggle).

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
gives every restart attempt a fresh key-value store. Under torchrun the
workers bootstrap through the launcher's store, which outlives restarts, and
keys left by a failed attempt leak into the next one:

- **gloo**: a relaunched rank intermittently read the dead attempt's
  connection keys and stalled until its timeout.
- **NCCL**: on a collective timeout, NCCL writes a "dump debug info" signal
  to the store, deliberately bypassing key prefixes. The restarted attempt
  read the stale signal, trained to completion, then blocked at shutdown for
  ~8 minutes until NCCL's heartbeat monitor killed it (hang runs on 2x T4:
  573 s each before the fix, ~100 s after).

## Diagnosis

`gpuscope diagnose <log_dir>` reads only the telemetry and reports what went
wrong, on which rank, and why (`--json` for machine-readable output):

```
[CRITICAL] rank 1 hung  (step 50, attempt 0)
    cause: stuck in data
    - rank 1 made no progress for 80.3 s in data at step 50
    - rank(s) 0 were blocked in the all-reduce waiting for it
    - peers gave up 80.1 s after the stall
    - recovered: restarted after 4.3 s, training again after 4.9 s, resumed from step 40 (10 steps redone)

[WARNING ] rank 0 is a straggler  (steps 42-59)
    cause: compute (forward compute)
    - rank 0 reaches the gradient all-reduce 12.0 ms/step after the earliest rank
    - peers wait in all-reduce for it, slowing every step by 11% (estimated from the lag: no balanced steps to compare against)
    - its forward phase takes 33.4 ms/step vs 21.4 ms on peers (100% of the lag)
    - its GPU is throttled: SM clock 735 MHz vs 900 MHz on peers (18% lower)
```

Both are real diagnoses from 2x T4. The hang was injected. The straggler was
not: that GPU ran at 82 °C vs 73 °C for its peer and, under the same 70 W
power cap, clocked 18% lower.

| Finding | How it is detected |
|---|---|
| **straggler** | Ranks that arrive early at the gradient all-reduce wait inside it, which lands in their `backward` phase. *Lateness* = max backward across ranks minus a rank's own backward, smoothed over 5 steps; a rank whose lateness exceeds 10% of the step is a straggler (and stays one until it drops below 5%). The phase holding its extra time names the cause (data, compute, host). Checkpoint-save steps are skipped. |
| **input_bound** | Every rank spends >20% of the step waiting for data: a pipeline problem rather than one bad rank. |
| **crash** | Each rank leaves an exit record (exception, or SIGTERM from torchrun with the step and phase it was in) unless it was killed outright. A non-communication exception, or a rank that left *no* record while its peers did, is the culprit. |
| **hang** | Everyone was stopped, but one rank was stuck *outside* the all-reduce (its peers were blocked inside it). Heartbeats record where each rank is once a second, even when stuck. On CUDA, positions come from the newest CUDA event the GPU has completed, since the Python loop runs steps ahead of the device. |
| **throttling** | Thermal/hardware slowdown reasons from NVML, or an SM clock >10% below peers. Power capping alone is reported as informational, since power-limited GPUs like the T4 sit at their cap under any load. |
| **underutilized** | Mean GPU utilization <60%, attributed to waiting for a straggler, data starvation, or too little work per step. |

### HTML report

`gpuscope report <log_dir>` writes `<log_dir>/report.html`: one
self-contained file (no network, no dependencies) with the findings, then
every view on a shared time axis: each rank's launch attempts and how they
exited, arrival lag at the all-reduce, step time, and GPU clock, temperature
and utilization. Findings shade the steps they cover. Drag across any chart
to zoom them all (the range is kept in the URL); every chart has a table
view, and the page follows the system light/dark setting. Past 8 ranks, only
ranks named in findings get their own color and the rest fold into one
series.

![Report for a hang on 2x T4](docs/report.png)

Above: rank 1 hangs at step 50. Rank 0 waits in the all-reduce for 80 s
until NCCL aborts it, leaving no exit record (red); torchrun stops rank 1
(gray) and relaunches both from the step-40 checkpoint.

### Accuracy

`experiments/campaign.py` runs randomized faults and `experiments/score.py`
scores the diagnosis against `ground_truth.jsonl`.

**2x T4 (NCCL, GPT ~10.8M params, ~95-120 ms/step), 30 runs:**

| fault | injected | detected | right cause | median onset error |
|---|---|---|---|---|
| crash (SIGKILL) | 6 | 6 | 6/6 | - |
| crash (exception) | 2 | 2 | 2/2 | - |
| hang | 5 | 5 | 5/5 | - |
| straggler (compute) | 10 | 10 | 10/10 | 0 steps |
| straggler (data) | 4 | 3 | 3/3 | 0 steps |

0 false positives (3 runs fault-free). Median recovery: restart 4.9 s after
the failure, training again after 5.4 s, 7 steps redone. The one miss was a
5 ms data delay injected while the *other* GPU was already ~8 ms behind from
running hot: the injected delay overlapped the natural one and added ~1% to
step time. Compute delays are nominal: the injector burns a matmul workload
calibrated at startup, which took ~1.7-1.8x as long on a hot, power-capped GPU.

Hangs surface ~80 s after the stall with a 20 s collective timeout: after
timing out, NCCL waits up to 60 s for a debug dump before tearing down
(`TORCH_NCCL_WAIT_TIMEOUT_DUMP_MILSEC`; `TORCH_NCCL_DUMP_ON_TIMEOUT=0` did
not shorten it).

**Uninjected slowdowns.** Over a ~15-minute session both T4s heat up and
lower their clocks to stay within the power cap, one more than the other
(GPU 0 in one session, GPU 1 in another). The diagnosis reported this in 17
of 30 runs. The scorer lists it separately rather than as false positives,
and only when NVML independently shows that GPU clocked >= 10% below its
peer, so the timing-based detector and the hardware counters must agree.

**CPU (gloo, 2-4 ranks, ~8 ms/step), 40 runs:**

| fault | injected | detected | right cause | median onset error |
|---|---|---|---|---|
| crash (SIGKILL) | 2 | 2 | 2/2 | - |
| crash (exception) | 3 | 3 | 3/3 | - |
| hang | 1 | 1 | 1/1 | - |
| straggler (compute) | 10 | 10 | 10/10 | 0 steps |
| straggler (data) | 16 | 15 | 15/15 | 0 steps |

0 false positives (8 runs fault-free). The miss was a 0.5 ms delay (~6% of
a step), under the 10% threshold. Restart 1.9 s; hangs surface 4.0 s after
the stall (4 s gloo timeout). Samples for crashes and hangs are small on
both platforms.

### Known limits

- A rank slowed **only** in backward compute is invisible to phase timing:
  its peers' all-reduce wait also lands in backward, so all ranks record the
  same backward time. A genuinely slow GPU also slows forward, which is
  caught (and the throttling detector flags its clock), but timing each
  all-reduce bucket would close the gap.
- Stragglers below ~10% slowdown are deliberately not reported. A slowdown
  on one rank can mask a similar one on another: DDP waits for the slowest,
  so only the larger delay costs time.
- A killed rank's final step record is lost (records are written one step
  late so metrics logged after `optimizer.step()` attach to the right step).

## Quickstart (CPU, no GPU needed)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
make test
make demo NPROC=4          # 4-rank DDP on CPU: summary, diagnosis, runs/demo/report.html
make demo-crash NPROC=2    # crash a rank, recover from checkpoint, report
make campaign              # 40 randomized faults, then accuracy tables
```

## On GPUs (e.g. Kaggle T4 x2)

```bash
pip install -e ".[gpu]"
torchrun --standalone --nproc_per_node=2 examples/train_gpt.py --model small --amp
gpuscope summarize runs/demo
gpuscope diagnose runs/demo
gpuscope report runs/demo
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
  report/           self-contained HTML report (template + data builder)
  logs.py           log loader
  cli.py            gpuscope summarize / diagnose / report
examples/           small GPT + synthetic data + DDP training script
experiments/        fault campaign runner and scorer
tests/              unit, synthetic-log, multi-process and end-to-end tests
```

## Roadmap

1. ~~Per-rank telemetry~~
2. ~~Fault injection (crash, hang, straggler) and checkpoint-based recovery~~
3. ~~`gpuscope diagnose`: straggler / throttling / underutilization / crash / hang detection with root-cause attribution~~
4. ~~HTML report~~
5. Experiments on 2x T4: scaling, AllReduce bandwidth, detector accuracy, checkpoint interval vs. Young/Daly
