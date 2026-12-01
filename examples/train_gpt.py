"""Train a small GPT with DDP and GPUScope telemetry.

    # CPU, 4 ranks (gloo) - for local development
    torchrun --standalone --nproc_per_node=4 examples/train_gpt.py --model tiny

    # 2 GPUs (nccl) - e.g. Kaggle T4 x2
    torchrun --standalone --nproc_per_node=2 examples/train_gpt.py --model small --amp

    gpuscope summarize runs/demo
"""

from __future__ import annotations

import argparse
import os
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

import gpuscope
from data import ArithmeticSequences
from model import GPT, PRESETS


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=PRESETS, default="tiny")
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=16, help="per rank")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--amp", action="store_true", help="fp16 autocast (CUDA only)")
    p.add_argument("--log-dir", default="runs/demo")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def setup(device_arg: str) -> tuple[torch.device, bool]:
    use_cuda = torch.cuda.is_available() if device_arg == "auto" else device_arg == "cuda"
    distributed = "WORLD_SIZE" in os.environ
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if use_cuda:
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
        # Keep CPU ranks from oversubscribing cores against each other.
        world = int(os.environ.get("WORLD_SIZE", 1))
        torch.set_num_threads(max(1, (os.cpu_count() or 1) // world))
    if distributed:
        dist.init_process_group(backend="nccl" if use_cuda else "gloo", device_id=device if use_cuda else None)
    return device, distributed


def main() -> None:
    args = parse_args()
    device, distributed = setup(args.device)
    rank = dist.get_rank() if distributed else 0
    world = dist.get_world_size() if distributed else 1
    torch.manual_seed(args.seed)  # identical initial weights on every rank

    cfg = PRESETS[args.model]
    model = GPT(cfg).to(device)
    if rank == 0:
        print(f"model={args.model} params={model.num_params() / 1e6:.1f}M world={world} device={device.type}")
    if distributed:
        model = DDP(model, device_ids=[device.index] if device.type == "cuda" else None)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    use_amp = args.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    dataset = ArithmeticSequences(
        num_samples=args.steps * args.batch_size * world, seq_len=cfg.block_size,
        vocab_size=cfg.vocab_size, seed=args.seed,
    )
    sampler = DistributedSampler(dataset, shuffle=True, seed=args.seed) if distributed else None
    loader = DataLoader(
        dataset, batch_size=args.batch_size, sampler=sampler, shuffle=sampler is None,
        num_workers=args.num_workers, pin_memory=device.type == "cuda", drop_last=True,
    )

    scope = gpuscope.attach(model, optimizer, log_dir=args.log_dir)
    step, epoch, t0 = 0, 0, time.perf_counter()
    while step < args.steps:
        if sampler is not None:
            sampler.set_epoch(epoch)
        for x, y in scope.track(loader):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                _, loss = model(x, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scope.log(loss=loss.detach())

            step += 1
            if rank == 0 and (step % args.log_every == 0 or step == args.steps):
                rate = step / (time.perf_counter() - t0)
                print(f"step {step:>5}/{args.steps}  loss {loss.item():.4f}  {rate:.1f} steps/s")
            if step >= args.steps:
                break
        epoch += 1

    scope.close()
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
