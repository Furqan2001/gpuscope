"""All-reduce bandwidth between local GPUs, per NCCL transport.

    python experiments/allreduce_bench.py --out runs/allreduce                  # every local GPU
    python experiments/allreduce_bench.py --device cpu --nproc 2 --out runs/allreduce_cpu   # gloo smoke test

For each transport setting the script launches itself under torchrun, and
rank 0 times ``all_reduce`` over message sizes from 4 KB up. NCCL chooses a
transport on its own (P2P when the GPUs can read each other's memory, else
shared host memory, else the network stack); the environment variables below
only rule options out. So the transport actually used is read back from
NCCL's log, never assumed from the setting's name.

Bandwidth follows nccl-tests: algbw = bytes / time, and busbw = algbw *
2(n-1)/n, the rate each link must carry in a ring all-reduce (for two GPUs
the two are equal). Time is the slowest rank's mean over a timed loop.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from statistics import median

TRANSPORTS = {
    "default": {},
    "p2p": {"NCCL_SHM_DISABLE": "1", "NCCL_P2P_LEVEL": "SYS"},  # P2P across any PCIe path, if the GPUs allow it
    "shm": {"NCCL_P2P_DISABLE": "1"},  # through host shared memory
    "socket": {"NCCL_P2P_DISABLE": "1", "NCCL_SHM_DISABLE": "1"},  # through the network stack, as between nodes
}
DDP_BUCKET = 25 * 2**20  # DDP's default gradient bucket size


def worker(args: argparse.Namespace) -> None:
    import torch
    import torch.distributed as dist

    cuda = args.device == "cuda"
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    if cuda:
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
        dist.init_process_group("nccl", device_id=device)
    else:
        device = torch.device("cpu")
        dist.init_process_group("gloo")

    def sync():
        if cuda:
            torch.cuda.synchronize()

    def timed(x: torch.Tensor, iters: int) -> float:
        dist.barrier()
        sync()
        start = time.perf_counter()
        for _ in range(iters):
            dist.all_reduce(x)
        sync()
        return (time.perf_counter() - start) / iters

    rows = []
    size = args.min_bytes
    while size <= args.max_bytes:
        x = torch.ones(size // 4, device=device)
        # Enough repetitions that launch overhead and timer resolution wash out.
        iters = max(5, min(200, int(args.target_bytes / size)))
        for _ in range(5):
            dist.all_reduce(x)
        trials = [timed(x, iters) for _ in range(args.trials)]
        slowest = torch.tensor([median(trials)], dtype=torch.float64, device=device)
        dist.all_reduce(slowest, op=dist.ReduceOp.MAX)
        seconds = slowest.item()
        algbw = size / seconds / 1e9
        rows.append({
            "bytes": size, "time_us": round(seconds * 1e6, 2),
            "algbw_gbs": round(algbw, 3), "busbw_gbs": round(algbw * 2 * (world - 1) / world, 3),
        })
        size *= 2
    if rank == 0:
        info = {"world": world, "device": args.device, "rows": rows}
        if cuda:
            info["gpu"] = torch.cuda.get_device_name(device)
            info["peer_access"] = all(
                torch.cuda.can_device_access_peer(a, b)
                for a in range(world) for b in range(world) if a != b
            )
            info["torch"] = torch.__version__
            info["nccl"] = ".".join(map(str, torch.cuda.nccl.version()))
        Path(args.result).write_text(json.dumps(info, indent=2))
    dist.destroy_process_group()


def transports_used(log: str) -> list[str]:
    """NCCL's per-channel connection lines read e.g. "0[0] -> 1[1] via P2P/IPC"."""
    return sorted(set(re.findall(r"\] via (\S+)", log)))


def launch(args: argparse.Namespace) -> None:
    from launch import torchrun

    nproc = args.nproc
    if nproc is None:
        import torch

        nproc = torch.cuda.device_count() if args.device == "cuda" else 2
    out = Path(args.out)
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    if args.device == "cuda" and shutil.which("nvidia-smi"):
        topo = subprocess.run(["nvidia-smi", "topo", "-m"], capture_output=True, text=True).stdout
        (out / "topology.txt").write_text(topo)
        print(topo)
    names = args.transports if args.device == "cuda" else ["default"]  # gloo has one transport
    results = {}
    for name in names:
        result = out / f"{name}.json"
        env = {**TRANSPORTS[name], "NCCL_DEBUG": "INFO"}
        passthrough = ["--device", args.device, "--result", result, "--min-bytes", args.min_bytes,
                       "--max-bytes", args.max_bytes, "--target-bytes", args.target_bytes, "--trials", args.trials]
        job = torchrun([__file__, "--worker", *passthrough], nproc, env=env, timeout=1800)
        log = job.stdout + job.stderr
        (out / f"{name}.log").write_text(log)
        if job.returncode != 0 or not result.exists():
            print(f"{name}: failed (exit {job.returncode}); see {out / f'{name}.log'}\n{job.stderr[-2000:]}")
            continue
        data = json.loads(result.read_text())
        data.update(setting=TRANSPORTS[name], transport=transports_used(log))
        result.write_text(json.dumps(data, indent=2))
        results[name] = data
        print(f"{name}: {job.seconds}s, transport {', '.join(data['transport']) or 'n/a'}", flush=True)
    print()
    print(summarize(results))


def summarize(results: dict[str, dict]) -> str:
    if not results:
        return "no results"
    names = list(results)
    first = results[names[0]]
    lines = [f"world={first['world']}  {first.get('gpu', first['device'])}"
             + (f"  peer access: {first['peer_access']}  NCCL {first['nccl']}" if "nccl" in first else "")]
    lines.append("")
    lines.append("| size | " + " | ".join(f"{n} busbw (GB/s)" for n in names) + " |")
    lines.append("|---|" + "---|" * len(names))
    for i, row in enumerate(first["rows"]):
        cells = [f"{results[n]['rows'][i]['busbw_gbs']:.2f} ({results[n]['rows'][i]['time_us']:.0f} us)" for n in names]
        lines.append(f"| {_size(row['bytes'])} | " + " | ".join(cells) + " |")
    lines.append("")
    for n in names:
        rows = results[n]["rows"]
        peak = max(rows, key=lambda r: r["busbw_gbs"])
        bucket = min(rows, key=lambda r: abs(r["bytes"] - DDP_BUCKET))
        lines.append(
            f"{n}: transport {', '.join(results[n].get('transport') or ['n/a'])}; peak {peak['busbw_gbs']:.2f} GB/s"
            f" at {_size(peak['bytes'])}; {_size(bucket['bytes'])} (~DDP bucket) takes {bucket['time_us'] / 1000:.2f} ms;"
            f" smallest message {rows[0]['time_us']:.0f} us"
        )
    return "\n".join(lines)


def _size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:g} {unit}"
        n /= 1024
    return f"{n:g} TB"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--nproc", type=int, help="ranks (default: every GPU; 2 on CPU)")
    p.add_argument("--out", default="runs/allreduce")
    p.add_argument("--transports", nargs="+", choices=sorted(TRANSPORTS), default=list(TRANSPORTS))
    p.add_argument("--min-bytes", type=int, default=4 * 2**10)
    p.add_argument("--max-bytes", type=int, help="default: 256 MB on CUDA, 16 MB on CPU")
    p.add_argument("--target-bytes", type=int, default=2 * 2**30, help="bytes moved per timed loop")
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--result", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.max_bytes is None:
        args.max_bytes = 256 * 2**20 if args.device == "cuda" else 16 * 2**20
    worker(args) if args.worker else launch(args)


if __name__ == "__main__":
    main()
