"""Background sampler for GPU health counters via NVML.

Runs in a daemon thread and never touches the CUDA stream, so it adds no
synchronization to training. Every counter is read independently; ones a
GPU or driver does not expose are logged as null instead of failing.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any, Callable

import torch

# Bit flags from nvml.h (nvmlClocksEventReasons). Hard-coded because the
# pynvml constant names changed between releases.
THROTTLE_REASONS = {
    0x1: "gpu_idle",
    0x2: "app_clock_setting",
    0x4: "sw_power_cap",
    0x8: "hw_slowdown",
    0x10: "sync_boost",
    0x20: "sw_thermal",
    0x40: "hw_thermal",
    0x80: "hw_power_brake",
    0x100: "display_clock",
}


def nvml_available() -> bool:
    try:
        import pynvml

        pynvml.nvmlInit()
        return True
    except Exception:
        return False


def decode_throttle(mask: int) -> list[str]:
    return [name for bit, name in THROTTLE_REASONS.items() if mask & bit]


class GpuSampler:
    def __init__(
        self,
        device_index: int,
        interval: float,
        sink: Callable[[dict[str, Any]], None],
        rank: int,
    ):
        import pynvml

        self._nvml = pynvml
        pynvml.nvmlInit()
        self._handle = _nvml_handle(pynvml, device_index)
        self._interval = interval
        self._sink = sink
        self._rank = rank
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="gpuscope-nvml", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)

    def _run(self) -> None:
        while not self._stop.is_set():
            self._sink(self.sample())
            self._stop.wait(self._interval)

    def sample(self) -> dict[str, Any]:
        nv, h = self._nvml, self._handle
        util = _try(lambda: nv.nvmlDeviceGetUtilizationRates(h))
        mem = _try(lambda: nv.nvmlDeviceGetMemoryInfo(h))
        power_mw = _try(lambda: nv.nvmlDeviceGetPowerUsage(h))
        throttle_fn = getattr(nv, "nvmlDeviceGetCurrentClocksEventReasons", None) or getattr(
            nv, "nvmlDeviceGetCurrentClocksThrottleReasons"
        )
        throttle = _try(lambda: throttle_fn(h))
        return {
            "type": "gpu",
            "rank": self._rank,
            "ts": round(time.time(), 6),
            "util": util.gpu if util else None,
            "mem_util": util.memory if util else None,
            "mem_used_mb": round(mem.used / 2**20, 1) if mem else None,
            "power_w": round(power_mw / 1000, 1) if power_mw is not None else None,
            "temp_c": _try(lambda: nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU)),
            "sm_clock_mhz": _try(lambda: nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM)),
            "throttle": decode_throttle(throttle) if throttle is not None else None,
        }


def _nvml_handle(nv, device_index: int):
    """Map a CUDA device index to an NVML handle.

    The two can disagree when CUDA_VISIBLE_DEVICES reorders or hides GPUs,
    so match on the device UUID first and fall back to index arithmetic.
    """
    uuid = getattr(torch.cuda.get_device_properties(device_index), "uuid", None)
    if uuid is not None:
        for candidate in (str(uuid), f"GPU-{uuid}"):
            handle = _try(lambda: nv.nvmlDeviceGetHandleByUUID(candidate))
            if handle is not None:
                return handle
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    ids = [v.strip() for v in visible.split(",") if v.strip()]
    if device_index < len(ids) and ids[device_index].isdigit():
        return nv.nvmlDeviceGetHandleByIndex(int(ids[device_index]))
    return nv.nvmlDeviceGetHandleByIndex(device_index)


def _try(fn):
    try:
        return fn()
    except Exception:
        return None
