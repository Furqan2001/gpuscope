"""GPUScope: telemetry and fault diagnosis for PyTorch distributed training."""

from . import faults
from .dist import init_distributed
from .recovery import Checkpointer
from .scope import Scope, attach

__all__ = ["Checkpointer", "Scope", "attach", "faults", "init_distributed"]
__version__ = "0.1.0"
