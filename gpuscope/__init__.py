"""GPUScope: telemetry and fault diagnosis for PyTorch distributed training."""

from .scope import Scope, attach

__all__ = ["Scope", "attach"]
__version__ = "0.1.0"
