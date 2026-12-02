"""Opt-in fault injection for testing failure handling ("chaos testing").

Nothing here runs unless faults are passed to ``gpuscope.attach`` or set in
the ``GPUSCOPE_FAULT`` environment variable.
"""

from .injector import GROUND_TRUTH_FILE, FaultInjector
from .spec import ENV_VAR, Crash, Fault, Hang, Straggler, from_env, parse

__all__ = [
    "Crash", "Fault", "Hang", "Straggler", "FaultInjector",
    "parse", "from_env", "ENV_VAR", "GROUND_TRUTH_FILE",
]
