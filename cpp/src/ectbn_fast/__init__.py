"""
Optional compiled backend for ectbn.

This package only provides array-level kernels; use it through ectbn
(``simulate_gillespie(..., backend="cpp")``), which converts networks and
trajectories.
"""
from ectbn_fast._core import API_VERSION, Net, replay_stats, simulate, simulate_many

__version__ = "0.1.0.dev0"
__all__ = ["API_VERSION", "Net", "replay_stats", "simulate", "simulate_many", "__version__"]
