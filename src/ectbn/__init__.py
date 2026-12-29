"""
ectbn: coupled continuous-time Markov chains with event-triggered enriched state.

Subpackages
-----------
model         Components, networks, and the effective-rate formula.
states        Enriched-state context used by couplings.
simulate      Exact Gillespie simulation and trajectories.
inference     Exact solutions for small networks.
learn         One-call fitting of a whole network.
learn.params  Estimation of baseline rates and couplings.
learn.structure  Structure learning (planned; empty).
io            Event-log import and export.
validate      Model checks (proportional hazards, cascade delays).
viz           Plotting.
suite         YAML-driven simulation sweeps (``pip install ectbn[suite]``).
"""

from ectbn.learn.fit import FitResult, fit_event_log, fit_network
from ectbn.model.component import Component
from ectbn.model.network import Network
from ectbn.model.validators import steady_state_availability_2state, validate_generator
from ectbn.simulate.batch import run_batch
from ectbn.simulate.gillespie import simulate_gillespie
from ectbn.simulate.trajectory import Event, Trajectory

__version__ = "0.1.1"

__all__ = [
    "Component",
    "Network",
    "simulate_gillespie",
    "Trajectory",
    "Event",
    "run_batch",
    "fit_event_log",
    "fit_network",
    "FitResult",
    "validate_generator",
    "steady_state_availability_2state",
]
