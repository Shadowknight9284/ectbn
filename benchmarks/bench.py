"""
Benchmarks for the simulator and the exposure/count functions.

Run from the repository root::

    uv run python benchmarks/bench.py                 # Python backend
    uv run python benchmarks/bench.py --backend cpp   # C++ add-on (ectbn-fast)

Every case uses a fixed network and seed, so runs are comparable across
machines and backends. Reported times are wall-clock, best of ``--repeat``.
Trajectory memory is the memory held by one trajectory: measured with
``tracemalloc`` in a separate, untimed run for the Python backend, and the
size of its arrays for the compiled one (C++ allocations are invisible to
``tracemalloc``). Exposure/count timings are skipped for cases where the Python
version takes too long (``--max-stats-events``).
"""
from __future__ import annotations

import argparse
import inspect
import json
import platform
import time
import tracemalloc

import numpy as np

import ectbn
from ectbn import Component, Network, simulate_gillespie
from ectbn.learn.params import (
    compute_exposures_and_counts,
    compute_exposures_and_counts_by_prev_state,
    estimate_cims,
)

_SIM_ACCEPTS_BACKEND = "backend" in inspect.signature(simulate_gillespie).parameters


def random_network(n: int, seed: int = 0) -> Network:
    """``n`` two-state components; each node i > 0 has up to two earlier parents."""
    rng = np.random.default_rng(seed)
    net = Network()
    for i in range(n):
        net.add_component(Component(f"c{i}", np.array([[-0.05, 0.05], [1.0, -1.0]]), trigger_states={1}))
    for i in range(1, n):
        for p in rng.choice(i, size=min(i, 2), replace=False):
            net.add_dependency(f"c{p}", f"c{i}", np.array([[0.0, 0.8], [0.0, 0.0]]))
    return net


def enriched_pair() -> Network:
    """The README figure's network: a coupling that depends on the parent's previous state."""
    QP = np.array([[-0.7, 0.5, 0.2], [0.3, -0.45, 0.15], [1.0, 0.0, -1.0]])
    QC = np.array([[-0.1, 0.1], [1.0, -1.0]])
    theta = np.zeros((3, 3, 2, 2, 2))
    theta[0, 2, :, 0, 1] = 2.5
    theta[1, 2, :, 0, 1] = 0.3
    net = Network()
    net.add_component(Component("P", QP, trigger_states={2}))
    net.add_component(Component("C", QC, trigger_states={1}))
    net.add_dependency("P", "C", theta)
    return net


CASES = {
    "enriched_pair": (enriched_pair, 20_000.0),
    "random_5": (lambda: random_network(5), 20_000.0),
    "random_50": (lambda: random_network(50), 2_000.0),
    "random_200": (lambda: random_network(200), 2_000.0),
    "random_1000": (lambda: random_network(1000), 500.0),
}


def _simulate(net, T, backend, seed=1):
    if _SIM_ACCEPTS_BACKEND:
        return simulate_gillespie(net, T_max=T, seed=seed, backend=backend)
    if backend != "python":
        raise SystemExit("this version of ectbn has no `backend` argument")
    return simulate_gillespie(net, T_max=T, seed=seed)


def _best(fn, repeat):
    best, out = float("inf"), None
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return best, out


def run_case(name, backend, repeat, max_stats_events):
    make, T = CASES[name]
    net = make()
    sim_s, traj = _best(lambda: _simulate(net, T, backend), repeat)
    n_events = len(traj.events) - 1 if backend == "python" else traj.n_events
    row = {"case": name, "components": len(net.components), "T_max": T,
           "events": n_events, "simulate_s": sim_s, "us_per_event": 1e6 * sim_s / max(n_events, 1)}

    if backend == "python":
        tracemalloc.start()
        held = _simulate(net, T, backend)
        row["trajectory_MB"] = tracemalloc.get_traced_memory()[0] / 1e6
        tracemalloc.stop()
        del held
    else:
        # The arrays are allocated in C++, which tracemalloc does not see.
        row["trajectory_MB"] = sum(a.nbytes for a in (traj.times, traj.components, traj.from_states,
                                                       traj.to_states, traj.initial_states)) / 1e6

    if n_events <= max_stats_events:
        row["exposures_counts_s"], _ = _best(lambda: compute_exposures_and_counts(net, [traj]), repeat)
        row["estimate_cims_s"], _ = _best(lambda: estimate_cims(net, [traj]), repeat)
        src, tgt = next(iter(net.edges))
        row["by_prev_state_s"], _ = _best(
            lambda: compute_exposures_and_counts_by_prev_state(net, [traj], src, tgt), repeat)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--backend", default="python", choices=["python", "cpp"])
    ap.add_argument("--cases", nargs="*", default=list(CASES))
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--max-stats-events", type=int, default=50_000)
    ap.add_argument("--json", help="also write the results to this file")
    args = ap.parse_args()

    rows = [run_case(c, args.backend, args.repeat, args.max_stats_events) for c in args.cases]
    cols = ["case", "components", "events", "simulate_s", "us_per_event", "trajectory_MB",
            "exposures_counts_s", "estimate_cims_s", "by_prev_state_s"]
    print(f"ectbn {ectbn.__version__}, backend={args.backend}, Python {platform.python_version()}, "
          f"{platform.machine()}")
    print(" | ".join(cols))
    for r in rows:
        print(" | ".join(f"{r[c]:.4g}" if isinstance(r.get(c), float) else str(r.get(c, "-")) for c in cols))
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"backend": args.backend, "python": platform.python_version(),
                       "machine": platform.machine(), "rows": rows}, f, indent=2)


if __name__ == "__main__":
    main()
