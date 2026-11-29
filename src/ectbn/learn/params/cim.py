"""
Conditional intensity matrices estimated as in a continuous-time Bayesian
network.

For each component ``c``, each configuration ``u`` of its parents' current
states, and each pair of states ``k != l``, the maximum-likelihood estimate is
the count of ``k -> l`` transitions while the parents were in ``u``, divided by
the time ``c`` spent in ``k`` while the parents were in ``u``. Each
configuration gets its own unrestricted matrix (no log-additive structure and
no enriched state), which is the standard CTBN parameter estimate.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np


def estimate_cims(network, trajectories: List) -> Tuple[dict, dict, dict]:
    """
    Unrestricted CIM estimates from trajectories, given the graph.

    Parameters
    ----------
    network : ectbn.Network
        Provides the components, their state counts, and the parents of each
        component (couplings are ignored).
    trajectories : list of ectbn.Trajectory
        Observed or simulated trajectories over the whole network; each is
        used over ``[0, T_max]``.

    Returns
    -------
    cims : dict of str to dict of tuple to numpy.ndarray
        ``cims[c][u]``: estimated intensity matrix of ``c`` for parent states
        ``u`` (ordered as ``network.parents[c]``), for every configuration that
        was observed. Rows of states never visited under ``u`` are NaN; the
        diagonal makes the other rows sum to zero.
    counts : dict of str to dict of (tuple, int, int) to int
        ``counts[c][(u, k, l)]``: number of ``k -> l`` transitions of ``c``.
    exposures : dict of str to dict of (tuple, int) to float
        ``exposures[c][(u, k)]``: time ``c`` spent in ``k``.

    Notes
    -----
    If every trajectory is a :class:`~ectbn.simulate.trajectory.CompactTrajectory`
    and the compiled backend (``ectbn-fast``) is installed, the counts and
    exposures are computed by it (counts identical, exposures equal to
    rounding).
    """
    from ectbn import _fast

    comp_ids = list(network.components)
    counts: Dict[str, Dict[tuple, int]] = {c: defaultdict(int) for c in comp_ids}
    exposures: Dict[str, Dict[tuple, float]] = {c: defaultdict(float) for c in comp_ids}

    if _fast.use_compiled_stats(trajectories):
        exp_rows, count_rows = _fast.replay_stats(network, trajectories, _fast.MODE_STATES)
        for slot, key, value in exp_rows:
            exposures[comp_ids[slot]][(key[1:], key[0])] = value
        for slot, key, value in count_rows:
            counts[comp_ids[slot]][(key[2:], key[0], key[1])] = value
        trajectories = []

    for traj in trajectories:
        events = traj.events
        for i, event in enumerate(events):
            t_next = events[i + 1].time if i + 1 < len(events) else traj.T_max
            dt = t_next - event.time
            state = event.states
            for c in comp_ids:
                u = tuple(state[p] for p in network.parents[c])
                exposures[c][(u, state[c])] += dt
            if i + 1 < len(events) and events[i + 1].component is not None:
                nxt = events[i + 1]
                c = nxt.component
                u = tuple(state[p] for p in network.parents[c])
                counts[c][(u, nxt.from_state, nxt.to_state)] += 1

    cims: Dict[str, Dict[tuple, np.ndarray]] = {}
    for c in comp_ids:
        m = network.components[c].n_states
        cims[c] = {}
        for u in sorted({u for (u, _k) in exposures[c]}):
            M = np.full((m, m), np.nan)
            for k in range(m):
                T = exposures[c].get((u, k), 0.0)
                if T <= 0.0:
                    continue
                for l in range(m):
                    if l != k:
                        M[k, l] = counts[c].get((u, k, l), 0) / T
                M[k, k] = -np.nansum(np.delete(M[k], k))
            cims[c][u] = M
    return cims, {c: dict(v) for c, v in counts.items()}, {c: dict(v) for c, v in exposures.items()}
