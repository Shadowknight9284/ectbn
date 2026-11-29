"""
Conversion of history-free networks to continuous-time Bayesian networks.

When no coupling depends on the enriched state (the parent's previous state
or the child's state at the parent's last transition), a network is a
continuous-time Bayesian network (CTBN): each component's rates depend only
on its parents' current states, and its conditional intensity matrix (CIM)
for parent configuration ``u`` is::

    CIM[k, l | u] = Q[k, l] * exp( sum over parents p of theta_p[u_p, k, l] )

These CIMs have a product (log-additive) form across parents; a general CTBN
allows any CIM per configuration. A single-parent network can represent any
CTBN CIM for that parent.
"""
from __future__ import annotations

from itertools import product
from typing import Dict, Tuple

import numpy as np


def is_history_free(network) -> bool:
    """
    Whether every coupling depends only on the parent's current state.

    Parameters
    ----------
    network : ectbn.Network
        The network.

    Returns
    -------
    bool
        ``True`` if, for every edge, ``theta[src_prev, src_curr, tgt_at_event,
        k, l]`` does not vary with ``src_prev`` or ``tgt_at_event``.
    """
    for theta in network.edges.values():
        reference = theta[0:1, :, 0:1, :, :]
        if not np.array_equal(theta, np.broadcast_to(reference, theta.shape)):
            return False
    return True


def to_cims(network) -> Dict[str, Dict[Tuple[int, ...], np.ndarray]]:
    """
    Conditional intensity matrices of a history-free, time-homogeneous network.

    Parameters
    ----------
    network : ectbn.Network
        A network whose couplings depend only on parents' current states
        (see :func:`is_history_free`) and whose components have no
        ``Q_schedule``.

    Returns
    -------
    dict of str to dict of tuple to numpy.ndarray
        ``cims[c][u]`` is component ``c``'s ``(m, m)`` intensity matrix when its
        parents (in the order of ``network.parents[c]``) are in states ``u``.
        Off-diagonal entries equal :meth:`ectbn.Network.get_effective_rate`;
        rows sum to zero. A component without parents has the single key ``()``.

    Raises
    ------
    ValueError
        If a coupling depends on the enriched state, or a component has a
        time-varying generator. Such a network is not a CTBN.
    """
    if not is_history_free(network):
        raise ValueError(
            "Some coupling depends on the parent's previous state or on the child's "
            "state at the parent's last transition; the network is not a CTBN."
        )
    for cid, comp in network.components.items():
        if comp.Q_schedule:
            raise ValueError(f"Component {cid!r} has a time-varying generator; not a CTBN.")

    cims: Dict[str, Dict[Tuple[int, ...], np.ndarray]] = {}
    for cid, comp in network.components.items():
        parents = network.parents[cid]
        m = comp.n_states
        cims[cid] = {}
        for u in product(*(range(network.components[p].n_states) for p in parents)):
            M = np.zeros((m, m))
            for k in range(m):
                for l in range(m):
                    if l == k or comp.Q[k, l] <= 0.0:
                        continue
                    Theta = 0.0
                    for p, u_p in zip(parents, u):
                        Theta += network.edges[(p, cid)][0, u_p, 0, k, l]
                    M[k, l] = comp.Q[k, l] * np.exp(Theta)
                M[k, k] = -M[k].sum()
            cims[cid][tuple(u)] = M
    return cims
