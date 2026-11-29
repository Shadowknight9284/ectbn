"""
Exact inference for small networks on the enriched joint state space.

The joint process over all components' enriched states is itself a
time-homogeneous continuous-time Markov chain. For small networks its
generator can be built explicitly and solved exactly. This is the reference
the simulator is checked against.

Each component's enriched state is the tuple
``(previous_state, current_state, memory_1, ..., memory_p)``, with one memory
slot per parent holding the component's own state at the moment that parent
last changed. The joint state space is the Cartesian product of these, so it
grows exponentially: use this module only for a handful of components.

Only time-homogeneous components are supported (rates are evaluated at
``t = 0``; ``Q_schedule`` is ignored).
"""
from __future__ import annotations

from itertools import product as iterproduct

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def enumerate_enriched_states(network) -> tuple:
    """
    Enumerate every joint enriched state of a network.

    Parameters
    ----------
    network : ectbn.Network
        The network. Its components' order (``network.components``) fixes the
        order of the joint state tuple.

    Returns
    -------
    states : list of tuple
        All joint states. ``states[i][c]`` is component ``c``'s enriched
        state ``(previous, current, memory_1, ..., memory_p)``, with memories
        in the order of ``network.parents[component_id]``.
    comp_ids : list of str
        Component IDs in the order used by the tuples.
    """
    comp_ids = list(network.components.keys())
    comp_states_ranges = []

    for cid in comp_ids:
        m = network.components[cid].n_states
        parents = network.parents[cid]
        # prev, curr, plus one memory slot per parent
        ranges = [range(m), range(m)] + [range(m) for _ in parents]
        comp_states_ranges.append(list(iterproduct(*ranges)))

    all_joint_states = list(iterproduct(*comp_states_ranges))
    return all_joint_states, comp_ids


def next_joint_state(s, transitioning_cid, next_physical_state, comp_ids, network) -> tuple:
    """
    Joint enriched state after one component makes a physical transition.

    The transitioning component's previous state becomes its old current
    state. Every child of it records its own current state in the memory slot
    for this parent.

    Parameters
    ----------
    s : tuple
        Current joint enriched state, as produced by
        :func:`enumerate_enriched_states`.
    transitioning_cid : str
        ID of the component that changes state.
    next_physical_state : int
        Its new physical state.
    comp_ids : list of str
        Component order used by ``s``.
    network : ectbn.Network
        The network (for parent/child structure).

    Returns
    -------
    tuple
        The next joint enriched state.
    """
    idx_i = comp_ids.index(transitioning_cid)
    y_i = s[idx_i]
    curr_i = y_i[1]

    # 1. Update transitioning component
    y_i_next = (curr_i, next_physical_state) + y_i[2:]

    # 2. Update child memories
    s_next = list(s)
    s_next[idx_i] = y_i_next

    for child_cid in network.children[transitioning_cid]:
        idx_j = comp_ids.index(child_cid)
        y_j = s[idx_j]
        parents_j = network.parents[child_cid]
        u = parents_j.index(transitioning_cid)

        y_j_list = list(y_j)
        y_j_list[2 + u] = y_j[1]  # memory becomes current physical state of child
        s_next[idx_j] = tuple(y_j_list)

    return tuple(s_next)


def build_joint_generator(network, states, comp_ids) -> sp.csr_matrix:
    """
    Build the exact sparse generator of the joint enriched-state process.

    Off-diagonal entries are the effective rates from
    :meth:`ectbn.Network.get_effective_rate`, the same rates the simulator
    uses; the diagonal makes each row sum to zero.

    Parameters
    ----------
    network : ectbn.Network
        The network.
    states : list of tuple
        Joint states from :func:`enumerate_enriched_states`.
    comp_ids : list of str
        Component order from :func:`enumerate_enriched_states`.

    Returns
    -------
    scipy.sparse.csr_matrix
        Generator of shape ``(len(states), len(states))``.
    """
    n = len(states)
    idx = {s: i for i, s in enumerate(states)}
    Q = sp.lil_matrix((n, n))

    for s in states:
        row_idx = idx[s]

        # Build dictionaries for effective rate lookup
        current_states = {}
        previous_states = {}
        states_at_last_parent_transition = {}

        for idx_c, cid in enumerate(comp_ids):
            y_c = s[idx_c]
            current_states[cid] = y_c[1]
            previous_states[cid] = y_c[0]

            parents = network.parents[cid]
            for u, parent_id in enumerate(parents):
                states_at_last_parent_transition[(parent_id, cid)] = y_c[2 + u]

        # For each component, check all physical transitions curr -> l
        for idx_c, cid in enumerate(comp_ids):
            comp = network.components[cid]
            curr_state = s[idx_c][1]

            for l in range(comp.n_states):
                if l == curr_state:
                    continue

                rate = network.get_effective_rate(
                    cid, curr_state, l, current_states, previous_states,
                    states_at_last_parent_transition,
                )

                if rate > 0.0:
                    s_next = next_joint_state(s, cid, l, comp_ids, network)
                    Q[row_idx, idx[s_next]] += rate

    # Enforce row-sum zero
    row_sums = np.array(Q.sum(axis=1)).flatten()
    for i in range(n):
        Q[i, i] = -row_sums[i]

    return Q.tocsr()


def stationary_distribution(Q: sp.csr_matrix) -> np.ndarray:
    """
    Solve ``pi @ Q = 0`` with ``sum(pi) = 1``.

    Parameters
    ----------
    Q : scipy.sparse.csr_matrix
        Joint generator from :func:`build_joint_generator`.

    Returns
    -------
    numpy.ndarray
        Stationary distribution over ``states``. States that are unreachable
        get probability (numerically) zero.

    Notes
    -----
    Assumes the reachable part of the chain has a unique stationary
    distribution (one recurrent class).
    """
    n = Q.shape[0]
    A = Q.T.tolil()
    A[-1, :] = 1.0  # replace last equation with sum(pi) = 1
    A = A.tocsr()

    b = np.zeros(n)
    b[-1] = 1.0

    pi = spla.spsolve(A, b)
    pi = np.abs(pi)
    pi /= pi.sum()
    return pi


def exact_availabilities(pi: np.ndarray, states: list, comp_ids: list) -> tuple:
    """
    Component and series-system availability from a joint distribution.

    A component counts as working when its current physical state is 0.

    Parameters
    ----------
    pi : numpy.ndarray
        Probabilities over ``states`` (e.g. from :func:`stationary_distribution`).
    states : list of tuple
        Joint states from :func:`enumerate_enriched_states`.
    comp_ids : list of str
        Component order from :func:`enumerate_enriched_states`.

    Returns
    -------
    comp_avails : dict of str to float
        Probability that each component is in state 0.
    sys_avail : float
        Probability that every component is in state 0.
    """
    n_comps = len(comp_ids)
    comp_avails = {}

    for idx_c, cid in enumerate(comp_ids):
        # working means current physical state is 0
        comp_avails[cid] = float(sum(pi[i] for i, s in enumerate(states) if s[idx_c][1] == 0))

    # Series system availability: all components are in state 0
    sys_avail = float(sum(pi[i] for i, s in enumerate(states)
                          if all(s[idx_c][1] == 0 for idx_c in range(n_comps))))

    return comp_avails, sys_avail


def amalgamated_generator(network) -> tuple:
    """
    Joint generator over current states of a history-free network (CTBN).

    This is the CTBN amalgamation of the components' conditional intensity
    matrices (:func:`ectbn.model.ctbn.to_cims`): the rate from joint state
    ``s`` to a state ``s'`` that differs only in component ``c`` is
    ``CIM_c[s_c, s'_c | parents' states in s]``; states differing in more than
    one component have rate zero.

    Parameters
    ----------
    network : ectbn.Network
        A history-free, time-homogeneous network.

    Returns
    -------
    Q : numpy.ndarray
        Dense generator of shape ``(n, n)``, ``n`` = product of state counts.
    states : list of tuple of int
        Joint current states, ``states[i][c]`` in the order of ``comp_ids``.
    comp_ids : list of str
        Component order.

    Raises
    ------
    ValueError
        If the network is not a CTBN (see :func:`ectbn.model.ctbn.to_cims`).
    """
    from ectbn.model.ctbn import to_cims

    cims = to_cims(network)
    comp_ids = list(network.components)
    pos = {cid: i for i, cid in enumerate(comp_ids)}
    states = list(iterproduct(*(range(network.components[c].n_states) for c in comp_ids)))
    index = {s: i for i, s in enumerate(states)}
    Q = np.zeros((len(states), len(states)))
    for s in states:
        for c in comp_ids:
            u = tuple(s[pos[p]] for p in network.parents[c])
            M = cims[c][u]
            for l in range(M.shape[0]):
                if l == s[pos[c]] or M[s[pos[c]], l] == 0.0:
                    continue
                s_next = list(s)
                s_next[pos[c]] = l
                Q[index[s], index[tuple(s_next)]] += M[s[pos[c]], l]
    np.fill_diagonal(Q, -Q.sum(axis=1))
    return Q, states, comp_ids


def initial_state_index(network, states, comp_ids) -> int:
    """
    Index of the network's starting state in an enumerated state list.

    Every component starts in its ``initial_state``; in the enriched state
    space its previous state and its memory slots also equal its initial
    state, which is how :func:`ectbn.simulate_gillespie` starts.

    Parameters
    ----------
    network : ectbn.Network
        The network.
    states : list of tuple
        States from :func:`enumerate_enriched_states` or
        :func:`amalgamated_generator`.
    comp_ids : list of str
        Component order used by ``states``.

    Returns
    -------
    int
        Position of the starting state in ``states``.
    """
    init = [network.components[c].initial_state for c in comp_ids]
    if isinstance(states[0][0], tuple):
        start = tuple((x, x) + (x,) * len(network.parents[c]) for c, x in zip(comp_ids, init))
    else:
        start = tuple(init)
    return states.index(start)


def transient_distribution(Q, p0, t: float) -> np.ndarray:
    """
    Distribution at time ``t``: ``p(t) = p0 @ expm(Q t)``.

    Parameters
    ----------
    Q : numpy.ndarray or scipy.sparse matrix
        Generator. A dense matrix uses :func:`scipy.linalg.expm`; a sparse one
        uses :func:`scipy.sparse.linalg.expm_multiply`.
    p0 : numpy.ndarray
        Initial distribution over the same states.
    t : float
        Time, ``>= 0``.

    Returns
    -------
    numpy.ndarray
        Distribution at time ``t``.
    """
    p0 = np.asarray(p0, dtype=float)
    if sp.issparse(Q):
        return spla.expm_multiply(Q.T.tocsr() * t, p0)
    from scipy.linalg import expm
    return p0 @ expm(np.asarray(Q) * t)


def current_state_marginals(p, states, comp_ids, network) -> dict:
    """
    Marginal distribution of each component's current state.

    Parameters
    ----------
    p : numpy.ndarray
        Distribution over ``states``.
    states : list of tuple
        Enriched states (:func:`enumerate_enriched_states`) or plain joint
        states (:func:`amalgamated_generator`).
    comp_ids : list of str
        Component order used by ``states``.
    network : ectbn.Network
        The network (for state counts).

    Returns
    -------
    dict of str to numpy.ndarray
        ``marginals[c][k]`` = probability that component ``c`` is in state ``k``.
    """
    enriched = isinstance(states[0][0], tuple)
    out = {c: np.zeros(network.components[c].n_states) for c in comp_ids}
    for prob, s in zip(p, states):
        for i, c in enumerate(comp_ids):
            out[c][s[i][1] if enriched else s[i]] += prob
    return out
