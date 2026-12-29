"""
Enriched state: what an edge's coupling can depend on.

A coupling tensor ``theta`` for an edge ``source -> target`` has shape
``(m_source, m_source, m_target, m_target, m_target)`` and is indexed as::

    theta[src_prev, src_curr, tgt_at_event, k, l]

where

* ``src_prev`` is the source's previous physical state,
* ``src_curr`` is the source's current physical state,
* ``tgt_at_event`` is the target's state at the moment the source last
  changed state, and
* ``k -> l`` is the target transition whose rate is modified.

The target's effective rate is ``Q[k, l] * exp(sum over parents of theta[...])``
(see :meth:`ectbn.Network.get_effective_rate`). A plain 2-D ``(m_target,
m_target)`` weight matrix is the special case that depends only on whether the
source's current state is a trigger state.
"""
from __future__ import annotations

import numpy as np


def broadcast_theta(theta, source_id: str, target_id: str, m_src: int, m_tgt: int,
                    trigger_states: set[int]) -> np.ndarray:
    """
    Validate a coupling and return it as a 5-D tensor with zeroed diagonals.

    Parameters
    ----------
    theta : array_like
        Either a 2-D ``(m_tgt, m_tgt)`` weight matrix, applied whenever the
        source's current state is in ``trigger_states`` (whatever its previous
        state and the target's state at the event), or a 5-D
        ``(m_src, m_src, m_tgt, m_tgt, m_tgt)`` tensor.
    source_id, target_id : str
        Edge endpoints (used in error messages).
    m_src, m_tgt : int
        Number of states of the source and target.
    trigger_states : set of int
        Source states that activate a 2-D coupling.

    Returns
    -------
    numpy.ndarray
        Float tensor of shape ``(m_src, m_src, m_tgt, m_tgt, m_tgt)`` with
        ``theta[i, j, k, u, u] = 0`` for every ``i, j, k, u``, so self-transitions
        of the target are never modified.

    Raises
    ------
    ValueError
        If ``theta`` is not 2-D or 5-D, its shape does not match, or it contains NaN.
    """
    theta = np.array(theta, dtype=float)
    if np.any(np.isnan(theta)):
        raise ValueError(f"theta for '{source_id}' -> '{target_id}' has missing values (NaN).")

    if theta.ndim == 2:
        if theta.shape != (m_tgt, m_tgt):
            raise ValueError(
                f"2D theta shape {theta.shape} != ({m_tgt},{m_tgt}) "
                f"for target '{target_id}'."
            )
        # Broadcast 2D weight matrix to 5D: theta[i, j, k, u, v] = theta[u, v]
        # only if physical current state j is in source trigger_states.
        new_tensor = np.zeros((m_src, m_src, m_tgt, m_tgt, m_tgt))
        for i in range(m_src):
            for j in range(m_src):
                if j in trigger_states:
                    new_tensor[i, j, :, :, :] = theta[np.newaxis, :, :]
        theta = new_tensor
    elif theta.ndim == 5:
        if theta.shape != (m_src, m_src, m_tgt, m_tgt, m_tgt):
            raise ValueError(
                f"5D theta shape {theta.shape} != ({m_src},{m_src},{m_tgt},{m_tgt},{m_tgt}) "
                f"for source '{source_id}' and target '{target_id}'."
            )
    else:
        raise ValueError(
            f"Unsupported theta dimensions: {theta.ndim}. "
            f"Must be 2D (m_tgt, m_tgt) or 5D (m_src, m_src, m_tgt, m_tgt, m_tgt). "
            "For a two-state target, write for example [[0, 1.2], [0, 0]], not 1.2."
        )

    # Zero out target diagonals: Theta[i, j, k, u, u] = 0.0
    for i in range(m_src):
        for j in range(m_src):
            for k in range(m_tgt):
                np.fill_diagonal(theta[i, j, k], 0.0)

    return theta


def resolve_context(src_id: str, target_id: str, src_comp, tgt_comp,
                    current_states: dict[str, int],
                    previous_states: dict[str, int | None] | None = None,
                    states_at_last_parent_transition: dict[tuple[str, str], int] | None = None,
                    ) -> tuple[int, int, int]:
    """
    Enriched context ``(src_prev, src_curr, tgt_at_event)`` of one edge.

    Each value is taken from the explicit dictionaries when given, and
    otherwise falls back to the state stored on the component objects, and
    finally to the component's initial state (before any transition has
    happened).

    Parameters
    ----------
    src_id, target_id : str
        Edge endpoints.
    src_comp, tgt_comp : ectbn.Component
        Source and target components.
    current_states : dict of str to int
        Current physical state of components.
    previous_states : dict of str to int or None, optional
        Previous physical state of components.
    states_at_last_parent_transition : dict of (str, str) to int, optional
        Target state at each parent's last transition, keyed by
        ``(parent_id, target_id)``.

    Returns
    -------
    tuple of int
        ``(src_prev, src_curr, tgt_at_event)``.
    """
    src_curr = current_states.get(src_id, src_comp.current_state)

    src_prev = None
    if previous_states is not None:
        src_prev = previous_states.get(src_id)
    if src_prev is None:
        src_prev = src_comp.previous_state
    if src_prev is None:
        src_prev = src_comp.initial_state

    tgt_at_event = None
    if states_at_last_parent_transition is not None:
        tgt_at_event = states_at_last_parent_transition.get((src_id, target_id))
    if tgt_at_event is None:
        tgt_at_event = tgt_comp.state_at_last_parent_transition.get(src_id)
    if tgt_at_event is None:
        tgt_at_event = tgt_comp.initial_state

    return src_prev, src_curr, tgt_at_event
