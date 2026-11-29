"""
Event-log input and output.

Converts between a flat multi-component CSV event log and the
:class:`ectbn.Trajectory` objects that :func:`ectbn.simulate_gillespie`
produces, so real logs go through the same estimation code as simulated
data.

The log has one row per transition, with columns ``timestamp``,
``component_id``, ``state_before``, ``state_after`` and ``duration_seconds``
(time since that component's previous transition).
"""

from typing import Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from pathlib import Path


def load_reliability_events(csv_path: str) -> pd.DataFrame:
    """
    Load an event log from CSV.

    Parameters
    ----------
    csv_path : str
        Path to a CSV file with columns ``timestamp``, ``component_id``,
        ``state_before``, ``state_after`` and ``duration_seconds``.
        ``timestamp`` must be numeric and in the time unit of your rate
        parameters (e.g. days); convert datetimes before loading.

    Returns
    -------
    pandas.DataFrame
        The log, unmodified.

    Raises
    ------
    FileNotFoundError
        If ``csv_path`` does not exist.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Event log not found at: {csv_path}")
    df = pd.read_csv(path)
    return df


def trajectory_to_event_log(trajectory) -> pd.DataFrame:
    """
    Convert a trajectory into the flat event-log format.

    Inverse of :func:`reconstruct_enriched_trajectory`: simulated data can be
    exported in the same CSV format as real logs and read back.

    Parameters
    ----------
    trajectory : ectbn.Trajectory
        A trajectory, e.g. from :func:`ectbn.simulate_gillespie`.

    Returns
    -------
    pandas.DataFrame
        One row per transition (the initial-state record at ``t = 0`` is
        skipped), with columns ``timestamp``, ``component_id``,
        ``state_before``, ``state_after`` and ``duration_seconds``. The
        duration is the time since the same component's previous transition
        (or since ``t = 0`` for its first), which is what
        :func:`ectbn.learn.params.estimate_Q_mle` reads.
    """
    rows = []
    last_time_per_component = {cid: 0.0 for cid in trajectory.component_ids}
    for ev in trajectory.events:
        if ev.component is None:
            continue  # skip the synthetic t=0 initial-state event
        duration = ev.time - last_time_per_component[ev.component]
        rows.append({
            "timestamp": ev.time,
            "component_id": ev.component,
            "state_before": ev.from_state,
            "state_after": ev.to_state,
            "duration_seconds": duration,
        })
        last_time_per_component[ev.component] = ev.time
    return pd.DataFrame(rows)


def estimate_Q_from_events(
    event_df: pd.DataFrame,
    component_id: str,
    n_states: int,
    component_col: str = "component_id",
    state_col: str = "state_before",
    next_state_col: str = "state_after",
    duration_col: str = "duration_seconds",
):
    """
    Estimate one component's generator matrix from a multi-component log.

    Selects the rows of ``component_id`` and passes them to
    :func:`ectbn.learn.params.estimate_Q_mle`.

    Parameters
    ----------
    event_df : pandas.DataFrame
        Multi-component event log.
    component_id : str
        Component to estimate.
    n_states : int
        Number of states of the component.
    component_col, state_col, next_state_col, duration_col : str, optional
        Column names in ``event_df``.

    Returns
    -------
    tuple
        The return value of :func:`ectbn.learn.params.estimate_Q_mle`:
        ``(Q_hat, Q_se, info)``.

    Raises
    ------
    ValueError
        If ``event_df`` has no rows for ``component_id``.
    """
    from ectbn.learn.params.q import estimate_Q_mle

    comp_df = event_df[event_df[component_col] == component_id]
    if comp_df.empty:
        raise ValueError(f"No events found for component_id={component_id!r} in event log.")
    return estimate_Q_mle(
        comp_df, n_states,
        state_col=state_col, next_state_col=next_state_col, duration_col=duration_col,
    )


def infer_network_topology(
    event_df: pd.DataFrame,
    edges: Iterable[Tuple[str, str]],
    n_states: Optional[int] = None,
    trigger_states: Optional[Dict[str, Set[int]]] = None,
    component_col: str = "component_id",
    state_col: str = "state_before",
    next_state_col: str = "state_after",
    duration_col: str = "duration_seconds",
):
    """
    Build a network from an event log and a known edge list.

    Each component's generator is estimated from its own transitions by
    maximum likelihood (:func:`estimate_Q_from_events`). The dependency edges
    are **not** learned: they must be supplied from domain knowledge. Each
    edge is created with coupling ``theta = 0``; fit the couplings afterwards
    from the trajectory returned by :func:`reconstruct_enriched_trajectory`.

    Parameters
    ----------
    event_df : pandas.DataFrame
        Multi-component event log.
    edges : iterable of (str, str)
        Dependency edges ``(source_id, target_id)``.
    n_states : int, optional
        Number of states for every component. By default inferred per
        component as ``max(state_before, state_after) + 1`` over its rows.
    trigger_states : dict of str to set of int, optional
        Trigger states per component. Defaults to the highest-numbered state.
    component_col, state_col, next_state_col, duration_col : str, optional
        Column names in ``event_df``.

    Returns
    -------
    ectbn.Network
        Network with estimated generators and zero couplings.
    """
    from ectbn.model.component import Component
    from ectbn.model.network import Network

    component_ids = sorted(event_df[component_col].unique())
    net = Network()
    for cid in component_ids:
        comp_df = event_df[event_df[component_col] == cid]
        inferred_n_states = n_states or (
            int(max(comp_df[state_col].max(), comp_df[next_state_col].max())) + 1
        )
        Q_hat, _, _ = estimate_Q_from_events(
            event_df, cid, inferred_n_states,
            component_col=component_col, state_col=state_col,
            next_state_col=next_state_col, duration_col=duration_col,
        )
        ts = (trigger_states or {}).get(cid, {inferred_n_states - 1})
        net.add_component(Component(cid, Q_hat, trigger_states=ts))

    for src, tgt in edges:
        m_tgt = net.components[tgt].n_states
        net.add_dependency(src, tgt, np.zeros((m_tgt, m_tgt)))

    return net


def reconstruct_enriched_trajectory(
    event_df: pd.DataFrame,
    network,
    timestamp_col: str = "timestamp",
    component_col: str = "component_id",
    state_col: str = "state_before",
    next_state_col: str = "state_after",
    T_max: Optional[float] = None,
):
    """
    Turn a multi-component event log into a trajectory.

    Produces the same object as :func:`ectbn.simulate_gillespie`, including the
    enriched bookkeeping (each component's previous state and each child's
    state at its parents' last transitions), so every estimator in
    :mod:`ectbn.learn.params` runs on it unchanged.

    Parameters
    ----------
    event_df : pandas.DataFrame
        Multi-component event log. Rows for components not in ``network`` are
        ignored.
    network : ectbn.Network
        Network whose components and edges define the bookkeeping.
    timestamp_col, component_col, state_col, next_state_col : str, optional
        Column names in ``event_df``.
    T_max : float, optional
        End of the observation window. Defaults to the time of the last event,
        which understates the exposure in the final states whenever
        observation continued past the last transition (the usual case for
        real logs); pass the real window end when you know it.

    Returns
    -------
    ectbn.Trajectory
        Time-ordered trajectory starting with an initial-state record at
        ``t = 0``.

    Raises
    ------
    ValueError
        If ``event_df`` is empty, a network component has no rows, a row's
        ``state_before`` does not match the component's tracked state, or
        ``T_max`` is earlier than the last event.

    Notes
    -----
    * Each component's first observed ``state_before`` is taken as its state
      at ``t = 0``.
    * Timestamps are elapsed time since ``t = 0`` and are used as-is, never
      shifted to the first row: a first transition at ``t = 10.1`` means 10.1
      time units of exposure in the initial state.
    * Timestamps must be numeric; datetimes are not parsed.
    """
    from ectbn.simulate.trajectory import Trajectory, Event

    if event_df.empty:
        raise ValueError("event_df is empty; nothing to reconstruct.")

    missing = set(network.components) - set(event_df[component_col].unique())
    if missing:
        raise ValueError(f"No events found for network components: {sorted(missing)}")

    sorted_df = event_df.sort_values(timestamp_col, kind="stable")

    current_states: Dict[str, int] = {}
    for cid in network.components:
        first_row = sorted_df[sorted_df[component_col] == cid].iloc[0]
        current_states[cid] = int(first_row[state_col])

    previous_states: Dict[str, Optional[int]] = {cid: None for cid in network.components}
    states_at_last_parent_transition: Dict[Tuple[str, str], int] = {}
    for cid in network.components:
        for src_id in network.parents[cid]:
            states_at_last_parent_transition[(src_id, cid)] = current_states[cid]

    events: List[Event] = [Event(
        time=0.0,
        states=dict(current_states),
        component=None,
        from_state=None,
        to_state=None,
        previous_states=dict(previous_states),
        states_at_last_parent_transition=dict(states_at_last_parent_transition),
    )]

    for _, row in sorted_df.iterrows():
        cid = row[component_col]
        if cid not in network.components:
            continue  # event for a component outside this network; ignore

        t = float(row[timestamp_col])
        from_state = int(row[state_col])
        to_state = int(row[next_state_col])

        if current_states[cid] != from_state:
            raise ValueError(
                f"Event log inconsistency for {cid!r} at t={t}: expected current "
                f"state {current_states[cid]}, row says state_before={from_state}."
            )

        previous_states[cid] = from_state
        current_states[cid] = to_state

        for child_id in network.children[cid]:
            states_at_last_parent_transition[(cid, child_id)] = current_states[child_id]

        events.append(Event(
            time=t,
            states=dict(current_states),
            component=cid,
            from_state=from_state,
            to_state=to_state,
            previous_states=dict(previous_states),
            states_at_last_parent_transition=dict(states_at_last_parent_transition),
        ))

    resolved_T_max = T_max if T_max is not None else events[-1].time
    if resolved_T_max < events[-1].time:
        raise ValueError(
            f"T_max={resolved_T_max} is before the last observed event at "
            f"t={events[-1].time}; T_max must cover the full observation window."
        )
    return Trajectory(
        events=events, T_max=resolved_T_max, warmup=0.0,
        component_ids=list(network.components.keys()),
    )
