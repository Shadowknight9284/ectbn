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

import warnings
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

#: Accepted ``time_unit`` values, in seconds.
TIME_UNITS = {"second": 1.0, "minute": 60.0, "hour": 3600.0, "day": 86400.0, "week": 604800.0, "year": 31557600.0}


def _examples(values, limit: int = 5) -> str:
    """List a few distinct values for an error message."""
    values = [repr(v) for v in pd.unique(pd.Series(list(values), dtype=object))]
    return ", ".join(values[:limit]) + (", ..." if len(values) > limit else "")


def _require_columns(df: pd.DataFrame, columns, what: str = "The event log") -> None:
    """Raise a ValueError naming any missing columns."""
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{what} has no column {_examples(missing)}. Its columns are: {_examples(df.columns, 20)}.")


def _elapsed_times(times: pd.Series, start, end, time_unit: str) -> tuple[pd.Series, float]:
    """Return times since ``start``, and the length of the window, as plain numbers."""
    if time_unit not in TIME_UNITS:
        raise ValueError(f"time_unit must be one of {list(TIME_UNITS)}, got {time_unit!r}.")

    if pd.api.types.is_numeric_dtype(times) and not pd.api.types.is_bool_dtype(times):
        try:
            start, end = float(start), float(end)
        except (TypeError, ValueError):
            raise ValueError(
                f"The log's times are numbers, so start and end must be numbers too (got {start!r} and {end!r})."
            ) from None
        return times.astype(float) - start, end - start

    if isinstance(start, (int, float, np.number)) or isinstance(end, (int, float, np.number)):
        raise ValueError(
            f"The log's times are not numbers (for example {times.iloc[0]!r}), so start and end must be dates, "
            f"such as '2015-01-01' (got {start!r} and {end!r})."
        )
    try:
        times = pd.to_datetime(times)
        start, end = pd.Timestamp(start), pd.Timestamp(end)
    except (ValueError, TypeError) as err:
        raise ValueError(f"Could not read the times as dates: {err}") from err
    zones = [times.dt.tz is not None, start.tz is not None, end.tz is not None]
    if any(zones) and not all(zones):
        raise ValueError("Either the log's times, start and end all need a time zone, or none of them.")
    unit = pd.Timedelta(seconds=TIME_UNITS[time_unit])
    return (times - start) / unit, (end - start) / unit


def load_event_log(
    source,
    *,
    edges: Iterable[tuple[str, str]],
    states: Sequence | Mapping[str, Sequence],
    start,
    end,
    time_unit: str = "day",
    trigger_states: Iterable | Mapping[str, Iterable] | None = None,
    initial_states: Mapping[str, object] | None = None,
    time_col: str = "time",
    component_col: str = "component",
    state_col: str = "state",
):
    """
    Read an event log with dates and named states.

    Parameters
    ----------
    source : str, pathlib.Path or pandas.DataFrame
        A CSV file or table with one row per change: the time, the component and
        its **new** state. The rows can be in any order.
    edges : iterable of (str, str)
        Which component can affect which, as ``(parent, child)``.
    states : sequence, or mapping of str to sequence
        State names in order, the normal state first, such as
        ``["up", "down"]``. Use a mapping if components have different states.
    start, end : number or date
        When watching started and stopped, in the same form as the log's times.
        The quiet time before the first event and after the last one counts.
        A date without a time means midnight at the start of that day.
    time_unit : str, optional
        Unit of the rates when the times are dates: ``second``, ``minute``,
        ``hour``, ``day`` (default), ``week`` or ``year`` (365.25 days). Not
        used when the times are numbers.
    trigger_states : iterable, or mapping of str to iterable, optional
        Names of the states that affect a component's children. By default the
        last state of each component. In a mapping, components left out keep the
        default.
    initial_states : mapping of str to state name, optional
        State at ``start`` of each component that did not begin in its first
        state. A row timed exactly at ``start`` also sets this.
    time_col, component_col, state_col : str, optional
        Column names.

    Returns
    -------
    network : ectbn.Network
        The components, states and edges, for :func:`ectbn.fit_network`. Its
        rates are placeholders (all 1) and its couplings are 0.
    trajectory : ectbn.Trajectory
        The log in the form that every estimator reads.

    Raises
    ------
    ValueError
        If something in the log or the arguments does not fit together. The
        message says what.

    Warns
    -----
    UserWarning
        If rows that repeat a component's current state were skipped.
    """
    from ectbn.model.component import Component
    from ectbn.model.network import Network

    if isinstance(edges, (str, Mapping)):
        raise ValueError('edges must be a list of (parent, child) pairs, such as [("power", "server")].')
    edges = list(edges)
    if any(isinstance(e, str) or len(tuple(e)) != 2 for e in edges):
        raise ValueError('edges must be a list of (parent, child) pairs, such as [("power", "server")].')
    edges = [(str(a), str(b)) for a, b in edges]

    raw = source if isinstance(source, pd.DataFrame) else pd.read_csv(source)
    _require_columns(raw, [time_col, component_col, state_col])
    raw = raw[[time_col, component_col, state_col]].reset_index(drop=True)
    if raw.empty:
        raise ValueError("The event log is empty.")
    blank = raw.isna().any(axis=1)
    if blank.any():
        raise ValueError(
            f"{int(blank.sum())} rows have an empty cell. The first is row {int(blank.idxmax()) + 1} of the data."
        )

    # Component and state names are compared as text, so 101 in a file matches "101".
    names = raw[component_col].astype(str)
    components = list(dict.fromkeys(names))
    unknown = [c for e in edges for c in e if c not in components]
    if unknown:
        raise ValueError(
            f"edges name {_examples(unknown)}, which never appear in the log. Its components are: "
            f"{_examples(components, 20)}. A component that never changes cannot be fitted; leave it out."
        )

    def per_component(value, default=None):
        if isinstance(value, Mapping):
            value = {str(c): v for c, v in value.items()}
            return {c: value.get(c, default) for c in components}
        return dict.fromkeys(components, value)

    def check_names(value, argument):
        extra = [c for c in value if str(c) not in components] if isinstance(value, Mapping) else []
        if extra:
            raise ValueError(f"{argument} names {_examples(extra)}, which never appear in the log.")

    if isinstance(states, str) or isinstance(trigger_states, str):
        raise ValueError('Give state names as a list, such as ["up", "down"], not as one piece of text.')
    for value, argument in [(states, "states"), (trigger_states, "trigger_states"), (initial_states, "initial_states")]:
        check_names(value, argument)
    labels = per_component(states)
    without = [c for c, v in labels.items() if v is None]
    if without:
        raise ValueError(f"states has no entry for {_examples(without)}.")
    labels = {c: [str(s) for s in v] for c, v in labels.items()}
    for c, v in labels.items():
        if len(v) < 2 or len(set(v)) != len(v):
            raise ValueError(f"Component {c!r} needs at least two different state names, got {v}.")

    def code(component, state, argument):
        if str(state) not in labels[component]:
            raise ValueError(
                f"{argument}: {state!r} is not a state of {component!r}. Its states are {labels[component]}."
            )
        return labels[component].index(str(state))

    triggers = {
        c: {len(labels[c]) - 1} if v is None else {code(c, s, "trigger_states") for s in v}
        for c, v in per_component(trigger_states if trigger_states is not None else {}).items()
    }
    given = {str(c): code(str(c), s, "initial_states") for c, s in (initial_states or {}).items()}

    text = raw[state_col].astype(str)
    bad = [(c, s) for c, s in dict.fromkeys(zip(names, text)) if s not in labels[c]]
    if bad:
        c = bad[0][0]
        raise ValueError(
            f"Unknown states in the log: {_examples([s for _, s in bad])}. The states of {c!r} are {labels[c]}."
        )

    elapsed, length = _elapsed_times(raw[time_col], start, end, time_unit)
    if not (np.isfinite(length) and length > 0):
        raise ValueError(f"end must be after start (got start={start!r}, end={end!r}).")
    if (elapsed < 0).any():
        raise ValueError(f"{int((elapsed < 0).sum())} events happen before start={start!r}.")
    if (elapsed > length).any():
        raise ValueError(
            f"{int((elapsed > length).sum())} events happen after end={end!r}. A date without a time means the "
            "start of that day."
        )

    order = elapsed.sort_values(kind="stable").index
    current, rows, repeated = dict(given), [], 0
    for t, c, s in zip(elapsed[order], names[order], text[order]):
        after = labels[c].index(s)
        if t == 0:
            current[c] = after      # a row at the start is the starting state, not a change
            continue
        if c not in current and after == 0:
            raise ValueError(
                f"The first row for {c!r} says it became {s!r}, the state it is assumed to start in. If it started in "
                f"another state, say which: initial_states={{{c!r}: ...}}. If it really started as {s!r}, say that."
            )
        before = current.get(c, 0)
        if before == after:
            repeated += 1
            continue
        rows.append((t, c, before, after))
        current[c] = after
    if repeated:
        warnings.warn(
            f"Skipped {repeated} rows that repeat the state the component was already in. If changes in between are "
            "missing from the log, the fit will be off.", UserWarning, stacklevel=2,
        )
    events = pd.DataFrame(rows, columns=["timestamp", "component_id", "state_before", "state_after"])
    still = [c for c in components if c not in set(events["component_id"])]
    if still:
        raise ValueError(f"{_examples(still)} never change state in the log. Remove their rows and edges.")

    initial = events.groupby("component_id")["state_before"].first()
    network = Network()
    for c in components:
        m = len(labels[c])
        Q = np.ones((m, m)) - m * np.eye(m)
        network.add_component(Component(c, Q, triggers[c], labels[c], int(initial[c])))
    for parent, child in edges:
        m = len(labels[child])
        network.add_dependency(parent, child, np.zeros((m, m)))
    return network, reconstruct_enriched_trajectory(events, network, T_max=length)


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
    edges: Iterable[tuple[str, str]],
    n_states: int | None = None,
    trigger_states: dict[str, set[int]] | None = None,
    component_col: str = "component_id",
    state_col: str = "state_before",
    next_state_col: str = "state_after",
    duration_col: str = "duration_seconds",
):
    """
    Build a network from an event log and a known edge list.

    To fit rates and couplings together, use :func:`ectbn.fit_event_log`. The
    rates here average over the times when parents were active, so adding a
    fitted coupling to them counts the parents' effect twice.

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
    T_max: float | None = None,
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
        ``state_before`` does not match the component's tracked state or is out
        of range, times or states are not numbers, a time is negative, or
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
    from ectbn.simulate.trajectory import Event, Trajectory

    if event_df.empty:
        raise ValueError("event_df is empty; nothing to reconstruct.")
    _require_columns(event_df, [timestamp_col, component_col, state_col, next_state_col])
    for col in (timestamp_col, state_col, next_state_col):
        if not pd.api.types.is_numeric_dtype(event_df[col]):
            raise ValueError(
                f"Column {col!r} must hold numbers (for example, not {event_df[col].iloc[0]!r}). "
                "ectbn.io.load_event_log reads dates and state names."
            )
        if event_df[col].isna().any():
            raise ValueError(f"Column {col!r} has empty cells.")
    if (event_df[timestamp_col] < 0).any():
        raise ValueError(f"Column {timestamp_col!r} has negative times; times count from the start of observation.")

    missing = set(network.components) - set(event_df[component_col].unique())
    if missing:
        raise ValueError(f"No events found for network components: {sorted(missing)}")

    sorted_df = event_df.sort_values(timestamp_col, kind="stable")

    current_states: dict[str, int] = {}
    for cid in network.components:
        first_row = sorted_df[sorted_df[component_col] == cid].iloc[0]
        current_states[cid] = int(first_row[state_col])

    previous_states: dict[str, int | None] = {cid: None for cid in network.components}
    states_at_last_parent_transition: dict[tuple[str, str], int] = {}
    for cid in network.components:
        for src_id in network.parents[cid]:
            states_at_last_parent_transition[(src_id, cid)] = current_states[cid]

    events: list[Event] = [Event(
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
        n_states = network.components[cid].n_states
        if not (0 <= from_state < n_states and 0 <= to_state < n_states):
            raise ValueError(
                f"Event for {cid!r} at t={t} goes from state {from_state} to {to_state}, but its states are "
                f"0..{n_states - 1}."
            )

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
