"""
Coupling estimation stratified by the enriched state.

The other estimators in :mod:`ectbn.learn.params` treat a parent as active
when its *current* state is a trigger state, the same restriction as a
CTBN conditional intensity matrix. The model also lets a coupling depend on
two more quantities, and this module estimates along each of them by
splitting the data into strata and fitting the closed-form single-parent
estimator within each stratum:

* the parent's **previous** state (``src_prev``):
  :func:`compute_exposures_and_counts_by_prev_state` and
  :func:`estimate_theta_by_previous_state`;
* the child's own state when the parent **last changed**
  (``tgt_at_event``): :func:`compute_exposures_and_counts_by_tgt_at_event`
  and :func:`estimate_theta_by_tgt_at_event`.

When the true coupling differs between strata, a current-state-only fit
returns a single pooled value that matches neither; see
``scripts/reproduce_figure.py`` for an example.
"""


from ectbn.learn.params.sufficient_stats import as_trajectory_list, check_components_observed
from ectbn.learn.params.theta import estimate_theta_single_parent
from ectbn.model.network import Network
from ectbn.simulate.trajectory import Trajectory


def compute_exposures_and_counts_by_prev_state(
    network: Network,
    trajectories: Trajectory | list[Trajectory],
    source_id: str,
    target_id: str,
) -> tuple[dict[tuple[int, int | None, int], float], dict[tuple[int, int, int | None, int], int]]:
    """
    Exposures and counts for one edge, split by the parent's previous state.

    Restricted to a single ``(source_id, target_id)`` edge so the stratifying
    variable is unambiguous; for multi-parent current-state statistics use
    :func:`ectbn.learn.params.compute_exposures_and_counts`.

    Parameters
    ----------
    network : ectbn.Network
        The network; the edge must exist in ``network.edges``.
    trajectories : ectbn.Trajectory or list of ectbn.Trajectory
        Observed or simulated trajectories.
    source_id, target_id : str
        The edge to stratify.

    Returns
    -------
    exposures : dict of (int, int or None, int) to float
        ``(k, src_prev, a) -> time`` the child spent in state ``k`` while the
        parent's previous state was ``src_prev`` and its current-state
        activation was ``a`` (1 if in a trigger state).
    counts : dict of (int, int, int or None, int) to int
        ``(k, l, src_prev, a) -> number`` of child transitions ``k -> l``.

    Notes
    -----
    Before the parent's first transition its previous state is undefined;
    that time is kept under ``src_prev = None`` rather than dropped. Exclude
    the ``None`` stratum when comparing pathways.

    Events with the same time are all counted, in the order they are listed.
    """
    if (source_id, target_id) not in network.edges:
        raise ValueError(f"No edge ({source_id!r} -> {target_id!r}) in network.")
    src_comp = network.components[source_id]

    exposures: dict[tuple[int, int | None, int], float] = {}
    counts: dict[tuple[int, int, int | None, int], int] = {}

    trajectories = as_trajectory_list(trajectories)
    check_components_observed((source_id, target_id), trajectories)
    for traj in trajectories:
        events = traj.events
        n_events = len(events)
        if n_events == 0:
            continue

        for i in range(n_events):
            t_curr = events[i].time
            t_next = events[i + 1].time if i < n_events - 1 else traj.T_max
            dt = t_next - t_curr
            if dt < 0:
                continue

            states = events[i].states
            k = states[target_id]
            src_curr = states[source_id]
            a = 1 if src_curr in src_comp.trigger_states else 0

            prev_states = events[i].previous_states
            src_prev = prev_states.get(source_id) if prev_states is not None else None

            key = (k, src_prev, a)
            if dt > 0:
                exposures[key] = exposures.get(key, 0.0) + dt

            if i < n_events - 1:
                next_ev = events[i + 1]
                if next_ev.component == target_id:
                    l = next_ev.to_state
                    count_key = (k, l, src_prev, a)
                    counts[count_key] = counts.get(count_key, 0) + 1

    return exposures, counts


def estimate_theta_by_previous_state(
    exposures: dict[tuple[int, int | None, int], float],
    counts: dict[tuple[int, int, int | None, int], int],
    k: int,
    l: int,
    src_prev_values: list[int],
) -> dict[int, tuple[float, float]]:
    """
    Closed-form single-parent coupling within each previous-state stratum.

    Parameters
    ----------
    exposures, counts : dict
        Output of :func:`compute_exposures_and_counts_by_prev_state`.
    k, l : int
        Child transition to fit (e.g. 0 -> 1, working -> failed).
    src_prev_values : list of int
        Previous-state strata to fit, e.g. ``[0, 1]``.

    Returns
    -------
    dict of int to (float, float)
        ``src_prev -> (theta_hat, se)``.

    Raises
    ------
    ValueError
        From :func:`ectbn.learn.params.estimate_theta_single_parent`, if a
        requested stratum has no exposure or no events in either regime. It is
        raised rather than skipped so a missing stratum is never silent.
    """
    results: dict[int, tuple[float, float]] = {}
    for src_prev in src_prev_values:
        T_0 = exposures.get((k, src_prev, 0), 0.0)
        T_1 = exposures.get((k, src_prev, 1), 0.0)
        n_0 = counts.get((k, l, src_prev, 0), 0)
        n_1 = counts.get((k, l, src_prev, 1), 0)
        theta_hat, se = estimate_theta_single_parent(n_0, T_0, n_1, T_1, k, l)
        results[src_prev] = (theta_hat, se)
    return results


def compute_exposures_and_counts_by_tgt_at_event(
    network: Network,
    trajectories: Trajectory | list[Trajectory],
    source_id: str,
    target_id: str,
) -> tuple[dict[tuple[int, int | None, int], float], dict[tuple[int, int, int | None, int], int]]:
    """
    Exposures and counts for one edge, split by the child's state at the parent's last transition.

    The counterpart of :func:`compute_exposures_and_counts_by_prev_state`,
    along the other enrichment axis.

    Parameters
    ----------
    network : ectbn.Network
        The network; the edge must exist in ``network.edges``.
    trajectories : ectbn.Trajectory or list of ectbn.Trajectory
        Observed or simulated trajectories.
    source_id, target_id : str
        The edge to stratify.

    Returns
    -------
    exposures : dict of (int, int, int) to float
        ``(k, tgt_at_event, a) -> time`` the child spent in state ``k`` while
        its state at the parent's last transition was ``tgt_at_event`` and the
        parent's current-state activation was ``a`` (1 if in a trigger state).
    counts : dict of (int, int, int, int) to int
        ``(k, l, tgt_at_event, a) -> number`` of child transitions ``k -> l``.

    Notes
    -----
    Before the parent's first transition, ``tgt_at_event`` is the child's
    initial state, so unlike ``src_prev`` it is never ``None``.

    Events with the same time are all counted, in the order they are listed.
    """
    if (source_id, target_id) not in network.edges:
        raise ValueError(f"No edge ({source_id!r} -> {target_id!r}) in network.")
    src_comp = network.components[source_id]

    exposures: dict[tuple[int, int | None, int], float] = {}
    counts: dict[tuple[int, int, int | None, int], int] = {}

    trajectories = as_trajectory_list(trajectories)
    check_components_observed((source_id, target_id), trajectories)
    for traj in trajectories:
        events = traj.events
        n_events = len(events)
        if n_events == 0:
            continue

        for i in range(n_events):
            t_curr = events[i].time
            t_next = events[i + 1].time if i < n_events - 1 else traj.T_max
            dt = t_next - t_curr
            if dt < 0:
                continue

            states = events[i].states
            k = states[target_id]
            src_curr = states[source_id]
            a = 1 if src_curr in src_comp.trigger_states else 0

            tgt_at_event_map = events[i].states_at_last_parent_transition
            tgt_at_event = tgt_at_event_map.get((source_id, target_id)) if tgt_at_event_map is not None else None

            key = (k, tgt_at_event, a)
            if dt > 0:
                exposures[key] = exposures.get(key, 0.0) + dt

            if i < n_events - 1:
                next_ev = events[i + 1]
                if next_ev.component == target_id:
                    l = next_ev.to_state
                    count_key = (k, l, tgt_at_event, a)
                    counts[count_key] = counts.get(count_key, 0) + 1

    return exposures, counts


def estimate_theta_by_tgt_at_event(
    exposures: dict[tuple[int, int | None, int], float],
    counts: dict[tuple[int, int, int | None, int], int],
    k: int,
    l: int,
    tgt_at_event_values: list[int],
) -> dict[int, tuple[float, float]]:
    """
    Fit a closed-form single-parent theta per value of the target's state at the source's last transition.

    Each fit uses only that stratum's data. The counterpart to
    estimate_theta_by_previous_state.

    Parameters
    ----------
    exposures, counts : dict
        Output of compute_exposures_and_counts_by_tgt_at_event.
    k, l : int
        Target transition to fit.
    tgt_at_event_values : list of int
        Which tgt_at_event strata to fit (e.g. [0, 1]). A stratum with
        zero exposure or complete separation raises ValueError from
        estimate_theta_single_parent, same as the collapsed estimator.

    Returns
    -------
    dict { tgt_at_event_value: (theta_hat, se) }
    """
    results: dict[int, tuple[float, float]] = {}
    for tgt_at_event in tgt_at_event_values:
        T_0 = exposures.get((k, tgt_at_event, 0), 0.0)
        T_1 = exposures.get((k, tgt_at_event, 1), 0.0)
        n_0 = counts.get((k, l, tgt_at_event, 0), 0)
        n_1 = counts.get((k, l, tgt_at_event, 1), 0)
        theta_hat, se = estimate_theta_single_parent(n_0, T_0, n_1, T_1, k, l)
        results[tgt_at_event] = (theta_hat, se)
    return results
