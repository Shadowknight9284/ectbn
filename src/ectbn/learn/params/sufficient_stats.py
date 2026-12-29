"""Data preparation and log parsing utilities for CTMC parameter estimation."""


from ectbn.model.network import Network
from ectbn.simulate.trajectory import Trajectory


def as_trajectory_list(trajectories) -> list[Trajectory]:
    """
    Accept one trajectory or several.

    Parameters
    ----------
    trajectories : ectbn.Trajectory or iterable of ectbn.Trajectory
        What the caller passed.

    Returns
    -------
    list of ectbn.Trajectory
        A list in either case.

    Raises
    ------
    TypeError
        If something other than trajectories was given.
    """
    if isinstance(trajectories, Trajectory):
        return [trajectories]
    trajectories = list(trajectories)
    for traj in trajectories:
        if not isinstance(traj, Trajectory):
            raise TypeError(f"Expected ectbn Trajectory objects, got {type(traj).__name__}.")
    return trajectories


def check_components_observed(components, trajectories: list[Trajectory]) -> None:
    """
    Check that every trajectory records the components needed.

    Parameters
    ----------
    components : iterable of str
        Component IDs that are needed.
    trajectories : list of ectbn.Trajectory
        Trajectories to check.

    Raises
    ------
    ValueError
        If a trajectory does not record one of the components.
    """
    for i, traj in enumerate(trajectories):
        missing = [c for c in components if traj.events and c not in traj.events[0].states]
        if missing:
            raise ValueError(f"Trajectory {i} has no data for components {missing}.")


def compute_exposures_and_counts(
    network: Network,
    trajectories: Trajectory | list[Trajectory]
) -> tuple[dict, dict]:
    """
    Compute exposures and transition counts for all components from trajectories.

    Parameters
    ----------
    network : Network
    trajectories : Trajectory or list of Trajectory

    Returns
    -------
    exposures : dict
        { component_id: { (k, parent_activation_tuple): float } }
    counts : dict
        { component_id: { (k, l, parent_activation_tuple): int } }

    Notes
    -----
    Events with the same time are all counted, in the order they are listed:
    each one sees the states left by the events before it. A situation that
    only existed between two such events has a count but no exposure.
    """
    trajectories = as_trajectory_list(trajectories)
    check_components_observed(network.components, trajectories)

    exposures = {}
    counts = {}

    for cid in network.components:
        exposures[cid] = {}
        counts[cid] = {}

    for traj in trajectories:
        events = traj.events
        n_events = len(events)
        if n_events == 0:
            continue

        for i in range(n_events):
            # Determine the interval duration
            t_curr = events[i].time
            if i < n_events - 1:
                t_next = events[i+1].time
            else:
                t_next = traj.T_max

            dt = t_next - t_curr
            if dt < 0:
                continue

            # Current joint state
            states = events[i].states

            # For each component, accumulate exposure
            for cid, _comp in network.components.items():
                k = states[cid]
                # Compute parent activation vector
                parents = network.parents[cid]
                a = tuple(1 if states[p] in network.components[p].trigger_states else 0 for p in parents)

                key = (k, a)
                if dt > 0:
                    exposures[cid][key] = exposures[cid].get(key, 0.0) + dt

            # Accumulate transition count if there is a next event and it transitioned
            if i < n_events - 1:
                next_ev = events[i+1]
                fired_comp = next_ev.component
                if fired_comp is not None:
                    k = next_ev.from_state
                    l = next_ev.to_state
                    # Parents state BEFORE transition is the current state
                    parents = network.parents[fired_comp]
                    a = tuple(1 if states[p] in network.components[p].trigger_states else 0 for p in parents)

                    key = (k, l, a)
                    counts[fired_comp][key] = counts[fired_comp].get(key, 0) + 1

    return exposures, counts
