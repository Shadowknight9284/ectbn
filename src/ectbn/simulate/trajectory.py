"""
Trajectory: storage class for a single simulation run.

A Trajectory stores the sequence of Events and provides methods to:
  - Compute component availability (time-average fraction in state 0)
    over [warmup, T_max] only — excluding transient warm-up period.
  - Detect cascade events (model edges only)
  - Export to pandas DataFrame
  - Compute system availability
"""

from dataclasses import dataclass
from typing import List, Optional, Dict, Tuple


@dataclass
class Event:
    """A single state-transition event."""
    time: float
    states: Dict[str, int]                                           # Full system state AFTER this event
    component: Optional[str]                                         # Which component transitioned (None = initial)
    from_state: Optional[int]                                        # State before transition
    to_state: Optional[int]                                          # State after transition
    previous_states: Optional[Dict[str, Optional[int]]] = None      # Enriched previous physical states of components
    states_at_last_parent_transition: Optional[Dict[Tuple[str, str], int]] = None  # target state at parent transition event, keyed by (parent_id, target_id)


@dataclass
class Trajectory:
    """
    A complete simulated trajectory.

    Parameters
    ----------
    events : list of Event
        Chronologically ordered events. First event is always the
        initial state at t=0.
    T_max : float
        Simulation horizon.
    warmup : float
        Warm-up period in time units. Availability statistics are
        accumulated only over [warmup, T_max]. Must satisfy 0 <= warmup < T_max.
        Default 0.0 (no warm-up; statistics cover full [0, T_max]).
    component_ids : list of str
        Ordered list of component IDs.
    """
    events: List[Event]
    T_max: float
    component_ids: List[str]
    warmup: float = 0.0

    def _state_at(self, t: float, component_id: str) -> int:
        """
        Return state of component_id at time t by scanning events up to t.
        Used to determine the initial state of a component at t=warmup.
        """
        state = self.events[0].states[component_id]  # state at t=0
        for event in self.events:
            if event.time > t:
                break
            if event.component == component_id:
                state = event.to_state
        return state

    def to_dataframe(self):
        """
        Convert the trajectory to a table with one row per event.

        Returns
        -------
        pandas.DataFrame
            Columns ``time``, ``component``, ``from_state``, ``to_state`` and one
            ``state_<component_id>`` column per component (the joint state after
            the event). The first row is the initial state at ``t = 0``.
        """
        import pandas as pd
        rows = []
        for ev in self.events:
            row = {
                'time': ev.time,
                'component': ev.component,
                'from_state': ev.from_state,
                'to_state': ev.to_state,
            }
            row.update({f'state_{cid}': ev.states[cid] for cid in self.component_ids})
            rows.append(row)
        return pd.DataFrame(rows)

    def component_availability(self, component_id: str,
                                working_states: Optional[set] = None) -> float:
        """
        Compute time-average availability for one component over [warmup, T_max].

        CHANGED from original: statistics are accumulated over [warmup, T_max]
        rather than [0, T_max], eliminating transient bias from non-stationary
        starting state.

        Parameters
        ----------
        component_id : str
        working_states : set of int, optional
            States counted as "working". Defaults to {0}.

        Returns
        -------
        float
            Fraction of [warmup, T_max] spent in working_states.
        """
        if working_states is None:
            working_states = {0}

        t_start = self.warmup
        duration = self.T_max - self.warmup

        # Determine state at t=warmup by scanning events up to warmup
        prev_t = t_start
        prev_state = self._state_at(t_start, component_id)

        time_working = 0.0

        for event in self.events:
            if event.time <= t_start:
                continue
            if event.time > self.T_max:
                break
            if event.component == component_id:
                if prev_state in working_states:
                    time_working += event.time - prev_t
                prev_t = event.time
                prev_state = event.to_state

        # Account for time after last relevant event until T_max
        if prev_state in working_states:
            time_working += self.T_max - prev_t

        return time_working / duration

    def system_availability(self, working_states_per_comp: Optional[Dict[str, set]] = None) -> float:
        """
        Compute system availability = fraction of [warmup, T_max] ALL components working.

        Parameters
        ----------
        working_states_per_comp : dict {str: set}, optional
            Per-component working states. Defaults to {0} for all.

        Returns
        -------
        float
        """
        if working_states_per_comp is None:
            working_states_per_comp = {cid: {0} for cid in self.component_ids}

        t_start = self.warmup
        duration = self.T_max - self.warmup

        # Collect events in [warmup, T_max]; need state at t_start
        # Build list of (time, states_snapshot) starting from warmup
        checkpoints = []
        # State snapshot at warmup
        state_at_warmup = {cid: self._state_at(t_start, cid) for cid in self.component_ids}
        checkpoints.append((t_start, state_at_warmup))

        for ev in self.events:
            if ev.time <= t_start:
                continue
            if ev.time > self.T_max:
                break
            checkpoints.append((ev.time, ev.states))

        total_system_working = 0.0
        for i in range(len(checkpoints) - 1):
            t_a, states_a = checkpoints[i]
            t_b, _ = checkpoints[i + 1]
            dt = t_b - t_a
            if all(states_a[cid] in working_states_per_comp[cid] for cid in self.component_ids):
                total_system_working += dt

        # Final interval: last checkpoint to T_max
        t_last, states_last = checkpoints[-1]
        dt_final = self.T_max - t_last
        if all(states_last[cid] in working_states_per_comp[cid] for cid in self.component_ids):
            total_system_working += dt_final

        return total_system_working / duration

    def detect_cascades(self, trigger_states: Dict[str, set],
                         valid_edges: Optional[frozenset] = None,
                         time_window: float = 1.0) -> List[dict]:
        """
        Detect cascade events over [warmup, T_max].

        A cascade event for edge (src, tgt) is defined as:
          - src enters a trigger state at time t (within [warmup, T_max])
          - tgt transitions to a HIGHER state within (t, t + time_window]
          - tgt was NOT already in that higher state at time t

        Parameters
        ----------
        trigger_states : dict {str: set}
            For each component, the states that count as "trigger" (e.g., failure).
        valid_edges : frozenset of (str, str), optional
            If provided, only evaluate cascades for these (source, target) pairs.
            Restricts output to model edges only (prevents correlation/causation
            conflation). Strongly recommended.
        time_window : float
            Detection window in time units. Default 1.0 day.

        Returns
        -------
        list of dict with keys:
            source_id, source_time, source_from, source_to,
            target_id, target_time, target_from, target_to, delay
        """
        cascades = []

        # Filter trigger events to [warmup, T_max]
        trigger_events = [
            ev for ev in self.events
            if ev.component is not None
            and ev.time >= self.warmup
            and ev.to_state in trigger_states.get(ev.component, set())
            and (ev.from_state is None or ev.from_state not in trigger_states.get(ev.component, set()))
        ]

        for source_ev in trigger_events:
            for target_ev in self.events:
                if target_ev.component is None:
                    continue
                if target_ev.component == source_ev.component:
                    continue
                delay = target_ev.time - source_ev.time
                if delay <= 0 or delay > time_window:
                    continue
                # Only degradation transitions count
                if target_ev.to_state <= target_ev.from_state:
                    continue
                # Filter to valid model edges if provided
                if valid_edges is not None:
                    if (source_ev.component, target_ev.component) not in valid_edges:
                        continue
                cascades.append({
                    'source_id': source_ev.component,
                    'source_time': source_ev.time,
                    'source_from': source_ev.from_state,
                    'source_to': source_ev.to_state,
                    'target_id': target_ev.component,
                    'target_time': target_ev.time,
                    'target_from': target_ev.from_state,
                    'target_to': target_ev.to_state,
                    'delay': delay,
                })
        return cascades


class CompactTrajectory(Trajectory):
    """
    A trajectory stored as arrays, as produced by the compiled backend.

    It holds one row per transition (time, component, from-state, to-state)
    plus the initial joint state, about 16 bytes per event, instead of a full
    copy of the joint and enriched state per event. ``events`` is built from
    the arrays the first time it is accessed and then cached, so every
    :class:`Trajectory` method works unchanged; the estimators in
    :mod:`ectbn.learn.params` read the arrays directly when the compiled
    backend is installed.

    Parameters
    ----------
    initial_states : numpy.ndarray of int
        State of each component at ``t = 0``, in ``component_ids`` order.
    times : numpy.ndarray of float
        Transition times, non-decreasing.
    components : numpy.ndarray of int
        Index into ``component_ids`` of the component that moved.
    from_states, to_states : numpy.ndarray of int
        Its state before and after the transition.
    T_max : float
        End of the observation window.
    component_ids : list of str
        Component order.
    edges : list of (str, str)
        The network's edges, ``(parent, child)``; needed to rebuild
        ``Event.states_at_last_parent_transition``.
    warmup : float
        As in :class:`Trajectory`.
    """

    def __init__(self, initial_states, times, components, from_states, to_states,
                 T_max, component_ids, edges, warmup=0.0):
        import numpy as np

        self.initial_states = np.asarray(initial_states, dtype=np.int32)
        self.times = np.asarray(times, dtype=np.float64)
        self.components = np.asarray(components, dtype=np.int32)
        self.from_states = np.asarray(from_states, dtype=np.int32)
        self.to_states = np.asarray(to_states, dtype=np.int32)
        self.T_max = T_max
        self.component_ids = list(component_ids)
        self.edges = list(edges)
        self.warmup = warmup
        self._events: Optional[List[Event]] = None

    @classmethod
    def from_trajectory(cls, trajectory: Trajectory, edges) -> "CompactTrajectory":
        """
        Compact form of any trajectory.

        Parameters
        ----------
        trajectory : Trajectory
            Its first event is the initial state; every later event must
            record ``component``, ``from_state`` and ``to_state``.
        edges : iterable of (str, str)
            The network's edges (``list(network.edges)``).

        Returns
        -------
        CompactTrajectory
            Built from the transitions alone: its previous states and
            child-state-at-parent-change values are replayed from them, as
            the simulators define them, not copied from ``trajectory``.
        """
        ids = list(trajectory.component_ids)
        index = {c: i for i, c in enumerate(ids)}
        moves = trajectory.events[1:]
        if any(ev.component is None for ev in moves):
            raise ValueError("every event after the first must record a component transition")
        return cls(
            initial_states=[trajectory.events[0].states[c] for c in ids],
            times=[ev.time for ev in moves],
            components=[index[ev.component] for ev in moves],
            from_states=[ev.from_state for ev in moves],
            to_states=[ev.to_state for ev in moves],
            T_max=trajectory.T_max, component_ids=ids, edges=list(edges), warmup=trajectory.warmup,
        )

    def _state_at(self, t: float, component_id: str) -> int:
        import numpy as np

        i = self.component_ids.index(component_id)
        n_upto = int(np.searchsorted(self.times, t, side="right"))
        hits = np.flatnonzero(self.components[:n_upto] == i)
        return int(self.to_states[hits[-1]]) if len(hits) else int(self.initial_states[i])

    @property
    def n_events(self) -> int:
        """Number of transitions (``len(events) - 1``)."""
        return len(self.times)

    @property
    def events(self) -> List[Event]:
        """The trajectory as :class:`Event` objects, identical in form to the Python simulator's."""
        if self._events is None:
            self._events = self._build_events()
        return self._events

    def _build_events(self) -> List[Event]:
        ids = self.component_ids
        states = {cid: s for cid, s in zip(ids, self.initial_states.tolist())}
        previous: Dict[str, Optional[int]] = {cid: None for cid in ids}
        tgt_at = {(s, t): states[t] for (s, t) in self.edges}
        children: Dict[str, List[str]] = {cid: [] for cid in ids}
        for s, t in self.edges:
            children[s].append(t)
        events = [Event(time=0.0, states=dict(states), component=None, from_state=None, to_state=None,
                        previous_states=dict(previous), states_at_last_parent_transition=dict(tgt_at))]
        for t, c, f, to in zip(self.times.tolist(), self.components.tolist(),
                               self.from_states.tolist(), self.to_states.tolist()):
            cid = ids[c]
            previous[cid] = f
            states[cid] = to
            for ch in children[cid]:
                tgt_at[(cid, ch)] = states[ch]
            events.append(Event(time=t, states=dict(states), component=cid, from_state=f, to_state=to,
                                previous_states=dict(previous), states_at_last_parent_transition=dict(tgt_at)))
        return events

    def __repr__(self) -> str:
        return (f"CompactTrajectory(n_events={self.n_events}, T_max={self.T_max}, "
                f"warmup={self.warmup}, components={len(self.component_ids)})")

    __eq__ = object.__eq__
    __hash__ = object.__hash__
