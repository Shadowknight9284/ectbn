"""
Component: a single node in the CTMC network.

A Component stores:
  - Its baseline generator matrix Q
  - Its trigger state set T
  - Its current state (mutable during simulation)
  - Its state labels (optional, for readability)
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class Component:
    """
    A single component in the CTMC network.

    Parameters
    ----------
    component_id : str
        Unique identifier (e.g., 'G1', 'T1').
    Q : np.ndarray, shape (m, m)
        Baseline generator matrix. Must satisfy:
        - Off-diagonal entries >= 0
        - Row sums == 0
        Validated on construction.
    trigger_states : set of int
        States that activate this component's influence on its children.
        Typically {1} for a 2-state component (failed state).
    state_labels : list of str, optional
        Human-readable labels for states, e.g. ['working', 'failed'].
        If None, defaults to ['state_0', 'state_1', ...].
    initial_state : int, optional
        Starting state for simulation. Defaults to 0.
    Q_schedule : list of (float, np.ndarray), optional
        Piecewise-constant time-varying generator overrides, for
        non-homogeneous simulation. Each entry (t_start, Q_regime) means: from t_start
        onward (until the next entry's t_start, or indefinitely for the
        last entry), the component's active generator is Q_regime
        instead of the baseline Q. t_start values must be strictly
        increasing and > 0 (the baseline Q already covers [0, first
        t_start)). Each Q_regime is validated as a proper generator of
        the same shape as Q. Defaults to None (time-homogeneous, the
        original behavior - Q is used for the entire simulation).

    Attributes
    ----------
    n_states : int
        Number of states (= Q.shape[0]).
    current_state : int
        Mutable state used during simulation. Reset by simulator.

    Examples
    --------
    >>> import numpy as np
    >>> Q = np.array([[-0.05, 0.05], [0.5, -0.5]])
    >>> comp = Component('G1', Q, trigger_states={1})
    >>> comp.n_states
    2
    >>> comp.is_in_trigger_state()
    False
    """

    component_id: str
    Q: np.ndarray
    trigger_states: set[int]
    state_labels: list[str] | None = None
    initial_state: int = 0
    Q_schedule: list[tuple[float, np.ndarray]] | None = None

    def __post_init__(self):
        """Validate ``Q``, the trigger states and any ``Q_schedule``; set the initial state."""
        self.Q = np.array(self.Q, dtype=float)
        self.n_states = self.Q.shape[0]
        self.current_state = self.initial_state
        self.previous_state = None
        self.state_at_last_parent_transition = {}  # dict mapping parent_id -> target_state_at_event
        if self.state_labels is None:
            self.state_labels = [f'state_{i}' for i in range(self.n_states)]
        # Validate on construction
        from ectbn.model.validators import validate_generator
        validate_generator(self.Q, component_id=self.component_id)

        prefix = f"Component '{self.component_id}': "
        if isinstance(self.trigger_states, (str, int, np.integer)) or any(
            isinstance(s, str) for s in self.trigger_states
        ):
            raise ValueError(
                f"{prefix}trigger_states must be a set of state numbers, such as {{1}}, got {self.trigger_states!r}."
            )
        if len(self.state_labels) != self.n_states:
            raise ValueError(f"{prefix}{len(self.state_labels)} state_labels given for {self.n_states} states.")
        if not isinstance(self.initial_state, (int, np.integer)) or not 0 <= self.initial_state < self.n_states:
            raise ValueError(
                f"{prefix}initial_state must be a state number from 0 to {self.n_states - 1}, "
                f"got {self.initial_state!r}."
            )

        invalid_trigger_states = {s for s in self.trigger_states if not (0 <= s < self.n_states)}
        if invalid_trigger_states:
            raise ValueError(
                f"Component '{self.component_id}': trigger_states {sorted(invalid_trigger_states)} "
                f"out of range for {self.n_states}-state component (valid range: 0..{self.n_states - 1})."
            )

        if self.Q_schedule is not None:
            validated_schedule = []
            prev_t = 0.0
            for t_start, Q_regime in self.Q_schedule:
                if t_start <= prev_t:
                    raise ValueError(
                        f"Component '{self.component_id}': Q_schedule t_start values must be "
                        f"strictly increasing and > 0, got t_start={t_start} after {prev_t}."
                    )
                Q_regime = np.array(Q_regime, dtype=float)
                if Q_regime.shape != self.Q.shape:
                    raise ValueError(
                        f"Component '{self.component_id}': Q_schedule entry at t_start={t_start} "
                        f"has shape {Q_regime.shape}, expected {self.Q.shape} to match baseline Q."
                    )
                validate_generator(Q_regime, component_id=f"{self.component_id} (Q_schedule@{t_start})")
                validated_schedule.append((t_start, Q_regime))
                prev_t = t_start
            self.Q_schedule = validated_schedule

    def active_Q(self, t: float) -> np.ndarray:
        """
        Return the generator matrix in force at time ``t``.

        Parameters
        ----------
        t : float
            Simulation time.

        Returns
        -------
        numpy.ndarray
            The last ``Q_schedule`` regime whose start time is ``<= t``, or the
            baseline ``Q`` if there is no schedule or ``t`` precedes it.
        """
        if not self.Q_schedule:
            return self.Q
        active = self.Q
        for t_start, Q_regime in self.Q_schedule:
            if t >= t_start:
                active = Q_regime
            else:
                break
        return active

    def is_in_trigger_state(self) -> bool:
        """
        Whether the component's current state is a trigger state.

        Returns
        -------
        bool
            ``True`` if ``current_state`` is in ``trigger_states``.
        """
        return self.current_state in self.trigger_states

    def get_label(self, state: int) -> str:
        """
        Human-readable label of a state.

        Parameters
        ----------
        state : int
            State index.

        Returns
        -------
        str
            The label from ``state_labels``.
        """
        return self.state_labels[state]

    def reset(self):
        """Reset enriched state variables to initial values (called before each simulation run)."""
        self.current_state = self.initial_state
        self.previous_state = None
        self.state_at_last_parent_transition = {}

    def __repr__(self):
        """Return a short summary: id, number of states and trigger states."""
        return (f"Component(id={self.component_id!r}, "
                f"n_states={self.n_states}, "
                f"current_state={self.get_label(self.current_state)!r}, "
                f"previous_state={self.previous_state!r})")
