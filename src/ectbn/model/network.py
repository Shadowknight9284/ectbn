"""
Network: the directed graph G=(V,E) with all components and dependency weights.

Responsibilities:
  - Store all Component objects
  - Store all theta weight tensors keyed by (source_id, target_id)
  - Compute effective rates given current system state
  - Export parameters for serialization
"""

import numpy as np
from typing import Dict, Tuple, Optional, List
from ectbn.model.component import Component
from ectbn.states.enrichment import broadcast_theta, resolve_context


class Network:
    """
    Directed graph of CTMC components with dependency weights.

    Parameters
    ----------
    (Built incrementally via add_component and add_dependency)

    Attributes
    ----------
    components : dict {str: Component}
        All components keyed by component_id.
    edges : dict {(str, str): np.ndarray}
        Dependency weight tensors keyed by (source_id, target_id).
        theta[(src, tgt)] has shape (m_tgt, m_tgt).
    parents : dict {str: list of str}
        For each component, list of its parent component IDs.
    children : dict {str: list of str}
        For each component, list of its child component IDs.
    """

    def __init__(self):
        """
        Create an empty network; add components and edges afterwards.
        """
        self.components: Dict[str, Component] = {}
        self.edges: Dict[Tuple[str, str], np.ndarray] = {}
        self.parents: Dict[str, List[str]] = {}
        self.children: Dict[str, List[str]] = {}

    def add_component(self, component: Component) -> None:
        """
        Add a component to the network.

        Parameters
        ----------
        component : Component
            A validated Component instance.

        Raises
        ------
        TypeError
            If component is not a Component instance.
        ValueError
            If a component with the same ID already exists.
        """
        if not isinstance(component, Component):
            raise TypeError(
                f"add_component expects a Component instance, got {type(component).__name__}."
            )
        cid = component.component_id
        if cid in self.components:
            raise ValueError(f"Component '{cid}' already exists in network.")
        self.components[cid] = component
        self.parents[cid] = []
        self.children[cid] = []

    def add_dependency(self, source_id: str, target_id: str,
                       theta: np.ndarray) -> None:
        """
        Add a directed dependency edge with weight matrix or 5D coupling tensor.

        Parameters
        ----------
        source_id : str
            ID of the upstream (influencing) component.
        target_id : str
            ID of the downstream (influenced) component.
        theta : np.ndarray
            Weight tensor. Can be:
            - 2D weight matrix of shape (m_target, m_target) for standard trigger-state influence.
              This is converted to a 5D tensor internally by broadcasting.
            - 5D coupling tensor of shape (m_source, m_source, m_target, m_target, m_target).
              No magnitude constraint. Diagonal entries for target state transitions are set to 0.

        Raises
        ------
        ValueError
            If source or target not in network, source == target, an edge
            already exists for this (source_id, target_id) pair, or theta
            shape mismatch.
        """
        if source_id not in self.components:
            raise ValueError(f"Source component '{source_id}' not in network.")
        if target_id not in self.components:
            raise ValueError(f"Target component '{target_id}' not in network.")
        if source_id == target_id:
            raise ValueError(
                f"Self-dependencies are not supported: source and target are both '{source_id}'."
            )
        if (source_id, target_id) in self.edges:
            raise ValueError(
                f"Dependency edge ('{source_id}' -> '{target_id}') already exists. "
                "Calling add_dependency again on the same pair would silently "
                "duplicate the theta contribution to the effective rate."
            )

        theta = broadcast_theta(
            theta, source_id, target_id,
            m_src=self.components[source_id].n_states,
            m_tgt=self.components[target_id].n_states,
            trigger_states=self.components[source_id].trigger_states,
        )

        self.edges[(source_id, target_id)] = theta
        self.parents[target_id].append(source_id)
        self.children[source_id].append(target_id)

    def get_effective_rate(self, target_id: str, k: int, l: int,
                           current_states: Dict[str, int],
                           previous_states: Optional[Dict[str, Optional[int]]] = None,
                           states_at_last_parent_transition: Optional[Dict[Tuple[str, str], int]] = None,
                           t: float = 0.0) -> float:
        """
        Compute the effective transition rate for target_id: k → l.

        Parameters
        ----------
        target_id : str
            Component whose rate is being computed.
        k : int
            Source state (current state of target).
        l : int
            Destination state.
        current_states : dict {str: int}
            Current state of every component in the network.
        previous_states : dict {str: int}, optional
            Previous physical state of components.
        states_at_last_parent_transition : dict {(str, str): int}, optional
            Target state at the moment of each parent's transition, keyed by (parent_id, target_id).
        t : float, optional
            Simulation time, used to select the active generator matrix
            for components with a non-homogeneous Q_schedule (see
            Component.active_Q). Defaults to 0.0, which is exact for
            time-homogeneous components (the common case) regardless of
            the true simulation time, since their Q never changes.

        Returns
        -------
        float
            Effective rate >= 0. Returns 0.0 if Q[k,l] == 0.
        """
        comp = self.components[target_id]
        lambda_base = comp.active_Q(t)[k, l]
        if lambda_base <= 0.0:
            return 0.0

        Theta = 0.0
        for src_id in self.parents[target_id]:
            src_comp = self.components[src_id]
            
            src_prev, src_curr, tgt_at_event = resolve_context(
                src_id, target_id, src_comp, comp, current_states,
                previous_states, states_at_last_parent_transition,
            )

            theta_tensor = self.edges[(src_id, target_id)]
            if theta_tensor.ndim == 2:
                if src_curr in src_comp.trigger_states:
                    Theta += theta_tensor[k, l]
            else:
                Theta += theta_tensor[src_prev, src_curr, tgt_at_event, k, l]

        return lambda_base * np.exp(Theta)

    def get_all_effective_rates(self, current_states: Dict[str, int],
                                previous_states: Optional[Dict[str, Optional[int]]] = None,
                                states_at_last_parent_transition: Optional[Dict[Tuple[str, str], int]] = None,
                                t: float = 0.0) -> Dict:
        """
        All non-zero effective transition rates in a given joint state.

        Parameters
        ----------
        current_states : dict of str to int
            Current state of every component.
        previous_states : dict of str to int or None, optional
            Previous state of components (see :meth:`get_effective_rate`).
        states_at_last_parent_transition : dict of (str, str) to int, optional
            Child state at each parent's last transition, keyed by
            ``(parent_id, child_id)``.
        t : float, optional
            Simulation time, for components with a ``Q_schedule``.

        Returns
        -------
        dict of (str, int, int) to float
            ``(component_id, from_state, to_state) -> rate`` for every rate > 0.
        """
        rate_table = {}
        for cid, comp in self.components.items():
            k = current_states[cid]
            for l in range(comp.n_states):
                if l == k:
                    continue
                r = self.get_effective_rate(
                    cid, k, l, current_states, previous_states, states_at_last_parent_transition, t
                )
                if r > 0.0:
                    rate_table[(cid, k, l)] = r
        return rate_table

    def reset_all(self) -> None:
        """Reset all components to their initial states."""
        for comp in self.components.values():
            comp.reset()

    def get_current_states(self) -> Dict[str, int]:
        """
        Snapshot of every component's current state.

        Returns
        -------
        dict of str to int
            ``component_id -> current_state``.
        """
        return {cid: comp.current_state for cid, comp in self.components.items()}

    def to_dict(self) -> dict:
        """
        Serialize the network's parameters to plain Python types.

        Returns
        -------
        dict
            ``{"components": {...}, "edges": {"src→tgt": theta_as_nested_list}}``,
            readable by :meth:`from_dict`. Couplings are stored in their 5-D form.
        """
        return {
            'components': {
                cid: {
                    'Q': comp.Q.tolist(),
                    'trigger_states': list(comp.trigger_states),
                    'state_labels': comp.state_labels,
                    'initial_state': comp.initial_state,
                    'Q_schedule': (
                        [[t_start, Q_regime.tolist()] for t_start, Q_regime in comp.Q_schedule]
                        if comp.Q_schedule else None
                    ),
                }
                for cid, comp in self.components.items()
            },
            'edges': {
                f'{src}→{tgt}': theta.tolist()
                for (src, tgt), theta in self.edges.items()
            }
        }

    @classmethod
    def from_dict(cls, d: dict) -> 'Network':
        """
        Rebuild a network from the output of :meth:`to_dict`.

        Every component goes through the normal constructor, so its generator
        (and any ``Q_schedule``) is validated again.

        Parameters
        ----------
        d : dict
            Output of :meth:`to_dict`.

        Returns
        -------
        Network
            The reconstructed network.
        """
        net = cls()
        for cid, params in d['components'].items():
            q_schedule = params.get('Q_schedule')
            comp = Component(
                component_id=cid,
                Q=np.array(params['Q']),
                trigger_states=set(params['trigger_states']),
                state_labels=params.get('state_labels'),
                initial_state=params.get('initial_state', 0),
                Q_schedule=(
                    [(t_start, np.array(Q_regime)) for t_start, Q_regime in q_schedule]
                    if q_schedule else None
                ),
            )
            net.add_component(comp)
        for edge_key, theta_list in d['edges'].items():
            src, tgt = edge_key.split('→')
            net.add_dependency(src, tgt, np.array(theta_list))
        return net
