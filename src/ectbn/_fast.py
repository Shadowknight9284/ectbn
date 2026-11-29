"""
Bridge to the optional compiled backend (the ``ectbn-fast`` package).

``ectbn-fast`` only has array-level kernels. This module converts a
:class:`~ectbn.model.network.Network` to those arrays, runs the compiled
simulator or the sufficient-statistic replay, and converts the results back
to the same Python objects the pure-Python code returns.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

_API_VERSION = 1

#: Replay modes of ``ectbn_fast.replay_stats``.
MODE_ACTIVATION, MODE_STATES, MODE_PREV_STATE, MODE_TGT_AT_EVENT = 0, 1, 2, 3


def load():
    """
    Import the compiled backend.

    Returns
    -------
    module
        ``ectbn_fast``.

    Raises
    ------
    ImportError
        If ``ectbn-fast`` is not installed or was built for another version
        of this bridge.
    """
    try:
        import ectbn_fast
    except ImportError as exc:
        raise ImportError(
            "backend='cpp' needs the optional compiled add-on: pip install 'ectbn[fast]'"
        ) from exc
    if getattr(ectbn_fast, "API_VERSION", None) != _API_VERSION:
        raise ImportError(
            f"ectbn-fast {getattr(ectbn_fast, '__version__', '?')} has API version "
            f"{getattr(ectbn_fast, 'API_VERSION', '?')}; this ectbn needs {_API_VERSION}."
        )
    return ectbn_fast


def available() -> bool:
    """
    Whether the compiled backend can be used.

    Returns
    -------
    bool
        ``True`` if ``ectbn-fast`` imports and matches this version of ectbn.
    """
    try:
        load()
    except ImportError:
        return False
    return True


class CompiledNetwork:
    """
    A network converted to the flat arrays of the compiled backend.

    Parameters
    ----------
    network : ectbn.Network
        The network. Later changes to it are not reflected; convert again.

    Attributes
    ----------
    net : ectbn_fast.Net
        The compiled network.
    component_ids : list of str
        Component order (that of ``network.components``).
    edges : list of (str, str)
        Edge order (that of ``network.edges``).
    """

    def __init__(self, network):
        fast = load()
        ids = list(network.components)
        index = {cid: i for i, cid in enumerate(ids)}
        edges = list(network.edges)
        edge_index = {e: i for i, e in enumerate(edges)}

        m = np.array([network.components[c].n_states for c in ids], dtype=np.int32)
        init = np.array([network.components[c].initial_state for c in ids], dtype=np.int32)

        q_parts, q_off, offset = [], [], 0
        for c in ids:
            Q = np.ascontiguousarray(network.components[c].Q, dtype=np.float64)
            q_parts.append(Q.ravel())
            q_off.append(offset)
            offset += Q.size
        sched_ptr, sched_t, sched_q_off = [0], [], []
        for c in ids:
            for t_start, Q_regime in network.components[c].Q_schedule or []:
                Q_regime = np.ascontiguousarray(Q_regime, dtype=np.float64)
                q_parts.append(Q_regime.ravel())
                sched_t.append(float(t_start))
                sched_q_off.append(offset)
                offset += Q_regime.size
            sched_ptr.append(len(sched_t))

        th_parts, th_off, offset = [], [], 0
        for (s, t) in edges:
            theta = np.ascontiguousarray(network.edges[(s, t)], dtype=np.float64)
            ms, mt = network.components[s].n_states, network.components[t].n_states
            if theta.shape != (ms, ms, mt, mt, mt):
                raise ValueError(
                    f"Edge ({s!r} -> {t!r}): theta has shape {theta.shape}, expected the 5D "
                    f"shape {(ms, ms, mt, mt, mt)} that Network.add_dependency stores."
                )
            th_parts.append(theta.ravel())
            th_off.append(offset)
            offset += theta.size

        par_ptr, par_src, par_edge = [0], [], []
        ch_ptr, ch_tgt, ch_edge = [0], [], []
        for c in ids:
            for p in network.parents[c]:
                par_src.append(index[p])
                par_edge.append(edge_index[(p, c)])
            par_ptr.append(len(par_src))
            for ch in network.children[c]:
                ch_tgt.append(index[ch])
                ch_edge.append(edge_index[(c, ch)])
            ch_ptr.append(len(ch_tgt))

        trig, trig_off = [], []
        for c in ids:
            comp = network.components[c]
            trig_off.append(len(trig))
            trig.extend(1 if s in comp.trigger_states else 0 for s in range(comp.n_states))

        def arr(values, dtype):
            return np.ascontiguousarray(np.asarray(values, dtype=dtype))

        self.net = fast.Net(
            m=m, init=init,
            q=arr(np.concatenate(q_parts), np.float64), q_off=arr(q_off, np.int64),
            sched_ptr=arr(sched_ptr, np.int64), sched_t=arr(sched_t, np.float64),
            sched_q_off=arr(sched_q_off, np.int64),
            par_ptr=arr(par_ptr, np.int64), par_src=arr(par_src, np.int32), par_edge=arr(par_edge, np.int32),
            ch_ptr=arr(ch_ptr, np.int64), ch_tgt=arr(ch_tgt, np.int32), ch_edge=arr(ch_edge, np.int32),
            e_src=arr([index[s] for s, _ in edges], np.int32), e_tgt=arr([index[t] for _, t in edges], np.int32),
            th=arr(np.concatenate(th_parts) if th_parts else [], np.float64), th_off=arr(th_off, np.int64),
            trig=arr(trig, np.uint8), trig_off=arr(trig_off, np.int64),
        )
        self.component_ids = ids
        self.edges = edges
        self._index = index


def _seed_to_uint64(seed: Optional[int]) -> int:
    """A 64-bit seed for the compiled RNG; fresh OS entropy when ``seed`` is None."""
    if seed is None:
        return int(np.random.SeedSequence().generate_state(1, dtype=np.uint64)[0])
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    # SeedSequence mixes seeds of any size into 64 bits, so nearby seeds give
    # unrelated streams.
    return int(np.random.SeedSequence(seed).generate_state(1, dtype=np.uint64)[0])


def _initial_states(compiled: CompiledNetwork, network, s0: Optional[Dict[str, int]]) -> np.ndarray:
    if s0 is None:
        return np.array([network.components[c].initial_state for c in compiled.component_ids], dtype=np.int32)
    missing = [c for c in compiled.component_ids if c not in s0]
    if missing:
        raise ValueError(f"s0 must give a state for every component; missing {missing}")
    return np.array([s0[c] for c in compiled.component_ids], dtype=np.int32)


def simulate(network, T_max: float, warmup: float, s0, seed, max_events: int):
    """
    Run the compiled simulator; see :func:`ectbn.simulate_gillespie`.

    Returns
    -------
    CompactTrajectory
        The trajectory and whether it was truncated by ``max_events``.
    bool
        ``True`` if ``max_events`` was reached before ``T_max``.
    """
    from ectbn.simulate.trajectory import CompactTrajectory

    compiled = CompiledNetwork(network)
    initial = _initial_states(compiled, network, s0)
    times, comps, froms, tos, t_end, truncated = load().simulate(
        compiled.net, initial, float(T_max), int(max_events), _seed_to_uint64(seed)
    )
    traj = CompactTrajectory(
        initial_states=initial, times=times, components=comps, from_states=froms, to_states=tos,
        T_max=float(t_end), warmup=warmup, component_ids=compiled.component_ids, edges=compiled.edges,
    )
    _leave_network_in_final_state(network, traj)
    return traj, bool(truncated)


def simulate_many(network, T_max: float, seeds, n_threads: int = 1, warmup: float = 0.0,
                  s0=None, max_events: int = 10_000_000):
    """
    Independent compiled-backend trajectories, one per seed, on several threads.

    Parameters
    ----------
    network : ectbn.Network
        Not modified (unlike :func:`ectbn.simulate_gillespie`).
    T_max, warmup, s0, max_events
        As in :func:`ectbn.simulate_gillespie`.
    seeds : sequence of int
        One seed per trajectory. Trajectory ``i`` equals
        ``simulate_gillespie(..., seed=seeds[i], backend="cpp")`` whatever
        ``n_threads`` is.
    n_threads : int
        Worker threads.

    Returns
    -------
    list of CompactTrajectory

    Raises
    ------
    RuntimeError
        If a trajectory reaches ``max_events`` inside the warm-up.

    Warns
    -----
    SimulationTruncatedWarning
        Once per trajectory that reaches ``max_events`` before ``T_max``.
    """
    from ectbn.simulate.gillespie import _warn_truncated
    from ectbn.simulate.trajectory import CompactTrajectory

    if not (0.0 <= warmup < T_max):
        raise ValueError(f"warmup must satisfy 0 <= warmup < T_max, got warmup={warmup}, T_max={T_max}")
    compiled = CompiledNetwork(network)
    initial = _initial_states(compiled, network, s0)
    results = load().simulate_many(compiled.net, initial, float(T_max), int(max_events),
                                   [_seed_to_uint64(s) for s in seeds], int(n_threads))
    out = []
    for times, comps, froms, tos, t_end, truncated in results:
        if truncated:
            _warn_truncated(t_end, T_max, warmup, max_events)
        out.append(CompactTrajectory(
            initial_states=initial, times=times, components=comps, from_states=froms, to_states=tos,
            T_max=float(t_end), warmup=warmup, component_ids=compiled.component_ids, edges=compiled.edges,
        ))
    return out


def _leave_network_in_final_state(network, traj) -> None:
    # The Python simulator leaves each Component's mutable fields at their
    # final values; do the same so code that inspects them sees no difference.
    ids = traj.component_ids
    position = {cid: i for i, cid in enumerate(ids)}
    comps = np.asarray(traj.components)
    order = np.argsort(comps, kind="stable")          # firings grouped by component, in time order
    starts = np.searchsorted(comps[order], np.arange(len(ids) + 1))
    firings = {c: order[starts[i]:starts[i + 1]] for i, c in enumerate(ids)}

    def state_after(cid, upto):
        """State of ``cid`` just after event ``upto`` (-1: at t = 0)."""
        pos = firings[cid]
        j = np.searchsorted(pos, upto, side="right") - 1
        return int(traj.to_states[pos[j]]) if j >= 0 else int(traj.initial_states[position[cid]])

    for cid in ids:
        comp = network.components[cid]
        pos = firings[cid]
        comp.current_state = state_after(cid, len(comps))
        comp.previous_state = int(traj.from_states[pos[-1]]) if len(pos) else None
        tgt_at = {}
        for parent in network.parents[cid]:
            p_pos = firings[parent]
            tgt_at[parent] = state_after(cid, int(p_pos[-1]) if len(p_pos) else -1)
        comp.state_at_last_parent_transition = tgt_at


def replay_stats(network, trajectories, mode: int, edge: Optional[Tuple[str, str]] = None):
    """
    Exposures and counts from compact trajectories, computed by the compiled backend.

    Parameters
    ----------
    network : ectbn.Network
    trajectories : list of CompactTrajectory
        Must have the network's component order.
    mode : int
        One of the ``MODE_*`` constants.
    edge : (str, str), optional
        The edge, for the two edge modes.

    Returns
    -------
    exposures, counts : list of (int, tuple, float or int)
        ``(slot, key, value)``; ``slot`` is a component index (edge modes: 0)
        and ``key`` is ``(k, ...)`` for exposures and ``(k, l, ...)`` for counts.
    """
    compiled = CompiledNetwork(network)
    for traj in trajectories:
        if list(traj.component_ids) != compiled.component_ids:
            raise ValueError("trajectory component order differs from the network's")
    edge_idx = compiled.edges.index(edge) if edge is not None else -1
    packed = [
        (np.ascontiguousarray(t.initial_states, dtype=np.int32), t.times, t.components, t.from_states,
         t.to_states, float(t.T_max))
        for t in trajectories
    ]
    exposure, count = load().replay_stats(compiled.net, packed, mode, edge_idx)
    return ([(slot, tuple(key), value) for slot, key, value in exposure],
            [(slot, tuple(key), value) for slot, key, value in count])


def use_compiled_stats(trajectories) -> bool:
    """Whether every trajectory is compact and the compiled backend is available."""
    from ectbn.simulate.trajectory import CompactTrajectory

    return (len(trajectories) > 0
            and all(isinstance(t, CompactTrajectory) for t in trajectories)
            and available())
