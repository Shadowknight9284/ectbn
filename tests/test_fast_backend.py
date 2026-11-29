"""
The compiled backend (ectbn-fast) against the Python code and exact results.

* Simulator: its random stream differs from NumPy's, so it is checked in
  distribution: chi-square tests against exact transient distributions
  (``expm`` of the amalgamated or enriched generator, and a piecewise product
  for a Q_schedule), each with a power check that a slightly wrong model is
  rejected by the same data.
* Sufficient statistics: on the same trajectories, the compiled replay must
  give the same keys and counts as the Python functions, and exposures equal
  to rounding.
* Compact trajectories: their Event lists match the Python simulator's form.
"""
import warnings

import numpy as np
import pytest

pytest.importorskip("ectbn_fast")

from ectbn import Component, Network, simulate_gillespie  # noqa: E402
from ectbn import _fast  # noqa: E402
from ectbn.inference import amalgamated_generator, initial_state_index, transient_distribution  # noqa: E402
from ectbn.learn.params import (  # noqa: E402
    compute_exposures_and_counts,
    compute_exposures_and_counts_by_prev_state,
    compute_exposures_and_counts_by_tgt_at_event,
    estimate_cims,
)
from ectbn.simulate import CompactTrajectory, SimulationTruncatedWarning, Trajectory  # noqa: E402

from tests.test_ctbn import (  # noqa: E402
    N_RUNS,
    P_MIN,
    _exact_current_state_dists,
    _min_chi2_pvalue,
    enriched_pair,
    plain_ctbn,
)


def _counts_at_times(trajs, comp_ids, times):
    counts = [dict() for _ in times]
    for traj in trajs:
        for i, t in enumerate(times):
            s = tuple(traj._state_at(t, c) for c in comp_ids)
            counts[i][s] = counts[i].get(s, 0) + 1
    return counts


def _cpp_counts(net, times, seed):
    trajs = _fast.simulate_many(net, T_max=max(times) + 1e-9, seeds=range(seed, seed + N_RUNS), n_threads=4)
    return _counts_at_times(trajs, list(net.components), times)


# --- Simulator: exact distributions ------------------------------------------------

def test_cpp_marginals_match_expm_of_the_amalgamated_generator():
    times = [0.5, 2.0, 6.0]
    counts = _cpp_counts(plain_ctbn(), times, seed=100)
    assert _min_chi2_pvalue(_exact_current_state_dists(plain_ctbn(), times), counts, N_RUNS) > P_MIN
    wrong = plain_ctbn()
    wrong.edges[("A", "B")][:, 1, :, 0, 1] = 0.5   # true value 0.6
    assert _min_chi2_pvalue(_exact_current_state_dists(wrong, times), counts, N_RUNS) < P_MIN


def test_cpp_marginals_match_expm_of_the_enriched_generator():
    times = [1.0, 3.0, 8.0]
    counts = _cpp_counts(enriched_pair(), times, seed=200)
    assert _min_chi2_pvalue(_exact_current_state_dists(enriched_pair(), times), counts, N_RUNS) > P_MIN
    wrong = enriched_pair()
    wrong.edges[("P", "C")][0, 2, :, 0, 1] = 2.0   # true value 2.5
    assert _min_chi2_pvalue(_exact_current_state_dists(wrong, times), counts, N_RUNS) < P_MIN


def both_axes():
    """Coupling depends on the parent's previous state and on the child's state at
    the parent's last change; the parent starts outside state 0."""
    QP = np.array([[-0.6, 0.4, 0.2], [0.5, -0.8, 0.3], [0.7, 0.2, -0.9]])
    QC = np.array([[-0.3, 0.2, 0.1], [0.4, -0.6, 0.2], [0.5, 0.3, -0.8]])
    theta = np.zeros((3, 3, 3, 3, 3))
    theta[:, 2, 0, 0, 1] = 1.5     # parent in 2, child was in 0 when the parent moved
    theta[:, 2, 1, 0, 1] = -1.0    # ... child was in 1
    theta[1, 2, :, 1, 2] += 1.2    # parent came to 2 from 1
    theta[0, 1, :, 2, 0] = -0.8
    net = Network()
    net.add_component(Component("P", QP, trigger_states={2}, initial_state=1))
    net.add_component(Component("C", QC, trigger_states={2}))
    net.add_dependency("P", "C", theta)
    return net


@pytest.mark.parametrize("backend", ["cpp", "python"])
def test_marginals_match_expm_with_both_enrichment_axes(backend):
    times = [0.7, 2.0, 5.0]
    net = both_axes()
    if backend == "cpp":
        trajs = _fast.simulate_many(net, T_max=max(times) + 1e-9, seeds=range(400, 400 + N_RUNS), n_threads=4)
    else:
        trajs = (simulate_gillespie(net, T_max=max(times) + 1e-9, seed=400 + r) for r in range(N_RUNS))
    counts = _counts_at_times(trajs, list(net.components), times)
    assert _min_chi2_pvalue(_exact_current_state_dists(net, times), counts, N_RUNS) > P_MIN
    # Power: the same data reject the model with either axis removed.
    no_tgt_axis = both_axes()
    no_tgt_axis.edges[("P", "C")][:, 2, :, 0, 1] = 1.5
    assert _min_chi2_pvalue(_exact_current_state_dists(no_tgt_axis, times), counts, N_RUNS) < P_MIN
    no_prev_axis = both_axes()
    theta = no_prev_axis.edges[("P", "C")]
    theta[:, 2, :, 1, 2] = theta[1, 2, :, 1, 2]
    assert _min_chi2_pvalue(_exact_current_state_dists(no_prev_axis, times), counts, N_RUNS) < P_MIN


T_SWITCH = 1.5


def _scheduled(QB_late):
    """A -> B; B's generator switches to QB_late at T_SWITCH."""
    QB = np.array([[-0.2, 0.2], [0.8, -0.8]])
    net = Network()
    net.add_component(Component("A", np.array([[-0.3, 0.3], [1.0, -1.0]]), trigger_states={1}))
    net.add_component(Component("B", QB, trigger_states={1}, Q_schedule=[(T_SWITCH, QB_late)]))
    net.add_dependency("A", "B", np.array([[0.0, 0.6], [0.0, 0.0]]))
    return net


def _regime(net, use_late):
    """The time-homogeneous network in force before (or after) the switch."""
    out = Network()
    for cid, comp in net.components.items():
        Q = comp.Q_schedule[0][1] if (use_late and comp.Q_schedule) else comp.Q
        out.add_component(Component(cid, Q, trigger_states=comp.trigger_states))
    for (s, t), theta in net.edges.items():
        out.add_dependency(s, t, theta.copy())
    return out


def _exact_scheduled(net, times):
    """p(t) = p0 expm(Q_early min(t, T_SWITCH)) expm(Q_late (t - T_SWITCH)+)."""
    Q1, states, ids = amalgamated_generator(_regime(net, False))
    Q2, states2, _ = amalgamated_generator(_regime(net, True))
    assert states == states2
    p0 = np.zeros(len(states))
    p0[initial_state_index(net, states, ids)] = 1.0
    p_switch = transient_distribution(Q1, p0, T_SWITCH)
    dists = []
    for t in times:
        p = transient_distribution(Q1, p0, t) if t <= T_SWITCH else transient_distribution(Q2, p_switch, t - T_SWITCH)
        dists.append(dict(zip(states, p)))
    return dists


@pytest.mark.parametrize("backend", ["cpp", "python"])
def test_q_schedule_marginals_match_the_piecewise_exact_distribution(backend):
    late = np.array([[-1.2, 1.2], [0.4, -0.4]])
    times = [1.0, 2.0, 4.0]
    net = _scheduled(late)
    if backend == "cpp":
        trajs = _fast.simulate_many(net, T_max=max(times) + 1e-9, seeds=range(300, 300 + N_RUNS), n_threads=4)
    else:
        trajs = (simulate_gillespie(net, T_max=max(times) + 1e-9, seed=300 + r) for r in range(N_RUNS))
    counts = _counts_at_times(trajs, list(net.components), times)
    assert _min_chi2_pvalue(_exact_scheduled(net, times), counts, N_RUNS) > P_MIN
    wrong = _scheduled(np.array([[-1.0, 1.0], [0.4, -0.4]]))   # B's late failure rate 1.0, true 1.2
    assert _min_chi2_pvalue(_exact_scheduled(wrong, times), counts, N_RUNS) < P_MIN


# --- Simulator: behaviour ----------------------------------------------------------

def test_same_seed_same_trajectory_and_threads_do_not_matter():
    net = plain_ctbn()
    a = simulate_gillespie(net, T_max=500.0, seed=5, backend="cpp")
    b = simulate_gillespie(net, T_max=500.0, seed=5, backend="cpp")
    np.testing.assert_array_equal(a.times, b.times)
    np.testing.assert_array_equal(a.components, b.components)
    batch = _fast.simulate_many(net, T_max=500.0, seeds=[4, 5, 6], n_threads=3)
    np.testing.assert_array_equal(batch[1].times, a.times)
    np.testing.assert_array_equal(batch[1].to_states, a.to_states)
    assert not np.array_equal(batch[0].times[:5], a.times[:5])


def test_truncation_matches_the_python_contract():
    net = plain_ctbn()
    with pytest.warns(SimulationTruncatedWarning):
        traj = simulate_gillespie(net, T_max=1e6, seed=1, max_events=50, backend="cpp")
    assert traj.n_events == 50 and traj.T_max == traj.times[-1]
    with pytest.raises(RuntimeError):
        simulate_gillespie(net, T_max=1e6, warmup=1e5, seed=1, max_events=50, backend="cpp")


def test_absorbing_state_stops_without_truncation():
    net = Network()
    net.add_component(Component("A", np.array([[-1.0, 1.0], [0.0, 0.0]]), trigger_states={1}))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        traj = simulate_gillespie(net, T_max=100.0, seed=2, backend="cpp")
    assert traj.n_events == 1 and traj.T_max == 100.0


def test_s0_and_bad_arguments():
    net = plain_ctbn()
    traj = simulate_gillespie(net, T_max=50.0, s0={"A": 1, "B": 0, "C": 2}, seed=3, backend="cpp")
    assert traj.events[0].states == {"A": 1, "B": 0, "C": 2}
    with pytest.raises(ValueError, match="every component"):
        simulate_gillespie(net, T_max=50.0, s0={"A": 1}, seed=3, backend="cpp")
    with pytest.raises(ValueError, match="backend"):
        simulate_gillespie(net, T_max=50.0, backend="fortran")


def test_network_is_left_in_its_final_state_like_the_python_simulator():
    net = enriched_pair()
    traj = simulate_gillespie(net, T_max=300.0, seed=9, backend="cpp")
    last = traj.events[-1]
    for cid, comp in net.components.items():
        assert comp.current_state == last.states[cid]
        assert comp.previous_state == last.previous_states[cid]
        for parent in net.parents[cid]:
            assert comp.state_at_last_parent_transition[parent] == last.states_at_last_parent_transition[(parent, cid)]


# --- Compact trajectories ------------------------------------------------------------

def _scheduled_with_enrichment():
    net = _scheduled(np.array([[-1.2, 1.2], [0.4, -0.4]]))
    QC = np.array([[-0.25, 0.25, 0.0], [0.3, -0.5, 0.2], [0.9, 0.0, -0.9]])
    net.add_component(Component("C", QC, trigger_states={2}, initial_state=1))
    theta = np.zeros((2, 2, 3, 3, 3))
    theta[0, 1, 1, 1, 2] = 1.1
    theta[1, 0, :, 0, 1] = -0.7
    net.add_dependency("B", "C", theta)
    net.add_dependency("A", "C", np.array([[0.0, 0.5, 0.0], [0.0, 0.0, 0.3], [0.0, 0.0, 0.0]]))
    return net


@pytest.mark.parametrize("make", [plain_ctbn, enriched_pair, both_axes, _scheduled_with_enrichment])
def test_compact_round_trip_reproduces_python_events(make):
    # Python-simulated events -> compact arrays -> rebuilt events must equal the
    # original, including the enriched fields, which are replayed, not copied.
    net = make()
    traj = simulate_gillespie(net, T_max=400.0, seed=21)
    compact = CompactTrajectory.from_trajectory(traj, list(net.edges))
    assert compact.events == traj.events
    for t in (0.0, 17.3, 399.0):
        for cid in net.components:
            assert compact._state_at(t, cid) == traj._state_at(t, cid)
    assert compact.component_availability(list(net.components)[0]) == traj.component_availability(list(net.components)[0])


# --- Sufficient statistics: compiled replay == Python ---------------------------------

def _python_view(traj):
    """The same trajectory as a plain Trajectory, so the Python code path runs."""
    return Trajectory(events=traj.events, T_max=traj.T_max, component_ids=traj.component_ids, warmup=traj.warmup)


def _assert_same(fast, slow):
    if isinstance(slow, dict) and slow and isinstance(next(iter(slow.values())), dict):
        assert fast.keys() == slow.keys()
        for key in slow:
            _assert_same(fast[key], slow[key])
        return
    assert fast.keys() == slow.keys()
    for key, value in slow.items():
        if isinstance(value, (int, np.integer)) and not isinstance(value, bool) and isinstance(fast[key], (int, np.integer)):
            assert fast[key] == value, key
        else:
            assert fast[key] == pytest.approx(value, rel=1e-12, abs=1e-9), key


def _random_network(n=30, seed=0):
    rng = np.random.default_rng(seed)
    net = Network()
    for i in range(n):
        m = 3 if i % 4 == 0 else 2
        Q = rng.uniform(0.05, 1.0, (m, m))
        np.fill_diagonal(Q, 0.0)
        np.fill_diagonal(Q, -Q.sum(axis=1))
        net.add_component(Component(f"c{i}", Q, trigger_states={m - 1}))
    for i in range(1, n):
        for p in rng.choice(i, size=min(i, 3), replace=False):
            ms, mt = net.components[f"c{p}"].n_states, net.components[f"c{i}"].n_states
            net.add_dependency(f"c{p}", f"c{i}", rng.normal(0.0, 0.8, (ms, ms, mt, mt, mt)))
    return net


CASES = {
    "plain": (plain_ctbn, 2000.0, {}),
    "enriched": (enriched_pair, 5000.0, {}),
    "both_axes": (both_axes, 3000.0, {}),
    "scheduled": (_scheduled_with_enrichment, 2000.0, {}),
    "random30": (_random_network, 300.0, {}),
    "truncated": (plain_ctbn, 1e6, {"max_events": 400}),
}


@pytest.mark.parametrize("case", list(CASES))
def test_compiled_statistics_equal_python_statistics(case):
    make, T, kw = CASES[case]
    net = make()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SimulationTruncatedWarning)
        trajs = [simulate_gillespie(net, T_max=T, seed=s, backend="cpp", **kw) for s in (1, 2)]
    slow = [_python_view(t) for t in trajs]

    _assert_same(compute_exposures_and_counts(net, trajs)[0], compute_exposures_and_counts(net, slow)[0])
    _assert_same(compute_exposures_and_counts(net, trajs)[1], compute_exposures_and_counts(net, slow)[1])

    fast_cims, fast_counts, fast_exp = estimate_cims(net, trajs)
    slow_cims, slow_counts, slow_exp = estimate_cims(net, slow)
    _assert_same(fast_counts, slow_counts)
    _assert_same(fast_exp, slow_exp)
    for cid in slow_cims:
        assert fast_cims[cid].keys() == slow_cims[cid].keys()
        for u in slow_cims[cid]:
            np.testing.assert_allclose(fast_cims[cid][u], slow_cims[cid][u], rtol=1e-12, equal_nan=True)

    for edge in net.edges:
        for fn in (compute_exposures_and_counts_by_prev_state, compute_exposures_and_counts_by_tgt_at_event):
            f_exp, f_cnt = fn(net, trajs, *edge)
            s_exp, s_cnt = fn(net, slow, *edge)
            _assert_same(f_exp, s_exp)
            _assert_same(f_cnt, s_cnt)


def test_compiled_statistics_reject_inconsistent_trajectories():
    net = plain_ctbn()
    traj = simulate_gillespie(net, T_max=200.0, seed=1, backend="cpp")
    traj.from_states[3] = (traj.from_states[3] + 1) % 2
    with pytest.raises(ValueError, match="from_state"):
        compute_exposures_and_counts(net, [traj])
