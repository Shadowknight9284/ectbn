"""
CTBN-level checks.

1. Parameter recovery: simulate a known CTBN, re-estimate its conditional
   intensity matrices (CIMs), and check they converge to the truth.
2. Exact transient marginals: the simulator's state distribution at fixed
   times matches p0 @ expm(Q t), both for a plain CTBN (amalgamated
   generator) and for a network with enriched-state coupling (enriched
   generator).
3. Reduction: a network whose couplings ignore the enriched state is exactly
   its CTBN; with real enrichment it is not.
4. Cross-check of plain CIM estimates against pyAgrum's CTBN learner.
"""
from itertools import product

import numpy as np
import pytest

from ectbn import Component, Network, simulate_gillespie
from ectbn.inference import (
    amalgamated_generator,
    build_joint_generator,
    current_state_marginals,
    enumerate_enriched_states,
    initial_state_index,
    transient_distribution,
)
from ectbn.learn.params import estimate_cims
from ectbn.model import is_history_free, to_cims


def plain_ctbn() -> Network:
    """Three components, A -> B, A -> C, B -> C; C has three states."""
    net = Network()
    net.add_component(Component("A", np.array([[-0.3, 0.3], [1.0, -1.0]]), trigger_states={1}))
    net.add_component(Component("B", np.array([[-0.2, 0.2], [0.8, -0.8]]), trigger_states={1}))
    QC = np.array([[-0.25, 0.25, 0.0], [0.3, -0.5, 0.2], [0.9, 0.0, -0.9]])
    net.add_component(Component("C", QC, trigger_states={2}))
    net.add_dependency("A", "B", np.array([[0.0, 0.6], [0.0, 0.0]]))
    net.add_dependency("A", "C", np.array([[0.0, 0.7, 0.0], [0.0, 0.0, 0.5], [0.0, 0.0, 0.0]]))
    net.add_dependency("B", "C", np.array([[0.0, 0.4, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]))
    return net


def enriched_pair() -> Network:
    """Parent P reaches Failed suddenly or gradually; the coupling depends on which."""
    QP = np.array([[-0.7, 0.5, 0.2], [0.3, -0.45, 0.15], [1.0, 0.0, -1.0]])
    QC = np.array([[-0.1, 0.1], [1.0, -1.0]])
    theta = np.zeros((3, 3, 2, 2, 2))
    theta[0, 2, :, 0, 1] = 2.5   # previous state Healthy
    theta[1, 2, :, 0, 1] = 0.3   # previous state Degraded
    net = Network()
    net.add_component(Component("P", QP, trigger_states={2}))
    net.add_component(Component("C", QC, trigger_states={1}))
    net.add_dependency("P", "C", theta)
    return net


# --- 1. Parameter recovery ---------------------------------------------------------

def _relative_errors(net, T, seed):
    true = to_cims(net)
    est, _, exposures = estimate_cims(net, [simulate_gillespie(net, T_max=T, seed=seed)])
    z, rel = [], []
    for c, by_u in true.items():
        for u, M in by_u.items():
            for k, l in product(range(M.shape[0]), repeat=2):
                if k == l:
                    continue
                if M[k, l] == 0.0:
                    assert est[c][u][k, l] == 0.0  # impossible transitions never appear
                    continue
                Tk = exposures[c][(u, k)]
                z.append(abs(est[c][u][k, l] - M[k, l]) / np.sqrt(M[k, l] / Tk))
                rel.append(abs(est[c][u][k, l] / M[k, l] - 1.0))
    return np.array(z), np.array(rel)


def test_cim_estimates_converge_to_the_true_cims():
    net = plain_ctbn()
    z_long, rel_long = _relative_errors(net, T=40_000.0, seed=1)
    _, rel_short = _relative_errors(net, T=2_000.0, seed=2)
    assert len(z_long) == 22                      # every non-zero CIM entry is estimated
    assert z_long.max() < 4.5                     # each within 4.5 standard errors
    # 20x the data: the RMS relative error should fall by about sqrt(20) ~ 4.5.
    assert np.sqrt(np.mean(rel_long ** 2)) < np.sqrt(np.mean(rel_short ** 2)) / 2.5


# --- 2. Exact transient marginals --------------------------------------------------
#
# Many independent runs from the starting state; at each time, a chi-square test
# compares the empirical joint distribution of current states with the exact one.
# 100,000 runs make the test sensitive: each test also checks that a slightly
# wrong model (one coupling changed) is rejected by the same data.

N_RUNS = 100_000
P_MIN = 1e-3


def _empirical_joint(net, times, n_reps, seed):
    comp_ids = list(net.components)
    counts = [dict() for _ in times]
    for r in range(n_reps):
        traj = simulate_gillespie(net, T_max=max(times) + 1e-9, seed=seed + r)
        for i, t in enumerate(times):
            s = tuple(traj._state_at(t, c) for c in comp_ids)
            counts[i][s] = counts[i].get(s, 0) + 1
    return counts


def _exact_current_state_dists(net, times):
    """Exact distribution of the joint current state at each time."""
    if is_history_free(net):
        Q, states, comp_ids = amalgamated_generator(net)
        project = lambda s: s  # noqa: E731
    else:
        states, comp_ids = enumerate_enriched_states(net)
        Q = build_joint_generator(net, states, comp_ids)
        project = lambda s: tuple(x[1] for x in s)  # noqa: E731
    p0 = np.zeros(len(states))
    p0[initial_state_index(net, states, comp_ids)] = 1.0
    dists = []
    for t in times:
        d = {}
        for prob, s in zip(transient_distribution(Q, p0, t), states):
            d[project(s)] = d.get(project(s), 0.0) + prob
        dists.append(d)
    return dists


def _min_chi2_pvalue(dists, counts, n):
    from scipy.stats import chi2
    pvals = []
    for d, cnt in zip(dists, counts):
        keys = [k for k in d if d[k] > 1e-12]
        expected = n * np.array([d[k] for k in keys])
        observed = np.array([cnt.get(k, 0) for k in keys])
        assert observed.sum() == n  # no observation outside the support
        pvals.append(chi2.sf(np.sum((observed - expected) ** 2 / expected), len(keys) - 1))
    return min(pvals)


def test_simulated_marginals_match_expm_of_the_amalgamated_generator():
    times = [0.5, 2.0, 6.0]
    counts = _empirical_joint(plain_ctbn(), times, N_RUNS, seed=100)
    assert _min_chi2_pvalue(_exact_current_state_dists(plain_ctbn(), times), counts, N_RUNS) > P_MIN
    wrong = plain_ctbn()
    wrong.edges[("A", "B")][:, 1, :, 0, 1] = 0.5   # true value 0.6
    assert _min_chi2_pvalue(_exact_current_state_dists(wrong, times), counts, N_RUNS) < P_MIN


def test_simulated_marginals_match_expm_of_the_enriched_generator():
    times = [1.0, 3.0, 8.0]
    counts = _empirical_joint(enriched_pair(), times, N_RUNS, seed=200)
    assert _min_chi2_pvalue(_exact_current_state_dists(enriched_pair(), times), counts, N_RUNS) > P_MIN
    wrong = enriched_pair()
    wrong.edges[("P", "C")][0, 2, :, 0, 1] = 2.0   # sudden-failure coupling; true value 2.5
    assert _min_chi2_pvalue(_exact_current_state_dists(wrong, times), counts, N_RUNS) < P_MIN


# --- 3. Reduction to a plain CTBN --------------------------------------------------

def _lumped_rates(Q, states):
    """Rate from each enriched state into each current-state block."""
    Q = Q.toarray()
    blocks = [tuple(x[1] for x in s) for s in states]
    out = {}
    for i, _s in enumerate(states):
        for j, b in enumerate(blocks):
            if blocks[i] != b and Q[i, j] != 0.0:
                out[(i, b)] = out.get((i, b), 0.0) + Q[i, j]
    return out, blocks


def test_history_free_network_reduces_exactly_to_its_ctbn():
    net = plain_ctbn()
    assert is_history_free(net)

    Q_ctbn, cur_states, _ = amalgamated_generator(net)
    idx = {s: i for i, s in enumerate(cur_states)}
    states, comp_ids = enumerate_enriched_states(net)
    Q_enr = build_joint_generator(net, states, comp_ids)

    # Lumpability: from every enriched state, the total rate into each
    # current-state block equals the CTBN rate between those current states.
    lumped, blocks = _lumped_rates(Q_enr, states)
    for i, _s in enumerate(states):
        for b in set(blocks):
            if b == blocks[i]:
                continue
            assert lumped.get((i, b), 0.0) == pytest.approx(Q_ctbn[idx[blocks[i]], idx[b]], rel=1e-12, abs=0)

    # Hence identical transient marginals.
    p0_e = np.zeros(len(states)); p0_e[initial_state_index(net, states, comp_ids)] = 1.0
    p0_c = np.zeros(len(cur_states)); p0_c[initial_state_index(net, cur_states, comp_ids)] = 1.0
    for t in (0.7, 5.0):
        m_e = current_state_marginals(transient_distribution(Q_enr, p0_e, t), states, comp_ids, net)
        m_c = current_state_marginals(transient_distribution(Q_ctbn, p0_c, t), cur_states, comp_ids, net)
        for c in comp_ids:
            np.testing.assert_allclose(m_e[c], m_c[c], atol=1e-10)


def test_5d_coupling_constant_over_history_is_the_same_ctbn():
    two_d = plain_ctbn()
    five_d = Network()
    for c in two_d.components.values():
        five_d.add_component(Component(c.component_id, c.Q.copy(), trigger_states=set(c.trigger_states)))
    for (src, tgt) in two_d.edges:
        five_d.add_dependency(src, tgt, two_d.edges[(src, tgt)].copy())  # stored 5-D form
    assert is_history_free(five_d)
    a, b = to_cims(two_d), to_cims(five_d)
    for c in a:
        for u in a[c]:
            np.testing.assert_array_equal(a[c][u], b[c][u])


def test_enriched_coupling_is_not_a_ctbn():
    net = enriched_pair()
    assert not is_history_free(net)
    with pytest.raises(ValueError, match="not a CTBN"):
        to_cims(net)
    # Not lumpable: two enriched states with the same current states (P Failed,
    # C Working) have different rates of C failing, depending on how P failed.
    states, comp_ids = enumerate_enriched_states(net)
    lumped, blocks = _lumped_rates(build_joint_generator(net, states, comp_ids), states)
    rates = {lumped[(i, (2, 1))] for i, s in enumerate(states)
             if blocks[i] == (2, 0) and s[0][0] in (0, 1) and (i, (2, 1)) in lumped}
    assert len(rates) == 2
    assert max(rates) / min(rates) == pytest.approx(np.exp(2.5 - 0.3))


# --- 4. Cross-check against pyAgrum ------------------------------------------------

def _to_pyagrum_rows(traj, comp_ids):
    """pyAgrum trajectory rows: (t, var, state left at t); first and last rows give states."""
    rows = [(0, c, str(traj.events[0].states[c])) for c in comp_ids]
    for ev in traj.events[1:]:
        rows.append((ev.time, ev.component, str(ev.from_state)))
    rows += [(traj.T_max, c, str(traj.events[-1].states[c])) for c in comp_ids]
    return rows


def test_cim_estimates_match_pyagrum():
    gum = pytest.importorskip("pyagrum")
    ct = pytest.importorskip("pyagrum.ctbn")

    net = plain_ctbn()
    trajs = [simulate_gillespie(net, T_max=3000.0, seed=s) for s in (7, 8)]
    ours, _, _ = estimate_cims(net, trajs)

    model = ct.CTBN()
    for c, comp in net.components.items():
        model.add(gum.LabelizedVariable(c, c, [str(k) for k in range(comp.n_states)]))
    for src, tgt in net.edges:
        model.addArc(src, tgt)
    comp_ids = list(net.components)
    learner = ct.Trajectory({i: _to_pyagrum_rows(t, comp_ids) for i, t in enumerate(trajs)}, model)
    learner.computeAllCIMs()

    compared = 0
    for c, by_u in ours.items():
        parents = net.parents[c]
        for u, M in by_u.items():
            theirs = learner.ctbn.CIM(c).toMatrix(
                {p: str(v) for p, v in zip(parents, u)} if parents else None)
            observed = ~np.isnan(M)
            np.testing.assert_allclose(theirs[observed], M[observed], rtol=1e-9, atol=1e-12)
            compared += int(observed.sum())
    assert compared == 2 * 2 + 2 * 2 * 2 + 3 * 3 * 4  # every entry of every CIM
