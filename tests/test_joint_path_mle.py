"""Tests for the joint path-likelihood estimator (no exogenous-parent
conditioning), estimation/joint_path_mle.py."""
import numpy as np
import pytest

from ectbn.learn.params.joint_path import (
    fit_joint_theta_mle,
    joint_path_log_likelihood,
)
from ectbn.learn.params.sufficient_stats import compute_exposures_and_counts
from ectbn.learn.params.theta import estimate_theta_single_parent
from ectbn.model.component import Component
from ectbn.model.network import Network
from ectbn.simulate.gillespie import simulate_gillespie


def _build_unidirectional_network(lam=0.05, mu=1.0, theta=0.5):
    net = Network()
    Q = np.array([[-lam, lam], [mu, -mu]])
    net.add_component(Component('A', Q.copy(), trigger_states={1}))
    net.add_component(Component('B', Q.copy(), trigger_states={1}))
    net.add_dependency('A', 'B', np.array([[0.0, theta], [0.0, 0.0]]))
    return net


def _build_bidirectional_network(lam=0.05, mu=1.0, theta=0.5):
    net = Network()
    Q = np.array([[-lam, lam], [mu, -mu]])
    net.add_component(Component('A', Q.copy(), trigger_states={1}))
    net.add_component(Component('B', Q.copy(), trigger_states={1}))
    net.add_dependency('A', 'B', np.array([[0.0, theta], [0.0, 0.0]]))
    net.add_dependency('B', 'A', np.array([[0.0, theta], [0.0, 0.0]]))
    return net


def _exogenous_estimate(network, trajectory, target_cid):
    exposures, counts = compute_exposures_and_counts(network, [trajectory])
    T_0 = exposures[target_cid].get((0, (0,)), 0.0)
    T_1 = exposures[target_cid].get((0, (1,)), 0.0)
    n_0 = counts[target_cid].get((0, 1, (0,)), 0)
    n_1 = counts[target_cid].get((0, 1, (1,)), 0)
    theta_hat, se = estimate_theta_single_parent(n_0, T_0, n_1, T_1, 0, 1)
    return theta_hat


def test_joint_log_likelihood_is_finite_and_deterministic():
    net = _build_unidirectional_network()
    traj = simulate_gillespie(net, T_max=2000.0, seed=1)
    ll1 = joint_path_log_likelihood(net, traj, [0.5], [('A', 'B')])
    ll2 = joint_path_log_likelihood(net, traj, [0.5], [('A', 'B')])
    assert np.isfinite(ll1)
    assert ll1 == ll2

    # Log-likelihood at the true generating theta should exceed a wildly
    # wrong value, for the same trajectory.
    ll_wrong = joint_path_log_likelihood(net, traj, [-5.0], [('A', 'B')])
    assert ll1 > ll_wrong


def test_fit_joint_theta_mle_recovers_true_weight_no_feedback():
    """
    With no feedback (A -> B only), the joint MLE and the existing
    exogenous-conditional closed-form MLE target the same quantity and
    should agree closely - this is the sanity check that the new
    estimator isn't just numerically different, it's correctly
    generalizing the same likelihood.
    """
    true_theta = 0.5
    net = _build_unidirectional_network(theta=true_theta)
    traj = simulate_gillespie(net, T_max=30_000.0, seed=42)

    theta_hat, theta_se = fit_joint_theta_mle(net, traj, [('A', 'B')])
    exogenous_hat = _exogenous_estimate(net, traj, 'B')

    assert abs(theta_hat[0] - true_theta) < 4 * theta_se[0]
    assert abs(theta_hat[0] - exogenous_hat) < 0.15


def test_fit_joint_theta_mle_raises_for_unknown_edge():
    net = _build_unidirectional_network()
    traj = simulate_gillespie(net, T_max=1000.0, seed=0)
    with pytest.raises(ValueError, match="not found"):
        fit_joint_theta_mle(net, traj, [('B', 'A')])


def test_joint_mle_equals_closed_form_given_the_same_baseline_under_feedback():
    """
    The path likelihood factorizes over (component, transition), so under
    bidirectional feedback the joint fit (baseline rates held at their true
    values) must equal the closed-form single-parent estimate computed with
    the same baseline rate, log(n_1 / (T_1 * lambda_0)). An earlier version
    of this test compared the joint fit (given the true baseline) against
    the closed form with an *estimated* baseline and attributed the
    difference to "feedback bias"; that difference comes only from the
    baseline being known.
    """
    true_theta = 0.6
    lam = 0.05  # baseline 0 -> 1 rate of both components in _build_bidirectional_network
    for seed in range(3):
        net = _build_bidirectional_network(theta=true_theta)
        traj = simulate_gillespie(net, T_max=8000.0, seed=seed)
        exposures, counts = compute_exposures_and_counts(net, [traj])

        theta_hat, _ = fit_joint_theta_mle(
            _build_bidirectional_network(theta=true_theta), traj, [('A', 'B'), ('B', 'A')])

        for fitted, child in zip(theta_hat, ['B', 'A']):
            n_1 = counts[child].get((0, 1, (1,)), 0)
            T_1 = exposures[child].get((0, (1,)), 0.0)
            assert n_1 > 0
            closed_form = np.log(n_1 / (T_1 * lam))
            assert fitted == pytest.approx(closed_form, abs=1e-4)
