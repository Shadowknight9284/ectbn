"""
Coupling estimation by numerical maximization of the exact path likelihood.

For a trajectory observed over the whole network, the continuous-time path
log-likelihood is::

    log L = sum over intervals of -(total rate in the interval) * duration
          + sum over transitions of log(rate of the transition that fired)

with rates from :meth:`ectbn.Network.get_effective_rate`, the same rates
the simulator uses. :func:`fit_joint_theta_mle` maximizes it over the
scalar coupling ``theta[k, l]`` of chosen edges, holding **every other
parameter, including the baseline rates Q, at the values stored in the
network**.

Relation to the other estimators
--------------------------------
The log-likelihood is a sum of one term per (component, transition) pair,
and each term depends only on that pair's own parameters (its baseline rate
and the couplings into it); the parents' paths enter only as observed
covariates. Maximizing over all parameters at once therefore gives the
same estimates as fitting each (component, transition) separately, which
is what :func:`ectbn.learn.params.estimate_theta_single_parent` and
:func:`ectbn.learn.params.estimate_theta_multi_parent` do. This holds also
under feedback (two components influencing each other): treating the
parents' paths as given does not bias those estimators.

What this module adds is the ability to hold the baseline rates fixed at
known or assumed values. Given the same baseline rate, its estimate
coincides with the closed-form single-parent estimate (see
``tests/test_joint_path_mle.py``). It is useful for likelihood evaluation,
profile likelihoods, and checking other estimators on small networks; it
is slow on large ones.

Only a single scalar ``theta[k, l]`` per edge is fitted, applied wherever a
2-D coupling would apply (every trigger state of the parent, any previous
state, any child context), not independent entries of a 5-D tensor.
"""

from collections.abc import Sequence

import numpy as np


def _set_scalar_theta(network, src: str, tgt: str, k: int, l: int, value: float) -> None:
    """
    Set the scalar theta[k, l] weight on edge (src, tgt).

    This reproduces Network.add_dependency's 2D-to-5D broadcast for this
    specific (k, l) pair: `value` applies at every (source_prev, source_curr) pair with
    source_curr in the source's trigger_states, for every target
    enriched-context state - the same "current-state-only" coupling
    semantics a 2D theta input encodes.

    Mutates network.edges[(src, tgt)] in place. Does not go through
    Network.add_dependency (which would raise on the edge already
    existing) and does not touch target-diagonal entries (k != l is the
    caller's responsibility, same as elsewhere in this package).
    """
    theta_tensor = network.edges[(src, tgt)]
    src_comp = network.components[src]
    for j in src_comp.trigger_states:
        theta_tensor[:, j, :, k, l] = value


def joint_path_log_likelihood(
    network,
    trajectory,
    theta_values: Sequence[float],
    edges: list[tuple[str, str]],
    k: int = 0,
    l: int = 1,
) -> float:
    """
    Exact path log-likelihood of a trajectory with some couplings set.

    Sets the scalar ``theta[k, l]`` weight of each edge in ``edges`` to the
    matching entry of ``theta_values`` (every position a 2-D coupling would
    fill: ``tensor[i, j, :, k, l]`` for each trigger state ``j``), leaves every
    other parameter as stored in ``network``, and evaluates::

        sum over intervals of -(total rate) * duration
          + sum over transitions of log(rate of the transition that fired)

    using :meth:`ectbn.Network.get_effective_rate`, the same rates the
    simulator uses. Events with the same time are all included, in the order
    they are listed.

    Parameters
    ----------
    network : ectbn.Network
        The network. **Modified in place**: the edges' weights are left at
        ``theta_values``.
    trajectory : ectbn.Trajectory
        Observed trajectory over the whole network.
    theta_values : sequence of float
        One value per edge in ``edges``.
    edges : list of (str, str)
        Edges whose weight is set.
    k, l : int, optional
        Child transition whose weight is set (default 0 -> 1).

    Returns
    -------
    float
        Log-likelihood, or ``-inf`` if an observed transition has rate zero.
    """
    for (src, tgt), val in zip(edges, theta_values):
        _set_scalar_theta(network, src, tgt, k, l, val)

    events = trajectory.events
    n_events = len(events)
    log_lik = 0.0

    for i in range(n_events):
        t_curr = events[i].time
        t_next = events[i + 1].time if i < n_events - 1 else trajectory.T_max
        dt = t_next - t_curr
        if dt < 0:
            continue

        current_states = events[i].states
        previous_states = events[i].previous_states
        s_at_event = events[i].states_at_last_parent_transition

        rate_table = network.get_all_effective_rates(current_states, previous_states, s_at_event)
        total_rate = sum(rate_table.values())
        log_lik += -total_rate * dt

        if i < n_events - 1:
            next_ev = events[i + 1]
            if next_ev.component is not None:
                rate = network.get_effective_rate(
                    next_ev.component, next_ev.from_state, next_ev.to_state,
                    current_states, previous_states, s_at_event,
                )
                if rate <= 0.0:
                    return -np.inf
                log_lik += np.log(rate)

    return log_lik


def fit_joint_theta_mle(
    network,
    trajectory,
    edges: list[tuple[str, str]],
    k: int = 0,
    l: int = 1,
    initial_theta: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Maximize the exact path likelihood over the couplings of chosen edges.

    Uses Nelder-Mead on :func:`joint_path_log_likelihood`. Every parameter
    other than the fitted couplings, including the baseline generator matrices,
    is held at the values stored in ``network``; the baseline rates are not
    estimated. See the module docstring for how this relates to the
    per-transition estimators.

    Parameters
    ----------
    network : ectbn.Network
        Network containing every edge in ``edges`` (added with
        :meth:`ectbn.Network.add_dependency`). **Modified in place**: on return
        the edges hold the fitted values.
    trajectory : ectbn.Trajectory
        Observed or simulated trajectory over the whole network, e.g. from
        :func:`ectbn.io.reconstruct_enriched_trajectory`.
    edges : list of (str, str)
        Edges whose ``theta[k, l]`` is fitted.
    k, l : int, optional
        Child transition (the same for every edge; default 0 -> 1).
    initial_theta : numpy.ndarray, optional
        Starting point. Defaults to zeros.

    Returns
    -------
    theta_hat : numpy.ndarray, shape (len(edges),)
        Fitted couplings, in the order of ``edges``.
    theta_se : numpy.ndarray, shape (len(edges),)
        Standard errors from a numerical Hessian of the log-likelihood (NaN if
        the Hessian is singular). They are conditional on the fixed baseline
        rates, so they do not include uncertainty about those rates.

    Raises
    ------
    ValueError
        If an edge in ``edges`` is not in ``network.edges``.
    """
    from scipy.optimize import minimize

    for src, tgt in edges:
        if (src, tgt) not in network.edges:
            raise ValueError(
                f"Edge ({src!r}, {tgt!r}) not found in network.edges - "
                "add it via Network.add_dependency before fitting."
            )

    if initial_theta is None:
        initial_theta = np.zeros(len(edges))

    def neg_log_lik(theta_values):
        ll = joint_path_log_likelihood(network, trajectory, theta_values, edges, k, l)
        return -ll if np.isfinite(ll) else 1e10

    result = minimize(neg_log_lik, initial_theta, method='Nelder-Mead',
                       options={'xatol': 1e-6, 'fatol': 1e-8, 'maxiter': 2000})
    theta_hat = result.x

    hessian = _numerical_hessian(neg_log_lik, theta_hat)
    try:
        cov = np.linalg.inv(hessian)
        se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    except np.linalg.LinAlgError:
        se = np.full(len(edges), np.nan)

    # Leave network.edges holding the fitted values (last evaluation may
    # not be exactly theta_hat if the Hessian probe ran after it).
    joint_path_log_likelihood(network, trajectory, theta_hat, edges, k, l)

    return theta_hat, se


def _numerical_hessian(f, x, eps: float = 1e-3) -> np.ndarray:
    """Central-difference Hessian of scalar function f at point x."""
    n = len(x)
    hessian = np.zeros((n, n))
    fx = f(x)
    for i in range(n):
        for j in range(i, n):
            x_pp, x_pm, x_mp, x_mm = x.copy(), x.copy(), x.copy(), x.copy()
            x_pp[i] += eps; x_pp[j] += eps
            x_pm[i] += eps; x_pm[j] -= eps
            x_mp[i] -= eps; x_mp[j] += eps
            x_mm[i] -= eps; x_mm[j] -= eps
            if i == j:
                x_p, x_m = x.copy(), x.copy()
                x_p[i] += eps
                x_m[i] -= eps
                hessian[i, j] = (f(x_p) - 2 * fx + f(x_m)) / (eps ** 2)
            else:
                val = (f(x_pp) - f(x_pm) - f(x_mp) + f(x_mm)) / (4 * eps ** 2)
                hessian[i, j] = val
                hessian[j, i] = val
    return hessian
