"""
Estimation of coupling weights theta.

Single parent (closed form)::

    theta_hat = log( (n_1 / T_1) / (n_0 / T_0) ),   SE = sqrt(1/n_1 + 1/n_0)

where ``n_0, T_0`` and ``n_1, T_1`` are the transition count and time in
state ``k`` while the parent is inactive and active.

Multiple parents (Poisson log-linear regression)::

    n_kl(a) ~ Poisson( T_k(a) * exp(mu + theta' a) )

over the observed parent-activation configurations ``a``, with
``mu = log Q[k, l]`` fitted jointly. Before fitting, an exact linear-program
test decides whether the maximum-likelihood estimate exists
(:func:`ectbn.learn.params.check_poisson_mle_existence`); if it does not, or
the design is nearly collinear, Firth's penalized estimator is used. A
configuration with zero events does not by itself mean the MLE fails to
exist.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
import warnings

#: Standard errors above this mean a Firth fit is numerically degenerate.
FIRTH_SE_LIMIT = 1e3


class FirthConvergenceWarning(RuntimeWarning):
    """Firth's estimator did not reach a reliable finite optimum."""


def estimate_theta_single_parent(
    n_0: int, T_0: float,
    n_1: int, T_1: float,
    k: int, l: int,
) -> Tuple[float, float]:
    """
    Closed-form MLE for single-parent theta_{ij}^{kl}.

    Parameters
    ----------
    n_0 : int   Transition count k→l when parent NOT active
    T_0 : float Total time in state k when parent NOT active
    n_1 : int   Transition count k→l when parent IS active
    T_1 : float Total time in state k when parent IS active
    k, l : int  Transition pair (for error messages)

    Returns
    -------
    theta_hat : float
    se : float   Standard error via delta method

    Raises
    ------
    ValueError
        If separation is detected (n_0==0 or n_1==0) with positive exposure.
    """
    from ectbn.learn.params.separation import check_separation_single

    check_separation_single(n_0, T_0, n_1, T_1, k, l)

    lambda_0 = n_0 / T_0
    lambda_1 = n_1 / T_1
    theta_hat = np.log(lambda_1 / lambda_0)
    se = np.sqrt(1.0 / n_1 + 1.0 / n_0)
    return theta_hat, se


def interaction_pairs(n_parents: int) -> List[Tuple[int, int]]:
    """
    Parent-index pairs of the interaction columns, in column order.

    Parameters
    ----------
    n_parents : int
        Number of parents.

    Returns
    -------
    list of (int, int)
        Pairs ``(i, j)`` with ``i < j``, in the order that
        :func:`estimate_theta_multi_parent` appends interaction terms when
        ``include_interactions=True``.
    """
    return [(i, j) for i in range(n_parents) for j in range(i + 1, n_parents)]


def estimate_theta_multi_parent(
    counts: Dict[tuple, float],
    exposures: Dict[tuple, float],
    n_parents: int,
    k: int,
    l: int,
    regularization: str = 'none',
    lambda_ridge: float = 1.0,
    include_interactions: bool = False,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """
    Couplings of several parents by Poisson log-linear regression.

    Model::

        n_kl(a) ~ Poisson( T_k(a) * exp(mu + theta' a) )

    or, with ``include_interactions=True``, with added terms
    ``theta_ij * a_i * a_j`` for every parent pair. The intercept ``mu`` is
    ``log Q[k, l]`` and is fitted jointly with ``theta``, so no period with all
    parents inactive is needed: the parameters are identified when the design
    matrix over the observed configurations has full column rank.

    Activations need not be binary: configuration keys can hold any
    non-negative real values (graded activation). This applies to estimation
    only; simulation still uses discrete trigger states.

    Parameters
    ----------
    counts : dict of tuple to int
        Observed ``k -> l`` transition count for each activation configuration
        ``(a_1, ..., a_p)``.
    exposures : dict of tuple to float
        Time spent in state ``k`` in each configuration. Configurations with
        zero exposure are dropped.
    n_parents : int
        Number of parents ``p``.
    k, l : int
        Transition being modelled (used in messages).
    regularization : {'none', 'firth', 'l2'}, optional
        ``'none'`` (default) fits the plain MLE, but switches to Firth's
        estimator with a warning when the MLE does not exist or the design is
        nearly collinear (condition number of ``X'X`` above 1e6). ``'firth'``
        always uses Firth's penalized likelihood; ``'l2'`` uses a ridge penalty.
    lambda_ridge : float, optional
        Ridge penalty weight (``regularization='l2'`` only).
    include_interactions : bool, optional
        Add pairwise interaction columns ``a_i * a_j`` (``i < j``) in the order
        given by :func:`interaction_pairs`.

    Returns
    -------
    theta_hat : numpy.ndarray
        Main effects (first ``n_parents`` entries), then interaction terms.
    theta_se : numpy.ndarray
        Standard errors, from the inverse Fisher information.
    Q_hat : float
        Baseline rate ``Q[k, l] = exp(mu)``.
    Q_se : float
        Its standard error by the delta method.

    Raises
    ------
    ValueError
        If no configuration has positive exposure.

    Notes
    -----
    Requires statsmodels >= 0.14. The number of configurations grows as
    ``2**p`` for binary activations.
    """
    import statsmodels.api as sm
    from ectbn.learn.params.separation import check_poisson_mle_existence

    pairs = interaction_pairs(n_parents) if include_interactions else []
    n_theta = n_parents + len(pairs)

    # Build design matrix and response
    all_configs = sorted(set(counts.keys()) | set(exposures.keys()))
    X_rows = []
    y = []
    offset = []

    for config in all_configs:
        exposure = exposures.get(config, 0.0)
        if exposure <= 0.0:
            continue
        count = counts.get(config, 0)
        row = [1.0] + list(config)  # [intercept, a_1, ..., a_p]
        row.extend(config[i] * config[j] for i, j in pairs)
        X_rows.append(row)
        y.append(count)
        offset.append(np.log(exposure))

    if len(X_rows) == 0:
        # No exposure in any configuration: theta and the baseline rate are
        # unidentifiable. Raise rather than return placeholder numbers.
        raise ValueError(
            f"Transition ({k},{l}): no configuration has positive exposure, "
            "so neither theta nor the baseline rate can be estimated."
        )

    X = np.array(X_rows)
    y = np.array(y)
    offset = np.array(offset)

    # Separation check: exact test of whether the plain MLE exists (an LP for a
    # recession direction; check_poisson_mle_existence), plus the previous
    # near-collinearity guard. A zero-count configuration alone is NOT treated
    # as separation (the old check_separation_multi heuristic did, and so
    # switched to Firth even when the MLE was finite).
    try:
        ill_conditioned = np.linalg.cond(X.T @ X) > 1e6
    except np.linalg.LinAlgError:
        ill_conditioned = True
    sep_detected = (not check_poisson_mle_existence(X, y)) or ill_conditioned

    if sep_detected and regularization == 'none':
        warnings.warn(
            f"Complete separation detected for transition ({k},{l}). "
            "MLE diverges. Switching to Firth's estimator (PRIORITY: always "
            "takes precedence over MAP fallback). "
            "Set regularization='firth' to suppress this warning.",
            UserWarning,
            stacklevel=2,
        )
        regularization = 'firth'

    if regularization == 'firth':
        beta_hat, se = _firth_poisson(X, y, offset, n_parents)
    elif regularization == 'l2':
        beta_hat, se = _ridge_poisson(X, y, offset, n_parents, lambda_ridge)
    else:
        # Standard MLE via statsmodels
        model = sm.GLM(y, X, family=sm.families.Poisson(),
                       offset=offset)
        result = model.fit(disp=False)
        beta_hat = np.asarray(result.params)
        se = np.asarray(result.bse)

    theta_hat = beta_hat[1:]
    theta_se = se[1:]
    Q_hat = float(np.exp(beta_hat[0]))
    Q_se = float(Q_hat * se[0])
    return theta_hat, theta_se, Q_hat, Q_se


def _firth_poisson(X, y, offset, n_parents):
    """
    Firth's penalized likelihood for Poisson log-linear regression.

    Maximizes ``l(beta) + 0.5 * log det I(beta)``, where ``I`` is the Fisher
    information of the Poisson GLM, by BFGS. The penalty is intended to keep
    estimates finite when the plain MLE does not exist. A ``1e-8`` ridge is
    added inside the log-determinant and to the information used for standard
    errors.

    Warns
    -----
    FirthConvergenceWarning
        If the optimizer reports failure, the output is not finite, or a
        standard error exceeds ``FIRTH_SE_LIMIT`` (information numerically zero
        in some direction). The estimates are returned unchanged.

    References
    ----------
    Firth, D. (1993). Bias reduction of maximum likelihood estimates.
    Biometrika 80(1), 27-38.
    Heinze, G. and Schemper, M. (2002). A solution to the problem of
    separation in logistic regression. Statistics in Medicine 21, 2409-2419
    (the logistic-regression case).
    """
    from scipy.optimize import minimize

    def neg_log_penalized(beta):
        eta = X @ beta + offset
        mu = np.exp(eta)
        log_lik = np.sum(y * eta - mu)
        # Jeffreys penalty: 0.5 * log|I(beta)|
        W = np.diag(mu)
        I_mat = X.T @ W @ X
        sign, logdet = np.linalg.slogdet(I_mat + 1e-8 * np.eye(X.shape[1]))
        penalty = 0.5 * logdet
        return -(log_lik + penalty)

    beta0 = np.zeros(X.shape[1])
    result = minimize(neg_log_penalized, beta0, method='BFGS')
    beta_hat = result.x

    # Fisher information for SE
    mu = np.exp(X @ beta_hat + offset)
    W = np.diag(mu)
    I_mat = X.T @ W @ X + 1e-8 * np.eye(X.shape[1])
    cov = np.linalg.inv(I_mat)
    se = np.sqrt(np.diag(cov))

    # Never fail silently: flag an optimizer failure, non-finite output, or a
    # standard error so large that the information in some direction is
    # numerically zero (the 1e-8 ridge then sets the SE at about 1e4). The
    # last case occurs when BFGS drifts far out along a flat direction of the
    # ridged objective and still reports success.
    if (not result.success or not np.all(np.isfinite(beta_hat))
            or not np.all(np.isfinite(se)) or np.any(se > FIRTH_SE_LIMIT)):
        warnings.warn(
            "Firth estimate did not converge to a reliable finite value "
            f"(optimizer: {result.message!r}; max |estimate| = "
            f"{np.max(np.abs(beta_hat)):.3g}; max SE = {np.nanmax(se):.3g}). "
            "Treat these estimates and standard errors as unreliable.",
            FirthConvergenceWarning,
            stacklevel=2,
        )

    return beta_hat, se  # Full vector, intercept at index 0


def _ridge_poisson(X, y, offset, n_parents, lambda_ridge):
    """L2-regularized Poisson regression."""
    from scipy.optimize import minimize

    def neg_log_penalized(beta):
        eta = X @ beta + offset
        mu = np.exp(eta)
        log_lik = np.sum(y * eta - mu)
        penalty = 0.5 * lambda_ridge * np.sum(beta[1:]**2)  # Don't penalize intercept
        return -(log_lik - penalty)

    def grad(beta):
        eta = X @ beta + offset
        mu = np.exp(eta)
        g = X.T @ (y - mu)
        g[1:] -= lambda_ridge * beta[1:]
        return -g

    beta0 = np.zeros(X.shape[1])
    result = minimize(neg_log_penalized, beta0, jac=grad, method='BFGS')
    beta_hat = result.x

    mu = np.exp(X @ beta_hat + offset)
    W = np.diag(mu)
    # Penalize every non-intercept column (main effects and, if present,
    # interaction terms) - not hardcoded to n_parents, since X may have
    # extra interaction columns beyond the p main-effect ones.
    n_cols = X.shape[1]
    I_mat = X.T @ W @ X + lambda_ridge * np.diag([0.0] + [1.0] * (n_cols - 1))
    cov = np.linalg.inv(I_mat)
    se = np.sqrt(np.diag(cov))

    return beta_hat, se  # Full vector, intercept at index 0
