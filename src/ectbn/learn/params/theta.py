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

import warnings

import numpy as np

#: Standard errors above this mean a Firth fit is numerically degenerate.
FIRTH_SE_LIMIT = 1e3
#: Firth fitting: maximum Fisher-scoring iterations and step tolerance.
FIRTH_MAX_ITER = 200
FIRTH_TOL = 1e-10


class FirthConvergenceWarning(RuntimeWarning):
    """Firth's estimator did not reach a reliable finite optimum."""


def estimate_theta_single_parent(
    n_0: int, T_0: float,
    n_1: int, T_1: float,
    k: int, l: int,
) -> tuple[float, float]:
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


def interaction_pairs(n_parents: int) -> list[tuple[int, int]]:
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
    counts: dict[tuple, float],
    exposures: dict[tuple, float],
    n_parents: int,
    k: int,
    l: int,
    regularization: str = 'none',
    lambda_ridge: float = 1.0,
    include_interactions: bool = False,
) -> tuple[np.ndarray, np.ndarray, float, float]:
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
        zero exposure are dropped, with a warning if they have events.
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
    from statsmodels.tools.sm_exceptions import PerfectSeparationWarning

    from ectbn.learn.params.separation import check_poisson_mle_existence

    pairs = interaction_pairs(n_parents) if include_interactions else []

    # Build design matrix and response
    all_configs = sorted(set(counts.keys()) | set(exposures.keys()))
    X_rows = []
    y = []
    offset = []
    no_time = 0

    for config in all_configs:
        exposure = exposures.get(config, 0.0)
        count = counts.get(config, 0)
        if exposure <= 0.0:
            no_time += count
            continue
        row = [1.0] + list(config)  # [intercept, a_1, ..., a_p]
        row.extend(config[i] * config[j] for i, j in pairs)
        X_rows.append(row)
        y.append(count)
        offset.append(np.log(exposure))

    if no_time:
        warnings.warn(
            f"Transition ({k},{l}): {no_time} events are left out because they happened in a configuration that "
            "never lasted any time, which gives them no finite rate.",
            UserWarning,
            stacklevel=2,
        )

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
        with warnings.catch_warnings():
            # As many configurations as parameters is an exact fit, which
            # statsmodels reports as separation. Whether the MLE exists was
            # already decided above.
            warnings.filterwarnings("ignore", message="Perfect separation", category=PerfectSeparationWarning)
            warnings.filterwarnings("ignore", message=".* encountered in scalar divide", category=RuntimeWarning)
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

    Maximizes ``l(beta) + 0.5 * log det I(beta)``, where ``I = X' diag(mu) X`` is
    the Fisher information, by Fisher scoring on Firth's modified score
    ``X' (y - mu + h / 2)`` (``h`` are the leverages, the diagonal of the hat
    matrix). For the canonical log link the modified score is the gradient of
    the penalized log-likelihood, so each step is halved until the penalized
    log-likelihood does not decrease. Iteration starts at the pooled rate with
    all effects zero and stops when the largest step is below ``FIRTH_TOL``.

    For a design with as many observed configurations as parameters
    (saturated), the solution sets every fitted mean to ``y + 1/2``.

    Designs without full column rank have no Firth optimum; they are fitted by
    :func:`_firth_poisson_ridged` and always warn.

    Parameters
    ----------
    X : numpy.ndarray, shape (n_configs, p)
        Design matrix, intercept column first.
    y : numpy.ndarray, shape (n_configs,)
        Counts.
    offset : numpy.ndarray, shape (n_configs,)
        Log exposures.
    n_parents : int
        Number of parents (kept for interface compatibility; not used).

    Returns
    -------
    beta_hat : numpy.ndarray, shape (p,)
        Estimates, intercept first.
    se : numpy.ndarray, shape (p,)
        Standard errors from the inverse Fisher information at ``beta_hat``.

    Warns
    -----
    FirthConvergenceWarning
        If the iteration does not converge, the output is not finite, a
        standard error exceeds ``FIRTH_SE_LIMIT``, or the design is
        rank-deficient.

    Notes
    -----
    The penalized log-likelihood is not always concave. With several
    zero-count configurations sharing parameters it can have more than one
    maximum of equal height, and the estimate is then not unique; this method
    returns the one reached from its fixed starting point. In 615 fits from
    simulated networks this happened once (a design with 3 events in total and
    three empty configurations).

    References
    ----------
    Firth, D. (1993). Bias reduction of maximum likelihood estimates.
    Biometrika 80(1), 27-38.
    Heinze, G. and Schemper, M. (2002). A solution to the problem of
    separation in logistic regression. Statistics in Medicine 21, 2409-2419
    (the logistic-regression case).
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    offset = np.asarray(offset, dtype=float)
    p = X.shape[1]

    if np.linalg.matrix_rank(X) < p:
        # Unidentified design: the penalty's log-determinant is -inf
        # everywhere, so there is no Firth optimum. Keep the ridged fallback
        # (it warns through the SE check below).
        return _firth_poisson_ridged(X, y, offset)

    def penalized_loglik(beta):
        eta = X @ beta + offset
        mu = np.exp(eta)
        sign, logdet = np.linalg.slogdet((X * mu[:, None]).T @ X)
        value = np.sum(y * eta - mu) + 0.5 * logdet
        return value if sign > 0 and np.isfinite(value) else -np.inf

    # Start from the pooled rate (intercept column, if present), zero effects.
    beta = np.zeros(p)
    if np.allclose(X[:, 0], 1.0):
        beta[0] = np.log((y.sum() + 0.5) / np.exp(offset).sum())

    converged = False
    message = f"no convergence in {FIRTH_MAX_ITER} iterations"
    f_curr = penalized_loglik(beta)
    for _ in range(FIRTH_MAX_ITER):
        mu = np.exp(X @ beta + offset)
        info = (X * mu[:, None]).T @ X
        info_inv = np.linalg.inv(info)
        h = mu * np.einsum("ij,jk,ik->i", X, info_inv, X)   # leverages
        score = X.T @ (y - mu + 0.5 * h)                     # modified score
        step = info_inv @ score
        # Step-halving: the modified score is the gradient of the penalized
        # log-likelihood (canonical link), so a short enough step increases it.
        t = 1.0
        while t > 1e-12:
            beta_new = beta + t * step
            f_new = penalized_loglik(beta_new)
            if f_new >= f_curr - 1e-12 * max(1.0, abs(f_curr)):
                break
            t *= 0.5
        else:
            message = "step-halving failed"
            break
        beta, f_curr = beta_new, f_new
        if np.max(np.abs(t * step)) < FIRTH_TOL:
            converged = True
            message = "converged"
            break

    beta_hat = beta
    mu = np.exp(X @ beta_hat + offset)
    I_mat = (X * mu[:, None]).T @ X
    try:
        se = np.sqrt(np.diag(np.linalg.inv(I_mat)))
    except np.linalg.LinAlgError:
        se = np.full(p, np.nan)

    # Never fail silently: flag non-convergence, non-finite output, or a
    # standard error so large that the information in some direction is
    # numerically zero.
    if (not converged or not np.all(np.isfinite(beta_hat))
            or not np.all(np.isfinite(se)) or np.any(se > FIRTH_SE_LIMIT)):
        warnings.warn(
            "Firth estimate did not converge to a reliable finite value "
            f"({message}; max |estimate| = {np.max(np.abs(beta_hat)):.3g}; "
            f"max SE = {np.nanmax(se):.3g}). "
            "Treat these estimates and standard errors as unreliable.",
            FirthConvergenceWarning,
            stacklevel=2,
        )

    return beta_hat, se  # Full vector, intercept at index 0


def _firth_poisson_ridged(X, y, offset):
    """
    Firth fit for a rank-deficient design, by BFGS with a ``1e-8`` ridge.

    There is no Firth optimum when the design lacks full column rank. This is
    the estimator's earlier implementation, kept so such designs still return
    numbers; their standard errors are of order ``1e4`` and trigger
    :class:`FirthConvergenceWarning`.

    Parameters
    ----------
    X : numpy.ndarray
        Design matrix.
    y : numpy.ndarray
        Counts.
    offset : numpy.ndarray
        Log exposures.

    Returns
    -------
    beta_hat : numpy.ndarray
        Estimates, intercept first.
    se : numpy.ndarray
        Standard errors from the ridged information.
    """
    from scipy.optimize import minimize

    def neg_log_penalized(beta):
        eta = X @ beta + offset
        mu = np.exp(eta)
        log_lik = np.sum(y * eta - mu)
        W = np.diag(mu)
        I_mat = X.T @ W @ X
        sign, logdet = np.linalg.slogdet(I_mat + 1e-8 * np.eye(X.shape[1]))
        return -(log_lik + 0.5 * logdet)

    result = minimize(neg_log_penalized, np.zeros(X.shape[1]), method='BFGS')
    beta_hat = result.x
    mu = np.exp(X @ beta_hat + offset)
    I_mat = X.T @ np.diag(mu) @ X + 1e-8 * np.eye(X.shape[1])
    se = np.sqrt(np.diag(np.linalg.inv(I_mat)))
    warnings.warn(
        "Firth fit on a rank-deficient design: some parameters are not "
        f"identified (max SE = {np.nanmax(se):.3g}). Treat these estimates as "
        "unreliable.",
        FirthConvergenceWarning,
        stacklevel=3,
    )
    return beta_hat, se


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
