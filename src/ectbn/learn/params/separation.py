"""
Separation and existence checks for coupling estimation.

When a parent configuration has positive exposure but no events, the plain
maximum-likelihood estimate can diverge to minus infinity. Whether it does
depends on the whole design, not on one empty cell:
:func:`check_poisson_mle_existence` decides it exactly with a linear
program. :func:`check_separation_multi` is an older, more conservative
heuristic kept for compatibility.
"""


import numpy as np


def check_separation_single(
    n_0: int, T_0: float,
    n_1: int, T_1: float,
    k: int = 0, l: int = 1,
) -> None:
    """
    Check for separation in the single-parent case.

    Raises ValueError if n_1 == 0 and T_1 > 0 (affected window has
    positive exposure but zero events — MLE diverges to -inf).
    Raises ValueError if n_0 == 0 and T_0 > 0 (baseline is degenerate).

    Parameters
    ----------
    n_0, T_0 : baseline transition count and exposure
    n_1, T_1 : affected transition count and exposure
    """
    if T_1 <= 0.0:
        raise ValueError(
            f"Transition ({k},{l}): T_1 = {T_1:.4f} <= 0. "
            "No exposure in affected regime. Cannot estimate theta."
        )
    if T_0 <= 0.0:
        raise ValueError(
            f"Transition ({k},{l}): T_0 = {T_0:.4f} <= 0. "
            "No exposure in baseline regime. Cannot estimate theta."
        )
    if n_1 == 0:
        raise ValueError(
            f"Transition ({k},{l}): n_1 = 0 (no events in affected window). "
            "MLE of theta diverges to -inf (complete separation). "
            "Use Firth's estimator or Bayesian procedure."
        )
    if n_0 == 0:
        raise ValueError(
            f"Transition ({k},{l}): n_0 = 0 (no events in baseline window). "
            "MLE of baseline rate is 0, log-ratio undefined. "
            "Use Bayesian procedure with informative prior."
        )


def check_separation_multi(
    X: np.ndarray,
    y: np.ndarray,
    n_parents: int,
) -> bool:
    """
    Heuristic separation check, superseded by check_poisson_mle_existence.

    The estimator now uses check_poisson_mle_existence. This one flags any
    zero-count configuration with an active parent, which
    over-flags: the MLE can exist despite a zero cell. Kept for backward
    compatibility.

    Detect complete or quasi-complete separation in multi-parent design matrix.

    Returns True if separation is detected (MLE may diverge).

    Checks:
    1. Zero-count rows with positive predictor values (classic separation)
    2. High condition number of X^T W X (near-collinearity)

    Parameters
    ----------
    X : np.ndarray, shape (n_configs, p+1)
        Design matrix [1, a_1, ..., a_p].
    y : np.ndarray, shape (n_configs,)
        Observed counts.
    n_parents : int
        Number of parent components.

    Returns
    -------
    bool
        True if separation detected.
    """
    separated = False

    # Check 1: any configuration with y==0 where a_i==1 for some i
    for i in range(len(y)):
        if y[i] == 0:
            # Any parent active in this configuration?
            if X[i, 1:].sum() > 0:
                separated = True
                break

    # Check 2: condition number
    if not separated:
        XtX = X.T @ X
        try:
            cond = np.linalg.cond(XtX)
            if cond > 1e6:
                separated = True
        except np.linalg.LinAlgError:
            separated = True

    return separated


def coactivation_correlation(
    activation_series: dict,
) -> tuple[np.ndarray, list]:
    """
    Compute pairwise Pearson correlation between parent activation indicators.

    Used to detect collinear parents (correlation > 0.95 → collapse edges).

    Parameters
    ----------
    activation_series : dict {str: np.ndarray}
        Binary time-series for each parent's activation indicator
        (sampled at regular intervals or at event times).

    Returns
    -------
    corr_matrix : np.ndarray
    parent_ids : list of str
    """
    parent_ids = list(activation_series.keys())
    data = np.array([activation_series[pid] for pid in parent_ids])
    corr_matrix = np.corrcoef(data)
    return corr_matrix, parent_ids


def check_poisson_mle_existence(
    X: np.ndarray,
    y: np.ndarray,
    tol: float = 1e-9,
) -> bool:
    """
    Exact test of whether a Poisson log-linear MLE is finite.

    For the likelihood ``sum_i [y_i x_i'b - exp(x_i'b + offset_i)]`` with a
    full-column-rank design, a finite maximizer exists if and only if there is
    no direction ``v`` with ``x_i'v = 0`` for every row with ``y_i > 0`` and
    ``x_i'v <= 0`` for every row with ``y_i = 0``, at least one strictly. Along
    such a direction the likelihood keeps increasing. Offsets do not affect
    existence. This is the criterion of Correia, Guimaraes and Zylkin,
    "Verifying the existence of maximum likelihood estimates for generalized
    linear models".

    It is decided by a linear program: maximize ``sum_{y_i = 0} (-x_i'v)``
    subject to ``x_i'v = 0`` for ``y_i > 0`` and ``-1 <= x_i'v <= 0`` for
    ``y_i = 0``; a positive optimum means the MLE does not exist. A single
    zero-count row therefore does not imply non-existence.

    Parameters
    ----------
    X : numpy.ndarray, shape (n_configs, p)
        Design matrix, including the intercept column if any. Assumed to have
        full column rank; check rank separately.
    y : numpy.ndarray, shape (n_configs,)
        Counts.
    tol : float, optional
        Optimum values at or below ``tol`` count as zero.

    Returns
    -------
    bool
        ``True`` if the MLE exists (is finite), ``False`` if it diverges.

    Raises
    ------
    RuntimeError
        If the linear program fails to solve.
    """
    from scipy.optimize import linprog

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    zero = y <= 0
    if not zero.any():
        return True
    pos = ~zero
    p = X.shape[1]
    A_eq = X[pos] if pos.any() else None
    b_eq = np.zeros(int(pos.sum())) if pos.any() else None
    # -1 <= x_i'v <= 0 for zero rows  <=>  x_i'v <= 0 and -x_i'v <= 1
    A_ub = np.vstack([X[zero], -X[zero]])
    b_ub = np.concatenate([np.zeros(int(zero.sum())), np.ones(int(zero.sum()))])
    c = X[zero].sum(axis=0)  # minimize sum x_i'v  ==  maximize sum (-x_i'v)
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=[(None, None)] * p, method="highs")
    if not res.success:
        raise RuntimeError(f"Existence LP failed: {res.message}")
    return bool(-res.fun <= tol)
