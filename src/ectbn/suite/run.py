"""
One suite run: build, simulate, compute statistics, fit, and return parameter rows.

The statistics cover all candidate parents (true and null); each
(child, degradation step) is fitted separately.

Estimation per (child, step k -> k+1) uses the current-state Poisson
log-linear model with an intercept. Before fitting, it checks
  * rank of [1, A_obs] over observed configurations (identifiability), and
  * existence of the plain MLE (check_poisson_mle_existence).
The plain MLE is used when it exists; Firth's penalized estimate only under
true separation; parameters in rank-deficient designs are reported as
unidentified (NaN). With pathway heterogeneity, the current-state fit targets
a pooled effect, so its error against the edge's midpoint theta measures the
pooling bias.
"""
from __future__ import annotations

import time
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd

from ectbn.learn.params.separation import check_poisson_mle_existence
from ectbn.learn.params.theta import _firth_poisson
from ectbn.simulate.gillespie import simulate_gillespie
from ectbn.suite.config import RunSpec
from ectbn.suite.generators import build_network, null_candidates


def candidate_stats(net, traj, candidates):
    """
    Exposures and counts for every child over its candidate parents.

    The activation configuration is a bitmask over the child's candidates (bit
    ``i`` set when candidate ``i`` is in a trigger state). Only degradation
    steps ``k -> k+1`` are counted, and only non-top states accrue exposure.

    Parameters
    ----------
    net : ectbn.Network
        The network.
    traj : ectbn.Trajectory
        Simulated trajectory.
    candidates : dict of str to list of str
        Candidate parents (true and null) of each component.

    Returns
    -------
    exposures : dict of str to dict of (int, int) to float
        ``exposures[c][(k, code)]``: time child ``c`` spent in state ``k`` under
        configuration ``code``.
    counts : dict of str to dict of (int, int) to float
        ``counts[c][(k, code)]``: number of ``k -> k+1`` steps of ``c`` under
        that configuration.
    """
    ids = list(net.components)
    trig = {c: net.components[c].trigger_states for c in ids}
    top = {c: max(range(net.components[c].Q.shape[0])) for c in ids}
    rev = defaultdict(list)                    # j -> components that list j as a candidate
    for c, cands in candidates.items():
        for _i, j in enumerate(cands):
            rev[j].append(c)
    ev = traj.events
    state = dict(ev[0].states)
    expo = {c: defaultdict(float) for c in ids}
    cnt = {c: defaultdict(float) for c in ids}

    def key(c):
        bits = 0
        for i, j in enumerate(candidates[c]):
            if state[j] in trig[j]:
                bits |= 1 << i
        return (state[c], bits)

    cur = {c: key(c) for c in ids}
    since = {c: 0.0 for c in ids}
    for e in ev[1:]:
        t, j = e.time, e.component
        if j is None:
            continue
        if e.to_state == e.from_state + 1:      # degradation step of j
            cnt[j][cur[j]] += 1
        affected = [j] + rev[j]
        for c in affected:
            if cur[c][0] < top[c]:
                expo[c][cur[c]] += t - since[c]
            since[c] = t
        state[j] = e.to_state
        for c in affected:
            cur[c] = key(c)
    for c in ids:
        if cur[c][0] < top[c]:
            expo[c][cur[c]] += traj.T_max - since[c]
    return expo, cnt


def fit_child_step(expo_c, cnt_c, k, n_cand):
    """
    Fit the couplings of one child's degradation step ``k -> k+1``.

    Checks identifiability (full column rank of the design), then whether the
    plain MLE exists (:func:`ectbn.learn.params.check_poisson_mle_existence`).
    Uses the plain Poisson GLM when it exists and Firth's estimator otherwise;
    rank-deficient designs (or steps with no events) are reported as
    unidentified with NaN estimates.

    Parameters
    ----------
    expo_c, cnt_c : dict
        One child's entries from :func:`candidate_stats`.
    k : int
        Degradation step to fit.
    n_cand : int
        Number of candidate parents.

    Returns
    -------
    dict or None
        ``est``, ``se``, ``method`` (``"mle"``, ``"firth"`` or
        ``"unidentified"``), ``full_rank``, ``mle_exists``, ``act_events``
        (child events while each candidate was active) and ``events``; ``None``
        if state ``k`` had no exposure.
    """
    rows = [(code, e, cnt_c.get((k, code), 0.0)) for (kk, code), e in expo_c.items() if kk == k and e > 0]
    if not rows:
        return None
    codes = np.array([r[0] for r in rows])
    X = np.column_stack([np.ones(len(rows))] + [((codes >> i) & 1).astype(float) for i in range(n_cand)])
    y = np.array([r[2] for r in rows]); off = np.log(np.array([r[1] for r in rows]))
    act_events = [float(y[X[:, i + 1] == 1].sum()) for i in range(n_cand)]
    full_rank = bool(np.linalg.matrix_rank(X) == X.shape[1])
    if not full_rank or y.sum() == 0:
        return {"est": np.full(n_cand, np.nan), "se": np.full(n_cand, np.nan), "method": "unidentified",
                "full_rank": full_rank, "mle_exists": False, "act_events": act_events, "events": float(y.sum())}
    exists = check_poisson_mle_existence(X, y)
    if exists:
        import statsmodels.api as sm
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = sm.GLM(y, X, family=sm.families.Poisson(), offset=off).fit()
        beta, se, method = np.asarray(r.params), np.asarray(r.bse), "mle"
    else:
        beta, se = _firth_poisson(X, y, off, n_cand)
        method = "firth"
    return {"est": np.asarray(beta)[1:], "se": np.asarray(se)[1:], "method": method,
            "full_rank": full_rank, "mle_exists": bool(exists), "act_events": act_events, "events": float(y.sum())}


def run_one(spec: RunSpec) -> tuple[dict, pd.DataFrame]:
    """
    Run one suite job: build, simulate, compute statistics, fit.

    Parameters
    ----------
    spec : RunSpec
        Run settings.

    Returns
    -------
    info : dict
        Run-level information: event count, number of edges, timings and the
        spec's fields.
    params : pandas.DataFrame
        One row per (child, step, candidate parent) with the true value,
        estimate, standard error and fitting diagnostics.
    """
    t_start = time.time()
    rng = np.random.default_rng(spec.seed)
    net, theta, n_states = build_network(spec, rng)
    nulls = null_candidates(net, spec, rng)
    candidates = {c: list(net.parents[c]) + [j for j, _ in nulls[c]] for c in net.components}
    kinds = {c: ["true"] * len(net.parents[c]) + [k for _, k in nulls[c]] for c in net.components}
    t_sim = time.time()
    traj = simulate_gillespie(net, T_max=spec.T_max, seed=int(rng.integers(2**31)), max_events=5_000_000)
    n_events = len(traj.events)
    t_stats = time.time()
    expo, cnt = candidate_stats(net, traj, candidates)
    del traj
    t_fit = time.time()
    out = []
    for c in net.components:
        cand = candidates[c]
        if not cand:
            continue
        for k in range(n_states[c] - 1):
            f = fit_child_step(expo[c], cnt[c], k, len(cand))
            if f is None:
                continue
            for i, j in enumerate(cand):
                is_null = kinds[c][i] != "true"
                th = 0.0 if is_null else theta[(j, c)]["theta"]
                out.append({"run_id": spec.run_id, "child": c, "step": k, "candidate": j,
                            "kind": kinds[c][i], "true_theta": th, "est": f["est"][i], "se": f["se"][i],
                            "method": f["method"], "full_rank": f["full_rank"], "mle_exists": f["mle_exists"],
                            "act_events": f["act_events"][i], "step_events": f["events"]})
    params = pd.DataFrame(out)
    info = {"run_id": spec.run_id, "events": n_events, "n_edges": len(theta),
            "sec_build": t_sim - t_start, "sec_sim": t_stats - t_sim, "sec_stats": t_fit - t_stats,
            "sec_fit": time.time() - t_fit, **spec.__dict__}
    return info, params
