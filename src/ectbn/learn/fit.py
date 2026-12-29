"""
Fit a whole network in one call.

:func:`fit_event_log` goes from an event-log file to a fitted network.
:func:`fit_network` does the same from trajectories. Both only organise the
data: every coupling comes from
:func:`ectbn.learn.params.estimate_theta_multi_parent`.
"""

import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ectbn.learn.params.sufficient_stats import as_trajectory_list, compute_exposures_and_counts
from ectbn.learn.params.theta import FirthConvergenceWarning, estimate_theta_multi_parent
from ectbn.model.component import Component
from ectbn.model.network import Network
from ectbn.simulate.trajectory import Trajectory

Z95 = 1.96


@dataclass(repr=False)
class FitResult:
    """
    A fitted network and its estimates. ``print`` it to see both tables.

    Attributes
    ----------
    network : ectbn.Network
        The fitted network, ready to simulate.
    couplings : pandas.DataFrame
        One row per parent, child and observed change of the child: ``parent``,
        ``child``, ``change``, ``theta``, its 95% interval ``low`` to ``high``,
        ``multiplier`` (``exp(theta)``), ``events_active`` (how many of these
        changes happened while the parent was in a trigger state) and ``note``.
    rates : pandas.DataFrame
        One row per component and observed change: the baseline ``rate``, its 95%
        interval ``low`` to ``high``, the number of ``events`` and ``note``.
    trajectories : list of ectbn.Trajectory
        The data that was fitted.

    Notes
    -----
    ``note`` is empty for a plain maximum-likelihood estimate. Otherwise it is

    * ``firth``: Firth's method was used;
    * ``unreliable``: Firth's method did not converge; do not use the number;
    * ``not identified``: the data cannot separate this value from others, so
      no estimate or interval is given.
    """

    network: Network
    couplings: pd.DataFrame
    rates: pd.DataFrame
    trajectories: list[Trajectory]

    def __repr__(self):
        """Return both tables as text."""
        def show(table):
            return "(none)" if table.empty else table.to_string(index=False, float_format=lambda x: f"{x:.3g}")
        return f"Couplings\n{show(self.couplings)}\n\nBaseline rates\n{show(self.rates)}"


def _identified(X: np.ndarray) -> np.ndarray:
    """Which coefficients of a design matrix are determined by the data."""
    _, s, vt = np.linalg.svd(X)
    rank = int((s > s.max() * max(X.shape) * np.finfo(float).eps).sum())
    return np.all(np.abs(vt[rank:]) < 1e-9, axis=0)


def _estimate(n: dict, T: dict, n_parents: int, k: int, l: int, regularization: str):
    """
    Fit one transition; return ``(theta, se, rate, log-rate se, notes)``, notes starting with the rate's.

    A parent whose column adds nothing to the design (never active, always
    active, or determined by the parents before it) is left out of the fit and
    gets 0. The remaining fit has the same fitted rates.
    """
    configs = [a for a, t in T.items() if t > 0]
    X = np.array([[1.0, *a] for a in configs])
    known = _identified(X)
    kept: list[int] = []
    for i in range(n_parents):
        if np.linalg.matrix_rank(X[:, [0, *(j + 1 for j in kept), i + 1]]) == len(kept) + 2:
            kept.append(i)

    def reduced(table):
        return {tuple(a[i] for i in kept): table[a] for a in configs if a in table}

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        kept_theta, kept_se, rate, rate_se = estimate_theta_multi_parent(
            reduced(n), reduced(T), len(kept), k, l, regularization)
    theta, se = np.zeros(n_parents), np.full(n_parents, np.nan)
    theta[kept], se[kept] = kept_theta, kept_se

    note = "firth" if regularization == "firth" else ""
    for w in caught:
        if issubclass(w.category, FirthConvergenceWarning):
            note = "unreliable"
        elif "Complete separation" in str(w.message):
            note = note or "firth"
        else:
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    return theta, se, rate, rate_se / rate, [note if ok else "not identified" for ok in known]


def fit_network(
    network: Network,
    trajectories: Trajectory | Iterable[Trajectory],
    regularization: str = "none",
) -> FitResult:
    """
    Estimate every baseline rate and coupling of a network.

    For each change of each component, the baseline rate and one coupling per
    parent are estimated together, so the parents' effects are not counted in
    the baseline. Parents act through their current state only.

    Parameters
    ----------
    network : ectbn.Network
        Which components, states, trigger states and edges to fit. Its rates
        and couplings are ignored.
    trajectories : ectbn.Trajectory or iterable of ectbn.Trajectory
        One or more logs of the same system.
    regularization : {'none', 'firth'}, optional
        ``'none'`` (default) is plain maximum likelihood, switching to Firth's
        method where that has no finite answer. ``'firth'`` uses Firth's method
        for every component with parents, which can help with little data.

    Returns
    -------
    FitResult
        The fitted network and tables of estimates with 95% intervals.

    Raises
    ------
    ValueError
        If there are no trajectories, ``regularization`` is unknown, a network
        component is missing from a trajectory, or a component has a
        ``Q_schedule``.

    Warns
    -----
    UserWarning
        If some estimates needed Firth's method, are unreliable or are not
        identified, or if some events happen at the same time as another event.

    Notes
    -----
    * A change that was never seen gets rate 0 and no row in the tables.
    * Values that are not identified are missing from the tables, but the
      fitted network still needs numbers. A parent that adds nothing to the
      parents listed before it gets 0, and its effect, if any, is part of
      theirs or of the baseline rate. The network has the same rates in every
      situation that was observed, but do not trust it for others.
    * Events with the same time are all counted, in the order they are listed:
      a child that changes at the same time as its parent counts as affected
      by the parent's change only if it is listed after it.
    * An event is left out if its situation (the component's own state and
      which parents are active) never lasted any time in the data, because it
      has no finite rate.
    """
    if regularization not in ("none", "firth"):
        raise ValueError(f"regularization must be 'none' or 'firth', got {regularization!r}.")
    trajectories = as_trajectory_list(trajectories)
    if not trajectories:
        raise ValueError("No trajectories to fit.")
    scheduled = [cid for cid, comp in network.components.items() if comp.Q_schedule]
    if scheduled:
        raise ValueError(
            f"fit_network estimates constant rates, but {scheduled} have a Q_schedule. "
            "Fit each period separately, with a network that has no Q_schedule."
        )

    exposures, counts = compute_exposures_and_counts(network, trajectories)
    fitted = Network()
    thetas: dict[tuple[str, str], np.ndarray] = {}
    couplings, rates = [], []
    left_out = 0
    for cid, comp in network.components.items():
        parents, m = network.parents[cid], comp.n_states
        Q = np.zeros((m, m))
        for p in parents:
            thetas[p, cid] = np.zeros((m, m))
        for k in range(m):
            T = {a: t for (state, a), t in exposures[cid].items() if state == k and t > 0}
            for l in range(m):
                seen = {a: c for (i, j, a), c in counts[cid].items() if (i, j) == (k, l)}
                n = {a: c for a, c in seen.items() if a in T}
                total = sum(n.values())
                left_out += sum(seen.values()) - total
                if total == 0:
                    continue
                change = f"{comp.get_label(k)} -> {comp.get_label(l)}"
                if parents:
                    theta, se, rate, log_se, notes = _estimate(n, T, len(parents), k, l, regularization)
                else:
                    theta, se, rate, log_se, notes = [], [], total / sum(T.values()), total ** -0.5, [""]
                Q[k, l] = rate
                shown = np.nan if notes[0] == "not identified" else rate
                rates.append({
                    "component": cid, "change": change, "rate": shown,
                    "low": shown * np.exp(-Z95 * log_se), "high": shown * np.exp(Z95 * log_se),
                    "events": total, "note": notes[0],
                })
                for i, p in enumerate(parents):
                    thetas[p, cid][k, l] = theta[i]
                    shown = np.nan if notes[i + 1] == "not identified" else theta[i]
                    couplings.append({
                        "parent": p, "child": cid, "change": change, "theta": shown,
                        "low": shown - Z95 * se[i], "high": shown + Z95 * se[i], "multiplier": np.exp(shown),
                        "events_active": sum(c for a, c in n.items() if a[i]), "note": notes[i + 1],
                    })
        np.fill_diagonal(Q, -Q.sum(axis=1))
        fitted.add_component(Component(
            cid, Q, set(comp.trigger_states), list(comp.state_labels), comp.initial_state,
        ))
    for (source, target) in network.edges:
        fitted.add_dependency(source, target, thetas[source, target])

    result = FitResult(
        network=fitted,
        couplings=pd.DataFrame(couplings, columns=[
            "parent", "child", "change", "theta", "low", "high", "multiplier", "events_active", "note"]),
        rates=pd.DataFrame(rates, columns=["component", "change", "rate", "low", "high", "events", "note"]),
        trajectories=trajectories,
    )
    _warn_about(result, regularization, left_out)
    return result


def _warn_about(result: FitResult, regularization: str, left_out: int) -> None:
    """Give one readable warning per kind of problem in a fit."""
    tied = sum(
        after.time == before.time
        for traj in result.trajectories for before, after in zip(traj.events, traj.events[1:])
    )
    if tied:
        warnings.warn(
            f"{tied} events happen at exactly the same time as the event before them. They are counted in the order "
            "they are listed, which decides what counts as cause and effect. Check that order, or use more precise "
            "times.",
            UserWarning, stacklevel=3,
        )
    if left_out:
        warnings.warn(
            f"{left_out} events are left out because they happened in a situation that never lasted any time, which "
            "gives them no finite rate. Use more precise times if you have them.",
            UserWarning, stacklevel=3,
        )
    advice = {
        "firth": "The plain estimate would be infinite, usually because no event happened while a parent was active "
                 "or inactive. Firth's method was used. Trust the interval more than the number",
        "unreliable": "Firth's method did not converge. Do not use these values",
        "not identified": "The data cannot tell these values apart, for example because a parent was never in a "
                          "trigger state or two parents always change together. Remove or merge a parent",
    }
    if regularization == "firth":
        del advice["firth"]
    table = result.couplings
    for note, text in advice.items():
        rows = table[table["note"] == note]
        if len(rows):
            where = "; ".join(f"{r.parent} -> {r.child} ({r.change})" for r in rows.itertuples())
            warnings.warn(f"{text}. Affected: {where}.", UserWarning, stacklevel=3)


def fit_event_log(
    source,
    *,
    edges: Iterable[tuple[str, str]],
    states: Sequence | Mapping[str, Sequence],
    start,
    end,
    regularization: str = "none",
    **options,
) -> FitResult:
    """
    Fit a network to an event log in one call.

    Same as :func:`ectbn.io.load_event_log` followed by :func:`fit_network`.

    Parameters
    ----------
    source : str, pathlib.Path or pandas.DataFrame
        A CSV file or table with one row per change: the time, the component and
        its **new** state.
    edges : iterable of (str, str)
        Which component can affect which, as ``(parent, child)``. These are not
        learned from the data.
    states : sequence, or mapping of str to sequence
        State names in order, the normal state first, such as
        ``["up", "down"]``. Use a mapping if components have different states.
    start, end : number or date
        When watching started and stopped, in the same form as the log's times.
    regularization : {'none', 'firth'}, optional
        See :func:`fit_network`.
    **options
        Passed to :func:`ectbn.io.load_event_log`: ``time_unit``,
        ``trigger_states``, ``initial_states``, ``time_col``,
        ``component_col`` and ``state_col``.

    Returns
    -------
    FitResult
        The fitted network and tables of estimates with 95% intervals.

    Examples
    --------
    >>> import pandas as pd
    >>> log = pd.DataFrame(
    ...     [(3, "power", "down"), (4, "server", "down"), (5, "server", "up"), (6, "power", "up"),
    ...      (20, "server", "down"), (22, "server", "up")], columns=["time", "component", "state"])
    >>> fit = fit_event_log(log, edges=[("power", "server")], states=["up", "down"], start=0, end=30)
    >>> list(fit.network.components)
    ['power', 'server']
    """
    from ectbn.io.event_log import load_event_log

    network, trajectory = load_event_log(source, edges=edges, states=states, start=start, end=end, **options)
    return fit_network(network, trajectory, regularization=regularization)
