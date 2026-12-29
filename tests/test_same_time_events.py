"""Events that share a timestamp are all counted, in the order they are listed."""
import warnings

import numpy as np
import pandas as pd
import pytest

from ectbn import Component, Network, fit_event_log
from ectbn.io import load_event_log
from ectbn.learn.params import (
    compute_exposures_and_counts,
    compute_exposures_and_counts_by_prev_state,
    compute_exposures_and_counts_by_tgt_at_event,
    estimate_cims,
    estimate_theta_multi_parent,
)
from ectbn.learn.params.joint_path import joint_path_log_likelihood

from .test_fit import EDGES, STATES, simulated_log

ARGS = {"edges": [("a", "b")], "states": STATES, "start": 0, "end": 30}


def table(rows):
    return pd.DataFrame(rows, columns=["time", "component", "state"])


# b fails at the same time as a, once listed after it (time 3) and once before it (time 20).
TIED = table([(3, "a", "down"), (3, "b", "down"), (5, "b", "up"), (6, "a", "up"),
              (20, "b", "down"), (20, "a", "down"), (22, "b", "up"), (25, "b", "down"), (26, "b", "up")])


def test_every_event_is_counted_in_listed_order():
    network, traj = load_event_log(TIED, **ARGS)
    exposures, counts = compute_exposures_and_counts(network, traj)
    assert counts["a"] == {(0, 1, ()): 2, (1, 0, ()): 1}
    assert counts["b"] == {(0, 1, (1,)): 2, (0, 1, (0,)): 1, (1, 0, (1,)): 3}
    assert exposures["a"] == {(0, ()): 17, (1, ()): 13}
    assert exposures["b"] == {(0, (0,)): 17, (1, (1,)): 5, (0, (1,)): 8}


def test_all_counting_functions_agree():
    network, traj = load_event_log(TIED, **ARGS)
    exposures, counts = compute_exposures_and_counts(network, traj)
    for split in (compute_exposures_and_counts_by_prev_state, compute_exposures_and_counts_by_tgt_at_event):
        T, n = split(network, traj, "a", "b")
        merged_T, merged_n = {}, {}
        for (k, _, a), t in T.items():
            merged_T[k, (a,)] = merged_T.get((k, (a,)), 0) + t
        for (k, l, _, a), c in n.items():
            merged_n[k, l, (a,)] = merged_n.get((k, l, (a,)), 0) + c
        assert merged_T == exposures["b"] and merged_n == counts["b"]
    _, cim_counts, _ = estimate_cims(network, traj)
    assert {(k, l, u): c for (u, k, l), c in cim_counts["b"].items()} == counts["b"]


def test_path_likelihood_includes_same_time_events():
    log = TIED[TIED["component"] == "b"].assign(time=[3, 3, 20, 20, 25, 26])
    base = Network()
    base.add_component(Component("b", [[-0.2, 0.2], [0.5, -0.5]], {1}, STATES))
    _, traj = load_event_log(log, **{**ARGS, "edges": []})
    # 3 failures and 3 repairs; up for 29 and down for 1.
    expected = 3 * np.log(0.2) + 3 * np.log(0.5) - 0.2 * 29 - 0.5 * 1
    assert joint_path_log_likelihood(base, traj, [], []) == pytest.approx(expected)


def test_counting_is_the_limit_of_a_very_short_gap():
    apart = TIED.assign(time=TIED["time"] + np.arange(len(TIED)) * 1e-9)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tied, gap = fit_event_log(TIED, **ARGS), fit_event_log(apart, **ARGS)
    pd.testing.assert_series_equal(tied.rates["events"], gap.rates["events"])
    fail = "component == 'b' and change == 'up -> down'"
    assert tied.rates.query(fail)["rate"].item() == pytest.approx(gap.rates.query(fail)["rate"].item(), rel=1e-6)


def test_times_rounded_to_the_day_barely_change_the_fit():
    _, log = simulated_log(20_000)
    rounded = log.assign(time=log["time"].dt.floor("D"))
    args = {"edges": EDGES, "states": STATES, "start": "2015-01-01",
            "end": pd.Timestamp("2015-01-01") + pd.Timedelta(days=20_000)}
    exact = fit_event_log(log, **args)
    with pytest.warns(UserWarning, match="counted in the order they are listed"):
        fit = fit_event_log(rounded, **args)
    assert fit.rates["events"].sum() == len(log)
    assert fit.rates["rate"].to_numpy() == pytest.approx(exact.rates["rate"].to_numpy(), rel=0.05)
    fails = fit.couplings["change"] == "up -> down"
    assert fit.couplings["theta"][fails].to_numpy() == pytest.approx(
        exact.couplings["theta"][fails].to_numpy(), abs=0.05)


def test_event_in_a_situation_that_never_lasted_is_left_out_with_a_warning():
    # b only ever fails at the moment a does and a recovers at once, so "a down, b up" lasts no time.
    log = table([(3, "a", "down"), (3, "b", "down"), (4, "a", "up"), (5, "b", "up"), (9, "b", "down"), (10, "b", "up")])
    with pytest.warns(UserWarning, match="1 events are left out"):
        fit = fit_event_log(log, **ARGS)
    row = fit.rates.query("component == 'b' and change == 'up -> down'").iloc[0]
    assert row["events"] == 1 and row["rate"] == pytest.approx(1 / 27)
    with pytest.warns(UserWarning, match="2 events are left out"):
        *_, rate, _ = estimate_theta_multi_parent({(0,): 1, (1,): 2}, {(0,): 10.0}, 1, 0, 1, "firth")
    assert np.isfinite(rate)


def test_every_event_left_out_gives_no_row():
    # b recovers the moment it fails, so it never spends time down.
    log = table([(3, "b", "down"), (3, "b", "up"), (5, "a", "down"), (6, "a", "up")])
    with pytest.warns(UserWarning, match="1 events are left out"):
        fit = fit_event_log(log, **ARGS)
    assert fit.rates.query("component == 'b'")["change"].tolist() == ["up -> down"]
