"""One-call loading and fitting (load_event_log, fit_network, fit_event_log)."""
import importlib
import sys
import warnings

import numpy as np
import pandas as pd
import pytest

from ectbn import Component, Network, Trajectory, fit_event_log, fit_network, simulate_gillespie
from ectbn.io import load_event_log, reconstruct_enriched_trajectory
from ectbn.learn.params import compute_exposures_and_counts, estimate_Q_mle, estimate_theta_multi_parent

STATES = ["up", "down"]
EDGES = [("power", "cooling"), ("power", "server"), ("cooling", "server")]
TRUTH = {("power", "cooling"): 1.5, ("power", "server"): 2.0, ("cooling", "server"): 1.0}


def true_network():
    net = Network()
    for name, fail, repair in [("power", 0.05, 0.5), ("cooling", 0.03, 0.4), ("server", 0.02, 1.0)]:
        net.add_component(Component(name, [[-fail, fail], [repair, -repair]], {1}, STATES))
    for (source, target), theta in TRUTH.items():
        net.add_dependency(source, target, [[0, theta], [0, 0]])
    return net


def simulated_log(T_max, seed=7, start="2015-01-01"):
    traj = simulate_gillespie(true_network(), T_max=T_max, seed=seed)
    return traj, pd.DataFrame([
        (pd.Timestamp(start) + pd.Timedelta(days=e.time), e.component, STATES[e.to_state]) for e in traj.events[1:]
    ], columns=["time", "component", "state"])


def small_log(rows):
    return pd.DataFrame(rows, columns=["time", "component", "state"])


SMALL = small_log([(3, "a", "down"), (4, "b", "down"), (5, "b", "up"), (6, "a", "up"), (20, "b", "down"),
                   (22, "b", "up")])
SMALL_ARGS = dict(edges=[("a", "b")], states=STATES, start=0, end=30)


def test_loading_a_dated_csv_gives_back_the_simulated_trajectory(tmp_path):
    traj, log = simulated_log(2000)
    log.sample(frac=1, random_state=0).to_csv(tmp_path / "log.csv", index=False)   # any row order
    network, loaded = load_event_log(tmp_path / "log.csv", edges=EDGES, states=STATES,
                                     start="2015-01-01", end=pd.Timestamp("2015-01-01") + pd.Timedelta(days=2000))
    assert loaded.T_max == 2000
    assert set(network.edges) == set(EDGES)
    assert len(loaded.events) == len(traj.events)
    for a, b in zip(loaded.events, traj.events):
        assert (a.component, a.from_state, a.to_state, a.states) == (b.component, b.from_state, b.to_state, b.states)
        assert a.time == pytest.approx(b.time, abs=1e-6)


def test_fit_equals_the_underlying_estimator_and_recovers_the_truth():
    traj = simulate_gillespie(true_network(), T_max=60_000, seed=3)
    fit = fit_network(true_network(), traj)
    exposures, counts = compute_exposures_and_counts(true_network(), [traj])
    n = {a: c for (k, _, a), c in counts["server"].items() if k == 0}
    T = {a: t for (k, a), t in exposures["server"].items() if k == 0}
    theta, se, rate, rate_se = estimate_theta_multi_parent(n, T, 2, 0, 1)
    rows = fit.couplings.query("child == 'server' and change == 'up -> down'")
    np.testing.assert_allclose(rows["theta"], theta)
    np.testing.assert_allclose((rows["high"] - rows["low"]) / (2 * 1.96), se)
    assert list(rows["events_active"]) == [sum(c for a, c in n.items() if a[i]) for i in (0, 1)]
    base = fit.rates.query("component == 'server' and change == 'up -> down'").iloc[0]
    assert (base["rate"], base["events"]) == (rate, sum(n.values()))
    assert np.log(base["high"] / base["low"]) / (2 * 1.96) == pytest.approx(rate_se / rate)

    assert fit.network.components["server"].Q[0, 1] == rate
    for (source, target), true in TRUTH.items():
        assert fit.network.edges[source, target][0, 1, 0, 0, 1] == pytest.approx(true, abs=0.15)
        assert fit.network.edges[source, target][0, 0, 0, 0, 1] == 0
    np.testing.assert_allclose([c.Q[0, 1] for c in fit.network.components.values()], [0.05, 0.03, 0.02], rtol=0.1)


def test_rate_without_parents_is_events_over_time():
    fit = fit_event_log(SMALL, **SMALL_ARGS)
    assert fit.network.components["a"].Q[0, 1] == pytest.approx(1 / 27)
    assert fit.network.components["a"].Q[1, 0] == pytest.approx(1 / 3)


def test_ordinary_fit_is_silent():
    _, log = simulated_log(3000)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fit = fit_event_log(log, edges=EDGES, states=STATES, start="2015-01-01", end="2023-06-01")
    assert (fit.couplings["note"] == "").all()
    assert "Couplings" in str(fit) and "Baseline rates" in repr(fit)


def test_several_logs_are_pooled():
    logs = [simulate_gillespie(true_network(), T_max=3000, seed=s) for s in (1, 2)]
    both = fit_network(true_network(), logs)
    assert both.rates["events"].sum() == sum(len(t.events) - 1 for t in logs)
    assert len(both.trajectories) == 2


def test_three_states_and_unseen_changes():
    Q = [[-0.1, 0.1, 0.0], [0.2, -0.3, 0.1], [0.5, 0.0, -0.5]]
    net = Network()
    net.add_component(Component("pump", Q, {2}, ["ok", "worn", "broken"]))
    net.add_component(Component("valve", [[-0.1, 0.1], [1, -1]], {1}))
    net.add_dependency("pump", "valve", [[0, 1.0], [0, 0]])
    fit = fit_network(net, simulate_gillespie(net, T_max=20_000, seed=1))
    np.testing.assert_allclose(fit.network.components["pump"].Q, Q, atol=0.03)
    assert "ok -> broken" not in set(fit.rates["change"])


def test_separation_uses_firth_and_says_so_once():
    log = small_log([(3, "a", "down"), (6, "a", "up"), (10, "b", "down"), (12, "b", "up")])
    with pytest.warns(UserWarning) as caught:
        fit = fit_event_log(log, **SMALL_ARGS)
    messages = [str(w.message) for w in caught]
    assert len(messages) == 2
    assert "Firth's method was used" in messages[0] and "a -> b (up -> down)" in messages[0]
    row = fit.couplings.set_index("change").loc["up -> down"]
    assert row["note"] == "firth" and np.isfinite(row[["theta", "low", "high"]].astype(float)).all()
    # b was never down while a was down, so nothing is known about a's effect on repairs.
    row = fit.couplings.set_index("change").loc["down -> up"]
    assert row["note"] == "not identified" and np.isnan(row["theta"])


def test_unidentified_parents_get_no_number_but_the_network_keeps_the_total_effect():
    net = Network()
    for c in "abc":
        net.add_component(Component(c, [[-0.1, 0.1], [0.5, -0.5]], {1}))
    traj = simulate_gillespie(net, T_max=5000, seed=1)
    # b copies a exactly, so their effects on c cannot be told apart.
    net.add_dependency("a", "c", np.zeros((2, 2)))
    net.add_dependency("b", "c", np.zeros((2, 2)))
    for e in traj.events:
        e.states["b"] = e.states["a"]
    exposures, counts = compute_exposures_and_counts(net, [traj])
    with pytest.warns(UserWarning, match="cannot tell these values apart"):
        fit = fit_network(net, traj)
    on_c = fit.couplings[(fit.couplings["child"] == "c") & (fit.couplings["change"] == "state_0 -> state_1")]
    assert (on_c["note"] == "not identified").all() and on_c["theta"].isna().all()
    assert np.isfinite(fit.rates["rate"]).all()
    total = sum(fit.network.edges[p, "c"][0, 1, 0, 0, 1] for p in "ab")
    pooled = np.log(counts["c"][0, 1, (1, 1)] / exposures["c"][0, (1, 1)]
                    / (counts["c"][0, 1, (0, 0)] / exposures["c"][0, (0, 0)]))
    assert total == pytest.approx(pooled, abs=1e-6)


def test_parent_that_is_never_active_does_not_change_the_baseline():
    log = small_log([(3, "b", "down"), (4, "b", "up"), (9, "a", "down")])
    with pytest.warns(UserWarning, match="cannot tell these values apart"):
        fit = fit_event_log(log, **{**SMALL_ARGS, "end": 9})
    row = fit.rates.query("component == 'b' and change == 'up -> down'").iloc[0]
    assert row["note"] == "" and row["rate"] == pytest.approx(1 / 8)
    assert not fit.network.edges["a", "b"].any()


def test_events_at_the_same_time_are_reported():
    log = small_log([(3, "a", "down"), (3, "b", "down"), (5, "b", "up"), (6, "a", "up"), (20, "b", "down"),
                     (22, "b", "up")])
    with pytest.warns(UserWarning, match="1 events happen at exactly the same time"):
        fit_event_log(log, **SMALL_ARGS)


def test_starting_states_from_argument_and_from_rows_at_the_start():
    log = small_log([(2, "a", "up"), (3, "a", "down"), (4, "b", "down"), (5, "b", "up")])
    with pytest.raises(ValueError, match="initial_states"):
        load_event_log(log, **SMALL_ARGS)
    _, given = load_event_log(log, initial_states={"a": "down"}, **SMALL_ARGS)
    _, in_log = load_event_log(pd.concat([small_log([(0, "a", "down")]), log]), **SMALL_ARGS)
    assert given.events[0].states == in_log.events[0].states == {"a": 1, "b": 0}
    assert len(given.events) == len(in_log.events) == 5


def test_repeated_rows_are_skipped_with_a_warning():
    log = pd.concat([SMALL, small_log([(4.5, "b", "down")])])
    with pytest.warns(UserWarning, match="Skipped 1 rows"):
        _, traj = load_event_log(log, **SMALL_ARGS)
    assert len(traj.events) == len(SMALL) + 1


def test_options():
    log = SMALL.rename(columns={"time": "when", "component": "part", "state": "new"})
    network, _ = load_event_log(log, time_col="when", component_col="part", state_col="new",
                                trigger_states={"a": ["up"]}, **SMALL_ARGS)
    assert network.components["a"].trigger_states == {0} and network.components["b"].trigger_states == {1}
    dated = SMALL.assign(time=pd.Timestamp("2020-01-01") + pd.to_timedelta(SMALL["time"], unit="D"))
    args = {**SMALL_ARGS, "start": "2020-01-01", "end": "2020-01-31"}
    assert load_event_log(dated, time_unit="hour", **args)[1].T_max == 30 * 24
    numbered = SMALL.assign(component=SMALL["component"].map({"a": 101, "b": 102}))
    assert set(load_event_log(numbered, **{**SMALL_ARGS, "edges": [(101, "102")]})[0].components) == {"101", "102"}


@pytest.mark.parametrize("change, message", [
    (dict(edges=[("a", "B")]), "edges name 'B'"),
    (dict(edges=("a", "b")), "list of .parent, child. pairs"),
    (dict(states=["up", "broken"]), "Unknown states in the log: 'down'"),
    (dict(states="up"), "as a list"),
    (dict(states={"a": STATES}), "no entry for 'b'"),
    (dict(states=["up", "up"]), "different state names"),
    (dict(end=21), "1 events happen after"),
    (dict(start=4), "1 events happen before"),
    (dict(end=0), "end must be after start"),
    (dict(start="2015-01-01"), "must be numbers too"),
    (dict(time_col="date"), "no column 'date'"),
    (dict(trigger_states=["broken"]), "'broken' is not a state of 'a'"),
    (dict(initial_states={"c": "up"}), "initial_states names 'c'"),
    (dict(time_unit="days"), "time_unit must be one of"),
])
def test_mistakes_are_explained(change, message):
    with pytest.raises(ValueError, match=message):
        load_event_log(SMALL, **{**SMALL_ARGS, **change})


def test_mistakes_in_the_rows_are_explained():
    with pytest.raises(ValueError, match="row 2 of the data"):
        load_event_log(SMALL.assign(state=["down", None, "up", "up", "down", "up"]), **SMALL_ARGS)
    dated = SMALL.assign(time="2020-01-05")
    with pytest.raises(ValueError, match="must be dates"):
        load_event_log(dated, **SMALL_ARGS)
    dates = {**SMALL_ARGS, "start": "2020-01-01", "end": "2020-02-01"}
    with pytest.raises(ValueError, match="Could not read the times as dates"):
        load_event_log(SMALL.assign(time="soon"), **dates)
    with pytest.raises(ValueError, match="time zone"):
        load_event_log(SMALL.assign(time="2020-01-05T00:00Z"), **dates)


def test_fit_network_arguments():
    net, traj = load_event_log(SMALL, **SMALL_ARGS)
    with pytest.raises(ValueError, match="No trajectories"):
        fit_network(net, [])
    with pytest.raises(TypeError, match="Trajectory objects"):
        fit_network(net, [SMALL])
    with pytest.raises(ValueError, match="regularization"):
        fit_network(net, traj, regularization="l2")
    with pytest.raises(ValueError, match="no data for components"):
        fit_network(true_network(), traj)
    net.components["a"].Q_schedule = [(5.0, net.components["a"].Q)]
    with pytest.raises(ValueError, match="Q_schedule"):
        fit_network(net, traj)


# Clearer errors in the existing functions.

Q2 = [[-0.1, 0.1], [0.5, -0.5]]


@pytest.mark.parametrize("kwargs, message", [
    (dict(trigger_states={"down"}), "set of state numbers"),
    (dict(trigger_states=1), "set of state numbers"),
    (dict(trigger_states={1}, initial_state=-1), "initial_state"),
    (dict(trigger_states={1}, initial_state=2), "initial_state"),
    (dict(trigger_states={1}, state_labels=["up"]), "1 state_labels given for 2 states"),
])
def test_component_mistakes(kwargs, message):
    with pytest.raises(ValueError, match=message):
        Component("a", Q2, **kwargs)


def test_missing_numbers_are_rejected():
    with pytest.raises(ValueError, match="not finite"):
        Component("a", [[np.nan, 0.1], [0.5, -0.5]], {1})
    net = Network()
    net.add_component(Component("a", Q2, {1})); net.add_component(Component("b", Q2, {1}))
    with pytest.raises(ValueError, match="NaN"):
        net.add_dependency("a", "b", [[0, np.nan], [0, 0]])
    with pytest.raises(ValueError, match="not 1.2"):
        net.add_dependency("a", "b", 1.2)
    with pytest.raises(ValueError, match="every component"):
        simulate_gillespie(net, T_max=10, s0={"a": 0})
    with pytest.raises(ValueError, match="not a state number"):
        simulate_gillespie(net, T_max=10, s0={"a": 0, "b": 2})


def test_one_trajectory_can_be_passed_without_a_list():
    net = true_network()
    traj = simulate_gillespie(net, T_max=500, seed=1)
    assert isinstance(traj, Trajectory)
    assert compute_exposures_and_counts(net, traj) == compute_exposures_and_counts(net, [traj])


def test_reconstruct_and_q_estimator_explain_bad_tables():
    net = Network()
    net.add_component(Component("a", Q2, {1}))
    good = pd.DataFrame({"timestamp": [1.0, 2.0], "component_id": "a", "state_before": [0, 1], "state_after": [1, 0]})
    reconstruct_enriched_trajectory(good, net)
    for bad, message in [
        (good.assign(state_after=["down", "up"]), "must hold numbers"),
        (good.assign(timestamp=pd.Timestamp("2020-01-01")), "must hold numbers"),
        (good.assign(timestamp=[-1.0, 2.0]), "negative"),
        (good.assign(timestamp=[1.0, np.nan]), "empty cells"),
        (good.assign(state_after=[5, 0]), "its states are 0..1"),
        (good.drop(columns="state_after"), "no column 'state_after'"),
    ]:
        with pytest.raises(ValueError, match=message):
            reconstruct_enriched_trajectory(bad, net)
    with pytest.raises(ValueError, match="duration_seconds"):
        estimate_Q_mle(good, 2)


def test_suite_without_yaml_says_what_to_install(monkeypatch):
    for name in [m for m in sys.modules if m.startswith("ectbn.suite")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "yaml", None)
    with pytest.raises(ImportError, match=r"ectbn\[suite\]"):
        importlib.import_module("ectbn.suite")
