"""
Fit a network to an event log: from a CSV file to couplings you can simulate.

The script first writes a made-up log (so you can run it as is, and compare the
fit with the truth), then treats that file as if it were yours. To use your own
data, replace the file name, the dates, the states and the list of edges.
docs/guide.md explains every step.

Run:
    python examples/03_fit_your_event_log.py
"""
import pandas as pd

from ectbn import Component, Network, fit_event_log, simulate_gillespie
from ectbn.io import trajectory_to_event_log

START, END = "2015-01-01", "2025-01-01"
STATES = ["up", "down"]
EDGES = [("power", "cooling"), ("power", "server"), ("cooling", "server")]


def write_made_up_log(path):
    """Simulate ten years of a small system and save it as a plain CSV."""
    net = Network()
    for name, fail, repair in [("power", 0.05, 0.5), ("cooling", 0.03, 0.4), ("server", 0.02, 1.0)]:
        net.add_component(Component(name, [[-fail, fail], [repair, -repair]], trigger_states={1}))
    for source, target, theta in [("power", "cooling", 1.5), ("power", "server", 2.0), ("cooling", "server", 1.0)]:
        net.add_dependency(source, target, [[0, theta], [0, 0]])

    days = (pd.Timestamp(END) - pd.Timestamp(START)).days
    log = trajectory_to_event_log(simulate_gillespie(net, T_max=days, seed=7))
    pd.DataFrame({
        "time": (pd.Timestamp(START) + pd.to_timedelta(log["timestamp"], unit="D")).dt.round("s"),
        "component": log["component_id"],
        "state": log["state_after"].map(lambda s: STATES[s]),
    }).to_csv(path, index=False)


if __name__ == "__main__":
    write_made_up_log("my_log.csv")

    fit = fit_event_log("my_log.csv", edges=EDGES, states=STATES, start=START, end=END)
    print(fit)
    # fit.network is the fitted network; fit.couplings and fit.rates are pandas tables.
