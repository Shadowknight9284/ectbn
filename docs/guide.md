# ectbn user guide

This guide takes you from installing `ectbn` to fitting your own event log. You need basic Python and NumPy.
You do not need to know the theory of Markov chains.

Every code block runs as shown, in order, and prints the output below it. The test suite checks this.

1. [What ectbn does](#1-what-ectbn-does)
2. [Your first network](#2-your-first-network)
3. [Fit your own event log](#3-fit-your-own-event-log)
4. [Use the fitted network](#4-use-the-fitted-network)
5. [When the path to failure matters](#5-when-the-path-to-failure-matters)
6. [Exact answers for small networks](#6-exact-answers-for-small-networks)
7. [Which function do I need?](#7-which-function-do-i-need)
8. [Errors and warnings](#8-errors-and-warnings)
9. [Limits to know about](#9-limits-to-know-about)

## 1. What ectbn does

You have several parts that switch between a few states, such as `up` and `down`. When one part fails, others may
fail faster. `ectbn` lets you:

- **simulate** such a system, and
- **estimate** from a log of past events how strongly each part affects the others.

| Word | Meaning |
|---|---|
| component | one part of the system, with a few numbered states (0 is usually "working") |
| rate | how often a change happens, in events per unit of time. A failure rate of 0.05 per day is about one failure every 20 days of working time |
| `Q` | a component's table of rates when no parent is affecting it (its *baseline*). `Q[k, l]` is the rate of going from state `k` to state `l` |
| parent, child | an arrow `power -> server` means the parent (`power`) can change the rates of the child (`server`) |
| trigger state | a state of the parent that affects its children, usually "down" |
| `theta` | the size of the effect. While the parent is in a trigger state, the child's rate is multiplied by `exp(theta)` |

| `theta` | the child's rate is multiplied by |
|---|---|
| 0 | 1 (no effect) |
| 0.7 | 2 |
| 1.6 | 5 |
| -0.7 | 0.5 (slower) |

**It suits your data if** you know the time of every change, the components have a few clear states, and you already know
which component could affect which. **It does not** find the arrows for you, and it does not handle states seen only at
occasional inspections.

Install it with:

```bash
pip install ectbn
```

## 2. Your first network

A generator fails about every 20 days and takes about 2 days to repair. While it is down, the transformer fails 5 times
as fast.

```python
import numpy as np
from ectbn import Component, Network, simulate_gillespie

network = Network()
network.add_component(Component(
    "generator",
    Q=[[-0.05, 0.05],     # up -> down: 0.05 per day
       [0.50, -0.50]],    # down -> up: 0.50 per day
    trigger_states={1},   # it affects its children while in state 1 (down)
    state_labels=["up", "down"],
))
network.add_component(Component(
    "transformer", Q=[[-0.02, 0.02], [0.30, -0.30]], trigger_states={1}, state_labels=["up", "down"],
))
network.add_dependency("generator", "transformer", [
    [0.0, np.log(5)],     # up -> down: 5 times as fast
    [0.0, 0.0],           # down -> up: not affected
])

trajectory = simulate_gillespie(network, T_max=20_000, seed=1)
print("generator up:  ", round(trajectory.component_availability("generator"), 3))
print("transformer up:", round(trajectory.component_availability("transformer"), 3))
print("both up:       ", round(trajectory.system_availability(), 3))
```

```text
generator up:   0.916
transformer up: 0.919
both up:        0.848
```

Three rules for `Q`: rates off the diagonal are zero or positive, each row adds up to 0, and all components use the same
unit of time. Here that unit is days, so `T_max` is in days too.

To see the simulated events as a table (row 0 is the starting state, so this skips it):

```python
print(trajectory.to_dataframe().iloc[1:4].round(2).to_string(index=False))
```

```text
 time   component  from_state  to_state  state_generator  state_transformer
15.33 transformer         0.0       1.0                0                  1
30.69 transformer         1.0       0.0                0                  0
56.40   generator         0.0       1.0                1                  0
```

To draw the network and the first 200 days (the trajectory plot handles two-state components only):

```python
from ectbn.viz import plot_network, plot_trajectory

plot_network(network, save_path="network.png")
plot_trajectory(simulate_gillespie(network, T_max=200, seed=1), save_path="trajectory.png")
```

Leave out `save_path` to show the picture instead of saving it.

## 3. Fit your own event log

The complete script for this section is [`examples/03_fit_your_event_log.py`](../examples/03_fit_your_event_log.py).
Copy it and change the file name, dates, states and arrows. It needs a version of `ectbn` after
0.1.1; if `fit_event_log` cannot be imported, run `pip install --upgrade ectbn`.

### What your file should look like

One row per change, with the time, the component and its **new** state:

```text
time,component,state
2015-01-08 01:48:25,server,down
2015-01-08 06:23:48,cooling,down
2015-01-08 15:55:10,server,up
```

You also need two things that are not in the file:

- **When you started and stopped watching.** The quiet time before the first event and after the last one counts as
  evidence too. Without it, rates come out too high.
- **What state each component was in at the start.** This is taken to be the first state (up) unless you say otherwise.

So that you can run this section and compare the fit with the truth, first make a pretend log. It covers ten years of
three components: `power` affects `cooling` and `server`, and `cooling` affects `server`. Skip this block when you use
your own file.

```python
import pandas as pd
from ectbn.io import trajectory_to_event_log

START, END = "2015-01-01", "2025-01-01"
STATES = ["up", "down"]        # state 0, state 1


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


write_made_up_log("my_log.csv")
```

The true values of `theta` for failures are 1.5 (`power -> cooling`), 2.0 (`power -> server`) and 1.0
(`cooling -> server`). Repairs are not affected, so their true values are 0.

### Fit it

```python
from ectbn import fit_event_log

fit = fit_event_log(
    "my_log.csv",
    states=STATES,       # in order, the normal state first
    edges=[("power", "cooling"), ("power", "server"), ("cooling", "server")],   # (parent, child)
    start=START,         # when watching started and stopped
    end=END,
)
print(fit)
```

```text
Couplings
 parent   child     change  theta    low  high  multiplier  events_active note
  power  server up -> down   2.08   1.71  2.46        8.03             52     
cooling  server up -> down   1.08  0.636  1.52        2.93             26     
  power  server down -> up 0.0258  -0.39 0.442        1.03             31     
cooling  server down -> up  0.205 -0.262 0.673        1.23             22     
  power cooling up -> down   1.15  0.758  1.54        3.15             34     
  power cooling down -> up  0.245 -0.212 0.703        1.28             22     

Baseline rates
component     change   rate    low   high  events note
   server up -> down 0.0156 0.0118 0.0205     110     
   server down -> up   1.05   0.83   1.33     110     
  cooling up -> down  0.033 0.0271 0.0401     133     
  cooling down -> up  0.399  0.332  0.481     133     
    power up -> down 0.0521 0.0448 0.0605     171     
    power down -> up  0.461  0.397  0.536     171     
```

That is the whole job. It reads the dates, counts the events and the time at risk under every combination of active
parents, and estimates the baseline rates and couplings together.

`fit.couplings` and `fit.rates` are the two tables, as pandas DataFrames. `fit.network` is the fitted network.

### Read the result

- `theta` is the estimate, and `low` to `high` is its 95% interval. `multiplier` is `exp(theta)`.
- `events_active` is how many of those changes happened while the parent was down. Small numbers mean wide intervals.
- `rate` is the baseline rate per day, while no parent is down.
- All three failure intervals are above 0: the log shows that each of these parents goes with faster failures.
- All three repair intervals include 0: the log shows no clear effect on repairs. That is not proof of no effect. A wide
  interval means there is not enough data to tell.
- Here every interval contains the true value. With 95% intervals, expect about 1 in 20 to miss.

The result shows what goes together after allowing for the listed parents. If something outside the network, such as a
storm, hits two components at once, it can look as if one affects the other.

### If your data look different

| Your data | What to add |
|---|---|
| other column names | `time_col="when", component_col="unit", state_col="status"` |
| times are numbers, not dates | give `start` and `end` as numbers too, such as `start=0, end=3653` |
| you want rates per hour | `time_unit="hour"` (for dates only) |
| something was already down at the start | `initial_states={"server": "down"}` |
| a state other than the last one affects the children | `trigger_states=["worn", "broken"]` |
| components have different states | `states={"pump": ["ok", "worn", "broken"], "valve": ["up", "down"]}` |
| very few events | `regularization="firth"` |
| a pandas table instead of a file | pass the table |

**Several separate logs** of the same system can be fitted together. Load each one, then fit them all:

```python
from ectbn import fit_network
from ectbn.io import load_event_log

settings = dict(states=STATES, edges=list(fit.network.edges))
log = pd.read_csv("my_log.csv")
network, first = load_event_log(log[log["time"] < "2020-01-01"], start=START, end="2020-01-01", **settings)
initial = {name: STATES[state] for name, state in first.events[-1].states.items()}
_, second = load_event_log(log[log["time"] >= "2020-01-01"], start="2020-01-01", end=END,
                           initial_states=initial, **settings)
together = fit_network(network, [first, second])
print(together.couplings[["parent", "child", "change", "theta"]].round(2).head(3).to_string(index=False))
```

```text
 parent  child     change  theta
  power server up -> down   2.08
cooling server up -> down   1.08
  power server down -> up   0.03
```

Here the two logs are the two halves of the same file, so the estimates match the ones above.

## 4. Use the fitted network

`fit.network` is an ordinary network, so you can simulate it. Start by checking that it reproduces the data:

```python
from ectbn import run_batch

fitted, observed = fit.network, fit.trajectories[0]
days = observed.T_max

if __name__ == "__main__":
    runs = run_batch(fitted, T_max=days, n_replications=200, n_workers=2)
    for name in fitted.components:
        print(f"{name:8} log {observed.component_availability(name):.3f}   "
              f"model {runs['component_avail_mean'][name]:.3f}")
    print(f"all up   log {observed.system_availability():.3f}   model {runs['system_avail_mean']:.3f}")
```

```text
server   log 0.973   model 0.973
cooling  log 0.912   model 0.913
power    log 0.899   model 0.900
all up   log 0.806   model 0.811
```

The two columns should be close. A large gap means the model misses something. A small gap does not prove the model is
right, because it was fitted to the same log.

`run_batch` uses several processes. In a script on Windows or macOS, keep it under `if __name__ == "__main__":` as above.

Now ask a "what if" question. Suppose power never affected the server directly:

```python
what_if = Network()
for component in fitted.components.values():
    what_if.add_component(component)
for (source, target), theta in fitted.edges.items():
    if (source, target) != ("power", "server"):
        what_if.add_dependency(source, target, theta)

if __name__ == "__main__":
    changed = run_batch(what_if, T_max=days, n_replications=200, n_workers=2)
    print(f"server up: {runs['component_avail_mean']['server']:.3f} now, "
          f"{changed['component_avail_mean']['server']:.3f} without the effect")
```

```text
server up: 0.973 now, 0.984 without the effect
```

This answer is only as good as the reading that `power` *causes* the server failures.

To save a network and load it later:

```python
import json

with open("fitted.json", "w") as f:
    json.dump(fitted.to_dict(), f)
with open("fitted.json") as f:
    again = Network.from_dict(json.load(f))
print(list(again.components))
```

```text
['server', 'cooling', 'power']
```

## 5. When the path to failure matters

Sometimes it matters not only that a parent is down, but how it got there. A pump that breaks suddenly may do more harm
than one that wore out slowly.

This needs a parent with **three or more states**. With only up and down, a parent that is down was always up before, so
its previous state tells you nothing new after its first change.

Here the pump can be `healthy` (0), `worn` (1) or `broken` (2). A full `theta` has five positions:

```text
theta[pump's previous state, pump's current state, child's state when the pump last changed, child from, child to]
```

Use `:` for the third position when it should not matter, which is the usual choice.

```python
theta = np.zeros((3, 3, 2, 2, 2))
theta[0, 2, :, 0, 1] = 2.5    # healthy -> broken: valve fails exp(2.5) = 12 times as fast
theta[1, 2, :, 0, 1] = 0.3    # worn -> broken:    valve fails exp(0.3) = 1.3 times as fast

pump_system = Network()
pump_system.add_component(Component("pump", trigger_states={2}, Q=[
    [-0.07, 0.05, 0.02],
    [0.30, -0.45, 0.15],
    [1.00, 0.00, -1.00],
]))
pump_system.add_component(Component("valve", [[-0.1, 0.1], [1.0, -1.0]], trigger_states={1}))
pump_system.add_dependency("pump", "valve", theta)

history = simulate_gillespie(pump_system, T_max=100_000, seed=3)
```

To estimate the two effects separately, split the data by the pump's previous state:

```python
from ectbn.learn.params import compute_exposures_and_counts_by_prev_state, estimate_theta_by_previous_state

exposures, counts = compute_exposures_and_counts_by_prev_state(pump_system, history, "pump", "valve")
by_path = estimate_theta_by_previous_state(exposures, counts, k=0, l=1, src_prev_values=[0, 1])
for previous, name in [(0, "sudden "), (1, "gradual")]:
    estimate, se = by_path[previous]
    print(f"{name} {estimate:.2f} (95% interval {estimate - 1.96 * se:.2f} to {estimate + 1.96 * se:.2f})")
```

```text
sudden  2.54 (95% interval 2.45 to 2.63)
gradual 0.21 (95% interval 0.05 to 0.37)
```

Compare that with the fit from section 3, which looks only at the pump's current state:

```python
pooled = fit_network(pump_system, history).couplings
print(pooled[["change", "theta", "low", "high"]].round(2).to_string(index=False))
```

```text
            change  theta   low  high
state_0 -> state_1   1.81  1.76  1.87
state_1 -> state_0  -0.05 -0.12  0.03
```

It gives one number for failures (`state_0 -> state_1`) that fits neither path.

**Is the split worth it on your data?** The two estimates use separate parts of the log, so you can compare them directly.
As a rough guide, a value of `z` beyond 2 or -2 is evidence that the path matters:

```python
(a, se_a), (b, se_b) = by_path[0], by_path[1]
print("z =", round((a - b) / np.sqrt(se_a**2 + se_b**2), 1))
```

```text
z = 25.3
```

If `z` is small, use the simpler model from section 3. These functions look at one arrow at a time and ignore the child's
other parents. `estimate_theta_by_tgt_at_event` does the same split for the third position of `theta`.

## 6. Exact answers for small networks

For a few components you can get long-run averages without simulation. The number of combined states grows very fast, so
this is for small networks only.

```python
from ectbn.inference import (
    build_joint_generator, enumerate_enriched_states, exact_availabilities, stationary_distribution,
)

states, names = enumerate_enriched_states(fitted)
long_run = stationary_distribution(build_joint_generator(fitted, states, names))
availability, all_up = exact_availabilities(long_run, states, names)
print(len(states), "combined states")
print({name: round(value, 3) for name, value in availability.items()}, "all up:", round(all_up, 3))
```

```text
512 combined states
{'server': 0.973, 'cooling': 0.913, 'power': 0.899} all up: 0.81
```

These agree with the simulated values in section 4.

## 7. Which function do I need?

| I want to | Use |
|---|---|
| simulate once | `simulate_gillespie` |
| simulate many times and average | `run_batch` |
| save a simulation as an event log | `ectbn.io.trajectory_to_event_log` |
| fit an event log from a file or table | `fit_event_log` |
| load an event log without fitting it | `ectbn.io.load_event_log` |
| fit trajectories you already have | `fit_network` |
| fit one change of one child, from counts and times | `ectbn.learn.params.estimate_theta_multi_parent` |
| fit with little data | any of these fits, with `regularization="firth"` |
| add prior knowledge about one `theta` | `ectbn.learn.params.estimate_theta_map` |
| split an effect by the parent's previous state | `ectbn.learn.params.estimate_theta_by_previous_state` |
| find follow-on failures within a time window | `Trajectory.detect_cascades` |
| let rates change on known dates | `Component(..., Q_schedule=[(time, new_Q), ...])` |
| get exact long-run values for a small network | `ectbn.inference` |
| test the estimators on many random networks | `python -m ectbn.suite run sweeps/demo.yaml --out out/` (from a clone of the repository, after `pip install "ectbn[suite]"`) |

Every function has a full description: `help(simulate_gillespie)`.

## 8. Errors and warnings

Most messages say what to change. These need a little more explanation:

| Message | What it means and what to do |
|---|---|
| `The first row for 'x' says it became 'up'` | The log says a component came back up, but nothing says it went down. It was probably down when watching started: use `initial_states`. |
| `Skipped 12 rows that repeat the state` | A component was reported `down` twice in a row. Harmless if it is a repeated report. If a repair is missing between the two, the fit will be off. |
| `events happen at exactly the same time` | Common when times are rounded to the day or hour. All of them are counted, in the order of the rows, so if a child fails at the same time as its parent, the parent only gets the credit when its row comes first. Put such rows in the order they really happened. If you don't know the order, don't trust the effects. |
| `events are left out` | These events happened in a situation that never lasted any time, such as a repair at the same time as the failure. That gives no finite rate. Use more precise times. |
| `edges name 'x', which never appear in the log` | Check the spelling. A component that never changed cannot be fitted, so leave it out. |
| `The plain estimate would be infinite` (note `firth`) | Often no such event happened while a parent was down. Firth's method gives a finite number. Trust the wide interval more than the number. |
| `The data cannot tell these values apart` (note `not identified`) | For example, a parent was never down, or two parents are always down together. Remove or merge a parent. |
| `did not converge` (note `unreliable`) | Do not use these values. |
| `Row sums are not zero` | Each row of `Q` must add up to 0. The diagonal is minus the sum of the other entries. |
| `Event log inconsistency for 'x'` | Only from `reconstruct_enriched_trajectory`: a row's `state_before` is not the state that the earlier rows left the component in. |

## 9. Limits to know about

- **The arrows come from you.** `ectbn` does not discover them. `infer_network_topology` also needs your list of arrows,
  despite its name.
- **Do not add a fitted `theta` to the rates from `infer_network_topology` or `estimate_Q_from_events`.** Those rates
  average over the times when parents were active, so the parents' effect would be counted twice. `fit_event_log`
  and `fit_network` estimate both together and avoid this.
- **Two Bayesian functions give intervals that are too narrow** in version 0.1.1: `estimate_theta_mcmc` and
  `estimate_theta_hierarchical_mcmc` treat the baseline rate as known exactly. The problem is worst when there are few
  events while the parent is inactive. Use `estimate_theta_multi_parent` or `estimate_theta_map` for intervals.
- **`proportional_hazards_test` needs care.** It expects event times on a clock that runs only while the parent is active.
  With ordinary calendar times it often reports a problem that is not there.
- **Effects do not fade.** While the parent stays down, the multiplier stays the same, whether the parent failed a minute
  or a month ago.
- **The previous state at the start is unknown** in most real logs. The section 5 functions leave out each parent's time
  before its first change; the section 3 fit does not need it.
- **Warm-up is ignored when fitting.** `warmup` affects availability figures only. The estimators use the whole trajectory.
- The interface may still change in 0.x versions. Report problems at
  <https://github.com/Shadowknight9284/ectbn/issues>.
