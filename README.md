# ectbn

**Coupled continuous-time Markov chains with event-triggered enriched state.**

[![PyPI](https://img.shields.io/pypi/v/ectbn)](https://pypi.org/project/ectbn/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24706834.svg)](https://doi.org/10.5281/zenodo.24706834)

> **Status: research code, v0.1.1.** The API may change in later 0.x releases.

`ectbn` models cascading failures in networks of interacting components. Each component is
its own continuous-time Markov chain, and a directed edge multiplies a child's transition rate
by $e^{\theta}$ when the parent is in a trigger context. This is a generalization of CTBN-style
factored models: CTBN tools (for example `pyagrum.ctbn` in pyAgrum) condition a node's rates
on its parents' **current** states only. In `ectbn` the coupling can also depend on **how the
parent got there** (its previous state) and on **the child's state when the parent last
changed**. Without enrichment (and with rates constant in time), a network is exactly a
CTBN whose intensity matrices have a product form, each parent multiplying a rate by its own
factor; `ectbn.model.to_cims` converts it. With one parent per node, any CTBN can be written
this way, provided each transition is possible under every parent state or under none. The
package simulates the joint process exactly without building its exponentially large joint
state space, and estimates the couplings from event logs. The work is motivated by coupled
failures in power grids and other engineered networks; an application to grid outage data is
in progress.

> **Not the event-driven CTBN.** "ECTBN" is also the acronym for the *event-driven continuous
> time Bayesian network* of [Bhattacharjya et al. (AAAI 2020)](https://doi.org/10.1609/aaai.v34i04.5725).
> That is a different model, and this package does not implement it. There, external events
> influence the state variables. Here, there are no external events: components influence each
> other, and a coupling can depend on the parent's previous state and on the child's state when
> the parent last changed. This package is not affiliated with those authors.

## Quick start

```bash
pip install ectbn
```

A generator that fails about every 20 days, and a transformer that fails 5 times as fast while the generator is down:

```python
import numpy as np
from ectbn import Component, Network, simulate_gillespie

network = Network()
network.add_component(Component("generator", [[-0.05, 0.05], [0.50, -0.50]], trigger_states={1}))
network.add_component(Component("transformer", [[-0.02, 0.02], [0.30, -0.30]], trigger_states={1}))
network.add_dependency("generator", "transformer", [[0, np.log(5)], [0, 0]])

trajectory = simulate_gillespie(network, T_max=20_000, seed=1)
print("transformer working:", round(trajectory.component_availability("transformer"), 3))
```

```text
transformer working: 0.919
```

Going the other way, from a log of past events (time, component, new state) to the couplings, is one call:

```text
fit = ectbn.fit_event_log("my_log.csv", states=["up", "down"], edges=[("generator", "transformer")],
                          start="2015-01-01", end="2025-01-01")
print(fit)
```

`fit_event_log` needs a version after 0.1.1.

**[Read the user guide](https://github.com/Shadowknight9284/ectbn/blob/main/docs/guide.md)** to fit your own event log, step by step. It also explains the terms, the
error messages and the known limits. The [`examples`](https://github.com/Shadowknight9284/ectbn/tree/main/examples)
folder has complete scripts.

## Why the enriched state matters

![Enriched-state ablation](https://raw.githubusercontent.com/Shadowknight9284/ectbn/main/docs/figures/ablation.png)

A parent component can fail suddenly (Healthy → Failed) or gradually (Healthy → Degraded →
Failed), and here the true coupling onto its child is 2.5 for a sudden failure and 0.3 for a
gradual one. Both pathways end in the same current state, so a fit that uses only the
parent's current state returns one pooled value, 1.83, far from both. Fitting with the
parent's previous state recovers both: 2.52 and 0.27. (Simulated data: 60 replications of
20,000 days, seed 303; 95% intervals are narrower than the markers.) Regenerate it with
`python scripts/reproduce_figure.py`.

## What's in the package

- **Model.** Components with a generator matrix $Q$ (validated on construction), trigger
  states, optional piecewise-constant time-varying rates, and directed edges whose coupling
  can be indexed by the parent's previous state, its current state, and the child's state at
  the parent's last transition. Transition rates are $Q_{kl}\,\exp\!\big(\sum_{\text{parents}} \theta\big)$.
- **Exact simulation.** A Gillespie direct-method simulator that only recomputes the rates a
  transition can change.
- **Estimation.** Baseline rates by maximum likelihood or Bayesian updating; couplings by
  Poisson log-linear regression, with an exact test for whether the MLE exists and Firth's
  penalized estimator when it does not; estimators stratified by each enrichment axis;
  Bayesian and hierarchical estimates.
- **One-call fitting.** `fit_event_log` goes from a CSV file with dates and named states to a fitted network.
- **Checks.** An exact continuous-time likelihood-ratio test for proportional hazards; a test
  on cascade delays; exact stationary solutions for small networks.
- **Tools.** Import of multi-component event logs from CSV; YAML-driven simulation sweeps
  with an HTML report.

## Install

```bash
pip install ectbn            # core library
pip install "ectbn[suite]"   # plus the YAML-driven sweep suite
```

For development, from a clone of this repository, with [uv](https://docs.astral.sh/uv/):

```bash
uv sync --all-extras     # package, the optional sweep suite, and dev tools
uv run pytest tests/
```

## Package layout

| Module | Contents |
|---|---|
| `ectbn.model` | `Component`, `Network`, generator validation, the effective-rate formula; conversion of history-free networks to CTBN intensity matrices (`to_cims`) |
| `ectbn.states` | enriched-state context of an edge (previous parent state, child state at the parent's last change) |
| `ectbn.simulate` | exact Gillespie simulation, `Trajectory`, parallel replications |
| `ectbn.inference` | exact inference for small networks: enriched joint generator, CTBN amalgamated generator, stationary and transient (`expm`) distributions |
| `ectbn.learn` | fitting a whole network: `fit_event_log`, `fit_network` |
| `ectbn.learn.params` | estimation of baseline rates and couplings; unrestricted CTBN intensity-matrix estimates (`estimate_cims`) |
| `ectbn.learn.structure` | structure learning (planned; empty) |
| `ectbn.io` | event logs (`load_event_log`) to and from trajectories |
| `ectbn.validate` | proportional-hazards and cascade-delay tests |
| `ectbn.viz` | plots |
| `ectbn.suite` | YAML-driven simulation sweeps: `python -m ectbn.suite run sweeps/demo.yaml --out out/` |

## Citation

If you use this software, please cite it (see also [`CITATION.cff`](https://github.com/Shadowknight9284/ectbn/blob/main/CITATION.cff)):

```bibtex
@software{tikkawar_ectbn_2026,
  author = {Tikkawar, Pranav},
  title  = {ectbn: Coupled continuous-time Markov chains with event-triggered enriched state},
  year   = {2026},
  version = {0.1.1},
  doi    = {10.5281/zenodo.24706834},
  url    = {https://github.com/Shadowknight9284/ectbn}
}
```

The DOI above always resolves to the latest version. To cite one version exactly, use the DOI listed for it on
[Zenodo](https://doi.org/10.5281/zenodo.24706834) (version 0.1.0: [10.5281/zenodo.24706835](https://doi.org/10.5281/zenodo.24706835)).

## Acknowledgments

This work began as an independent study at Rutgers University under the supervision of
Prof. Michael LuValle (Department of Statistics). Thanks to Robert Mieth for helpful
discussions.

Parts of the code and documentation were written with AI assistance; what was written and how
it was checked is logged in [`AI_USAGE.md`](https://github.com/Shadowknight9284/ectbn/blob/main/AI_USAGE.md).

## License

BSD 3-Clause. See [`LICENSE`](https://github.com/Shadowknight9284/ectbn/blob/main/LICENSE).
