# Compiled backend (`ectbn-fast`)

Status: **in development** on the `cpp-core` branch. It is not part of ectbn 0.1.0.

## Why

Measured with `benchmarks/bench.py` (Python backend, x86-64, Python 3.12):

| case | components | events | simulate | µs/event | trajectory memory | exposures/counts |
|---|---|---|---|---|---|---|
| enriched_pair | 2 | 18,413 | 0.13 s | 7.3 | 14 MB | 0.019 s |
| random_50 | 50 | 10,677 | 0.16 s | 15 | 86 MB | 0.19 s |
| random_200 | 200 | 43,284 | 1.7 s | 39 | 1.4 GB | 3.1 s |
| random_1000 | 1000 | 53,465 | 8.5 s | 158 | 6.7 GB | (skipped) |

With `--backend cpp` on the same machine (counts differ slightly because the
random streams differ):

| case | simulate | µs/event | trajectory memory | exposures/counts |
|---|---|---|---|---|
| enriched_pair | 0.0017 s (77×) | 0.095 | 0.37 MB | 0.0022 s (9×) |
| random_50 | 0.012 s (14×) | 1.1 | 0.21 MB | 0.0029 s (64×) |
| random_200 | 0.16 s (10×) | 3.8 | 0.85 MB | 0.012 s (260×) |
| random_1000 | 0.98 s (8.7×) | 18 | 1.1 MB | — |

Per-event cost still grows with network size, because each event rebuilds the
table of all possible transitions and draws a Gumbel variate for each (the
same algorithm as Python); see remaining step 3.

Two costs grow with the number of components *per event*: every `Event`
stores full copies of the joint state, the previous states and the
child-state-at-parent-change map; and the exposure/count functions loop over
every component at every event. Moving the loop to C++ alone would not fix
either, so the backend also changes the trajectory representation.

## Design

* **Separate, optional package.** `cpp/` builds `ectbn-fast`
  (scikit-build-core + nanobind). ectbn stays pure Python; `pip install
  "ectbn[fast]"` adds the backend. `ectbn-fast` has only an array-level API
  (`Net`, `simulate`, `simulate_many`, `replay_stats`) and knows nothing
  about ectbn's classes; `src/ectbn/_fast.py` does all conversion, so the
  model semantics live in one place on the Python side. `API_VERSION` guards
  against mismatched installs.
* **Opt-in.** `simulate_gillespie(..., backend="cpp")`. The default stays
  `"python"`, because the backends use different random streams and a
  silently switched default would change results for a fixed seed.
* **Compact trajectories.** The C++ simulator returns
  `CompactTrajectory`: `(time, component, from, to)` arrays plus the initial
  state (16 bytes per event). `events` is rebuilt on first access, so every
  existing `Trajectory` method works; the enriched fields are replayed from
  the transitions, as the simulators define them.
* **Sufficient statistics by replay.** `compute_exposures_and_counts`,
  `estimate_cims`, `compute_exposures_and_counts_by_prev_state` and
  `..._by_tgt_at_event` use the compiled replay when every trajectory is
  compact and the backend is installed. A component's stratum can only change
  when it or one of its parents fires, so exposure is credited once per change
  instead of once per event of any component. The estimators themselves
  (Poisson GLM, Firth, Bayesian) are unchanged and stay in Python.
* **Same model, same algorithm.** The C++ loop follows
  `ectbn.simulate.gillespie` step by step: `Q·exp(Θ)` in log space; the
  holding time by log-sum-exp; the firing transition by Gumbel-max in
  component order then target-state order; only the fired component and its
  children are recomputed; at a `Q_schedule` boundary the clock restarts;
  every loop iteration (event or boundary) counts towards `max_events`;
  truncation warns and ends the trajectory at the time reached. The previous
  state falls back to `initial_state` before a component's first transition,
  and the child-state-at-parent-change memory starts at the child's state at
  `t = 0`, as in Python.
* **Random numbers.** xoshiro256++ seeded through splitmix64, with the user's
  seed first mixed by `numpy.random.SeedSequence`. Uniforms are on the open
  interval (0, 1). The same seed reproduces a trajectory on the same
  platform; it does not reproduce the Python backend's trajectory.
* **Threads.** `simulate`, `simulate_many` and `replay_stats` release the GIL;
  `simulate_many` runs replications on a thread pool, and result `i` depends
  only on `seeds[i]`.
* **Input checking.** `Net` checks every offset and index once on
  construction, and the replay checks that each transition starts from the
  replayed state, so malformed input raises `ValueError` instead of reading
  out of bounds.

## How it is verified (`tests/test_fast_backend.py`)

* **Simulator, in distribution.** 100,000 runs per test, chi-square against
  exact transient distributions: `expm` of the amalgamated CTBN generator;
  `expm` of the enriched generator for a coupling that depends on both
  enrichment axes, with a parent starting outside state 0; and the piecewise
  product `p0·e^{Q1·t_s}·e^{Q2·(t−t_s)}` for a `Q_schedule` switch. Each test
  also checks that the same data reject a slightly wrong model (or the model
  with one enrichment axis removed). The two new exact tests also run on the
  Python backend.
* **Statistics, exactly.** On the same trajectories (plain, enriched,
  both axes, scheduled, a random 30-component network with dense 5D couplings,
  and a truncated run), the compiled replay gives the same keys and counts as
  the Python functions and exposures equal to 1e-12 relative.
* **Compact trajectories.** Python-simulated events → compact arrays →
  rebuilt events are identical, including the enriched fields.
* **Behaviour.** Seed reproducibility and thread-count independence,
  truncation and warm-up errors, absorbing states, `s0`, and leaving the
  `Network`'s components in their final state like the Python simulator.
* **Mutation checks.** Bugs deliberately planted in the C++ code (missing
  child-state update, wrong previous-state fallback, children not recomputed,
  regime switch ignored, and two replay bugs) each make these tests fail.

## Remaining steps

1. `run_batch(..., backend="cpp")` on threads, and array-based availability
   and cascade statistics on `CompactTrajectory` (today they rebuild
   `events`).
2. cibuildwheel wheels (Linux, macOS, Windows × Python 3.10–3.13) and a
   release workflow for `ectbn-fast` (its own tag prefix, Trusted Publishing).
   Until `ectbn-fast` is on PyPI, `pip install "ectbn[fast]"` cannot resolve,
   so this branch should merge together with that release.
3. Optional O(log n) transition selection (a sum tree) for very large
   networks, as a separately tested option; it needs care with log rates
   beyond the double range.
