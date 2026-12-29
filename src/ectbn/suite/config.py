"""
Run specifications and sweep expansion for the simulation suite.

A sweep YAML has a `base` RunSpec, optional `grid` (Cartesian product of
values), optional `random` (n draws from ranges or choice lists), and `reps`.
Each expanded spec gets a stable run_id (hash of its fields), so finished runs
can be skipped when a sweep is resumed.
"""
from __future__ import annotations

import hashlib
import itertools
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    import yaml
except ImportError as err:
    raise ImportError('ectbn.suite needs PyYAML. Install it with: pip install "ectbn[suite]"') from err

FAMILIES = ("random_dag", "layered", "hub", "chain", "sibling")
ACTIVITY = {
    # (degrade range, repair-from-failed range, partial-repair range) per day.
    # Higher activity = parents spend more time in the trigger state.
    "low": ((0.01, 0.05), (0.3, 1.0), (0.05, 0.2)),
    "medium": ((0.01, 0.05), (0.1, 0.4), (0.02, 0.1)),
    "high": ((0.01, 0.05), (0.05, 0.2), (0.01, 0.05)),
}


@dataclass(frozen=True)
class RunSpec:
    """
    Settings of one suite run: how to generate, simulate and fit one network.

    Parameters
    ----------
    family : str
        Graph family: ``random_dag``, ``layered``, ``hub``, ``chain`` or
        ``sibling``.
    n_components : int
        Number of components.
    min_states, max_states : int
        Range of states per component (a degradation ladder whose top state is
        failed).
    max_in, max_out : int
        Maximum number of parents and children per component.
    activity : str
        ``low``, ``medium`` or ``high``: how much time parents spend in their
        trigger state.
    theta_low, theta_high : float
        True couplings are drawn uniformly from this range.
    null_edge_frac : float
        Share of candidate parents that are null (true coupling 0).
    hard_null_share : float
        Share of null candidates that are siblings or grandparents of the child.
    pathway_delta : float
        Difference in coupling between sudden and gradual parent failure
        (0 = none).
    sudden_fail_rate : float
        Rate of direct healthy-to-failed jumps when ``pathway_delta > 0``.
    T_max : float
        Length of the simulated log.
    rep : int
        Replication index.
    base_seed : int
        Seed combined with the run's hash to make its random stream.
    """

    family: str = "random_dag"
    n_components: int = 50
    min_states: int = 3
    max_states: int = 5
    max_in: int = 6
    max_out: int = 6
    activity: str = "high"
    theta_low: float = 0.3
    theta_high: float = 1.0
    null_edge_frac: float = 0.3      # share of candidate parents that are null (theta = 0)
    hard_null_share: float = 0.5     # share of nulls that are siblings/grandparents (vs random)
    pathway_delta: float = 0.0       # theta difference between sudden and gradual parent failure
    sudden_fail_rate: float = 0.005  # rate of direct healthy -> failed jumps (enables pathways)
    T_max: float = 5000.0
    rep: int = 0
    base_seed: int = 2026

    def __post_init__(self):
        """Check the family, activity level and parameter ranges."""
        if self.family not in FAMILIES:
            raise ValueError(f"family must be one of {FAMILIES}")
        if self.activity not in ACTIVITY:
            raise ValueError(f"activity must be one of {tuple(ACTIVITY)}")
        if not (2 <= self.min_states <= self.max_states):
            raise ValueError("need 2 <= min_states <= max_states")
        if not (0 <= self.null_edge_frac < 1):
            raise ValueError("null_edge_frac must be in [0, 1)")

    @property
    def run_id(self) -> str:
        """
        Stable 12-character identifier: a hash of all fields.

        Returns
        -------
        str
            Hex identifier, identical for identical settings.
        """
        blob = json.dumps(asdict(self), sort_keys=True).encode()
        return hashlib.sha1(blob).hexdigest()[:12]

    @property
    def seed(self) -> int:
        """Independent stream per (spec, rep): derived from base_seed and the run hash."""
        ss = np.random.SeedSequence([self.base_seed, int(self.run_id, 16) % (2**32)])
        return int(ss.generate_state(1)[0])


def _coerce(base: dict, overrides: dict) -> RunSpec:
    fields = {**base, **overrides}
    return RunSpec(**fields)


def expand_sweep(path_or_dict: Any) -> list[RunSpec]:
    """
    Expand a sweep description into the list of runs.

    A sweep has a ``base`` (fixed settings), an optional ``grid`` (every
    combination of the listed values), an optional ``random`` block (``n``
    draws: a two-number list is a range, integers give an integer range;
    anything else is a list of choices), and ``reps`` (replications of each
    combination).

    Parameters
    ----------
    path_or_dict : str, pathlib.Path or dict
        Path to a YAML sweep file, or the parsed dictionary.

    Returns
    -------
    list of RunSpec
        One spec per (combination, replication).
    """
    cfg = path_or_dict if isinstance(path_or_dict, dict) else yaml.safe_load(Path(path_or_dict).read_text())
    base = cfg.get("base", {})
    reps = int(cfg.get("reps", 1))
    combos: list[dict] = []
    grid = cfg.get("grid") or {}
    if grid:
        keys = list(grid)
        for vals in itertools.product(*(grid[k] for k in keys)):
            combos.append(dict(zip(keys, vals)))
    rnd = cfg.get("random") or {}
    if rnd:
        rng = np.random.default_rng(int(rnd.get("seed", 0)))
        for _ in range(int(rnd["n"])):
            d = {}
            for k, spec in rnd["ranges"].items():
                if isinstance(spec, list) and len(spec) == 2 and all(isinstance(v, (int, float)) for v in spec):
                    lo, hi = spec
                    if isinstance(lo, int) and isinstance(hi, int):
                        d[k] = int(rng.integers(lo, hi + 1))
                    else:
                        d[k] = float(rng.uniform(lo, hi))
                else:
                    d[k] = rng.choice(spec).item() if hasattr(rng.choice(spec), "item") else rng.choice(spec)
            combos.append(d)
    if not combos:
        combos = [{}]
    specs = []
    for c in combos:
        for r in range(reps):
            specs.append(_coerce(base, {**c, "rep": r}))
    return specs


def spec_from_json(d: dict) -> RunSpec:
    """
    Build a :class:`RunSpec` from a dictionary of its fields.

    Parameters
    ----------
    d : dict
        Field values, e.g. from ``dataclasses.asdict``.

    Returns
    -------
    RunSpec
        The run specification.
    """
    return RunSpec(**d)
