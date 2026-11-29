"""
Reproduce the README figure: the enriched-state ablation.

A 3-state parent P (Healthy -> Degraded -> Failed) can reach Failed two ways:
directly from Healthy (sudden) or through Degraded (gradual). The true coupling
onto the child C depends on the pathway: theta = 2.5 (sudden) and 0.3 (gradual).
Both pathways end in the same current state, so a fit that uses only the parent's
current state (as a CTBN conditional intensity matrix does) returns one pooled
value. The enriched fit stratifies by the parent's previous state and recovers both.

The model and settings are those of the capstone's ablation study (seed 303,
60 replications of 20,000 days). Output:
    docs/figures/ablation.png, docs/figures/ablation.pdf
    docs/figures/ablation_results.json   (the numbers plotted)

Usage:
    python scripts/reproduce_figure.py [--out docs/figures]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ectbn.model.component import Component  # noqa: E402
from ectbn.model.network import Network  # noqa: E402
from ectbn.learn.params.sufficient_stats import compute_exposures_and_counts  # noqa: E402
from ectbn.learn.params.enriched import (  # noqa: E402
    compute_exposures_and_counts_by_prev_state,
    estimate_theta_by_previous_state,
)
from ectbn.learn.params.theta import estimate_theta_single_parent  # noqa: E402
from ectbn.simulate.gillespie import simulate_gillespie  # noqa: E402

SEED = 303
N_REPS = 60
T_MAX = 20_000.0

# Parent P: 0 = Healthy, 1 = Degraded, 2 = Failed.
Q_P = np.array([
    [-0.07, 0.05, 0.02],
    [0.30, -0.45, 0.15],
    [1.00, 0.00, -1.00],
])
# Child C: 0 = Working, 1 = Failed.
Q_C = np.array([[-0.1, 0.1], [1.0, -1.0]])
TRUE_THETA = {0: 2.5, 1: 0.3}  # keyed by the parent's previous state before Failed


def build_network() -> Network:
    """Two-component network whose coupling depends on the parent's failure pathway."""
    theta5d = np.zeros((3, 3, 2, 2, 2))
    theta5d[0, 2, :, 0, 1] = TRUE_THETA[0]
    theta5d[1, 2, :, 0, 1] = TRUE_THETA[1]
    net = Network()
    net.add_component(Component("P", Q_P, trigger_states={2}))
    net.add_component(Component("C", Q_C, trigger_states={1}))
    net.add_dependency("P", "C", theta5d)
    return net


def compute(seed: int = SEED, n_reps: int = N_REPS, T_max: float = T_MAX) -> dict:
    """Simulate the replications and return both fits."""
    trajs = [simulate_gillespie(build_network(), T_max=T_max, seed=seed + m) for m in range(n_reps)]
    net = build_network()

    ex, ct = compute_exposures_and_counts(net, trajs)
    col, col_se = estimate_theta_single_parent(
        ct["C"].get((0, 1, (0,)), 0), ex["C"].get((0, (0,)), 0.0),
        ct["C"].get((0, 1, (1,)), 0), ex["C"].get((0, (1,)), 0.0), 0, 1)

    ex_e, ct_e = compute_exposures_and_counts_by_prev_state(net, trajs, "P", "C")
    enr = estimate_theta_by_previous_state(ex_e, ct_e, 0, 1, [0, 1])
    return {
        "seed": seed, "n_reps": n_reps, "T_max": T_max,
        "true": {"sudden": TRUE_THETA[0], "gradual": TRUE_THETA[1]},
        "enriched": {"sudden": [float(enr[0][0]), float(enr[0][1])],
                     "gradual": [float(enr[1][0]), float(enr[1][1])]},
        "current_state": [float(col), float(col_se)],
    }


def plot(res: dict, out: Path) -> None:
    """Draw the figure in black and white (marker shapes and line styles only)."""
    plt.rcParams.update({"font.size": 10, "font.family": "serif"})
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    x = np.array([0, 1])
    keys = ["sudden", "gradual"]
    true = [res["true"][k] for k in keys]
    est = [res["enriched"][k][0] for k in keys]
    se = [res["enriched"][k][1] for k in keys]
    cur, cur_se = res["current_state"]

    ax.scatter(x - 0.12, true, marker="o", s=70, facecolors="white", edgecolors="black",
               linewidths=1.4, zorder=3, label="True value")
    ax.errorbar(x + 0.12, est, yerr=1.96 * np.array(se), fmt="s", ms=7, color="black",
                capsize=4, zorder=3, label="Enriched fit (95% CI)")
    ax.axhline(cur, color="black", ls="--", lw=1.2,
               label="Current-state (CTBN-style) fit")
    ax.axhspan(cur - 1.96 * cur_se, cur + 1.96 * cur_se, color="0.85", zorder=0)

    ax.set_xticks(x, ["Sudden failure\n(Healthy → Failed)", "Gradual failure\n(Degraded → Failed)"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(0, 3)
    ax.set_ylabel(r"Coupling $\theta$")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "ablation.png", dpi=200, metadata={"Software": None})
    fig.savefig(out / "ablation.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--out", default="docs/figures", type=Path)
    a = ap.parse_args()
    res = compute()
    a.out.mkdir(parents=True, exist_ok=True)
    plot(res, a.out)
    # Record the matplotlib version that drew the stored image: pixel-level
    # comparison is only meaningful under the same version.
    res["matplotlib"] = matplotlib.__version__
    (a.out / "ablation_results.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
