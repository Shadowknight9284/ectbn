"""
Availability bar chart (independent vs. dependent) and cascade-delay histogram.

Grayscale with hatching, so the figures stay readable when printed in black
and white.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_availability_comparison(
    indep_avail: dict[str, float],
    dep_avail: dict[str, float],
    dep_ci: dict[str, tuple[float, float]],
    indep_sys: float,
    dep_sys: float,
    dep_sys_ci: tuple[float, float],
    save_path: Path | None = None,
    figsize: tuple = (12, 6),
) -> None:
    """
    Bar chart of availability with and without dependencies.

    Parameters
    ----------
    indep_avail : dict of str to float
        Component availability of the independent model.
    dep_avail : dict of str to float
        Component availability of the dependent model.
    dep_ci : dict of str to (float, float)
        95% Monte Carlo intervals for ``dep_avail``.
    indep_sys, dep_sys : float
        System availability of each model.
    dep_sys_ci : (float, float)
        95% Monte Carlo interval for ``dep_sys``.
    save_path : pathlib.Path, optional
        Save the figure here and close it; otherwise show it.
    figsize : tuple, optional
        Figure size in inches.
    """
    comp_ids = list(indep_avail.keys()) + ['SYSTEM']
    x = np.arange(len(comp_ids))
    width = 0.35

    indep_vals = [indep_avail[cid] for cid in indep_avail] + [indep_sys]
    dep_vals = [dep_avail[cid] for cid in indep_avail] + [dep_sys]
    dep_err = [
        [dep_avail[cid] - dep_ci[cid][0] for cid in indep_avail] + [dep_sys - dep_sys_ci[0]],
        [dep_ci[cid][1] - dep_avail[cid] for cid in indep_avail] + [dep_sys_ci[1] - dep_sys],
    ]

    fig, ax = plt.subplots(figsize=figsize)
    ax.bar(x - width/2, indep_vals, width, label='Independent model',
           color='white', edgecolor='black', linewidth=1)
    ax.bar(x + width/2, dep_vals, width, label='Dependent model',
           color='0.6', edgecolor='black', linewidth=1, hatch='//',
           yerr=dep_err, capsize=5, error_kw={'linewidth': 1.5, 'ecolor': 'black'})

    ax.set_xlabel('Component', fontsize=11)
    ax.set_ylabel('Steady-State Availability', fontsize=11)
    ax.set_title('Component and system availability: independent vs. dependent model\n'
                 '(error bars: 95% Monte Carlo intervals of the dependent model)',
                 fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(comp_ids, fontsize=10)
    ax.set_ylim(0.5, 1.05)
    ax.legend(fontsize=10)
    ax.yaxis.grid(True, alpha=0.4)
    ax.set_axisbelow(True)

    # Annotate deltas
    for i, (iv, dv) in enumerate(zip(indep_vals, dep_vals)):
        delta = dv - iv
        ax.annotate(f'{delta:+.3f}', xy=(x[i] + width/2, max(iv, dv) + 0.005),
                    ha='center', va='bottom', fontsize=8, color='black')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_cascade_distribution(
    cascades: list,
    save_path: Path | None = None,
    figsize: tuple = (10, 6),
) -> None:
    """
    Histogram of cascade delays.

    Parameters
    ----------
    cascades : list of dict
        Cascades as returned by :meth:`ectbn.Trajectory.detect_cascades`
        (each needs a ``"delay"`` key).
    save_path : pathlib.Path, optional
        Save the figure here and close it; otherwise show it.
    figsize : tuple, optional
        Figure size in inches.
    """
    fig, ax = plt.subplots(figsize=figsize)
    if not cascades:
        ax.text(0.5, 0.5, "No cascades detected", ha='center', va='center')
    else:
        delays = [c['delay'] for c in cascades]
        ax.hist(delays, bins=20, color='0.75', edgecolor='black')
        ax.set_xlabel('Cascade Delay (days)')
        ax.set_ylabel('Frequency')
        ax.set_title('Cascade delay distribution')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()
