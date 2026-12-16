"""
Step plot of a single simulated trajectory.

Each component is shown as a separate row with state vs. time. Failed periods
are shaded dark gray and working periods left white, so the figure stays
readable when printed in black and white.
"""
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

from ectbn.simulate.trajectory import Trajectory


def plot_trajectory(
    traj: Trajectory,
    save_path: Path | None = None,
    figsize: tuple = (14, 8),
) -> None:
    """
    Plot each component's state over time as a step function.

    One panel per component. Only two-state components are supported: the
    y-axis shows states 0 and 1 (labelled Working and Failed), and higher
    states fall outside the plotted range.

    Parameters
    ----------
    traj : ectbn.Trajectory
        Trajectory to plot.
    save_path : pathlib.Path, optional
        Save the figure here and close it; otherwise show it.
    figsize : tuple, optional
        Figure size in inches.
    """
    df = traj.to_dataframe()
    comp_ids = traj.component_ids
    n_comp = len(comp_ids)

    fig, axes = plt.subplots(n_comp, 1, figsize=figsize, sharex=True)
    if n_comp == 1:
        axes = [axes]

    colors = {0: 'white', 1: '0.35'}

    for ax, cid in zip(axes, comp_ids):
        times = df['time'].values
        states = df[f'state_{cid}'].values

        # Step plot
        for i in range(len(times) - 1):
            color = colors.get(states[i], '0.7')
            ax.fill_between([times[i], times[i+1]], 0, 1,
                             color=color, linewidth=0, step='post')
            ax.step([times[i], times[i+1]], [states[i], states[i]],
                    where='post', color='black', linewidth=1.5)

        ax.set_yticks([0, 1])
        ax.set_yticklabels(['Working', 'Failed'], fontsize=9)
        ax.set_ylabel(cid, fontsize=10, fontweight='bold', rotation=0, labelpad=30)
        ax.set_ylim(-0.1, 1.1)
        ax.grid(axis='x', alpha=0.3)

    axes[-1].set_xlabel('Time (days)', fontsize=11)
    fig.suptitle('Simulated trajectory (one realization)', fontsize=12)

    working_patch = mpatches.Patch(facecolor='white', edgecolor='black', label='Working (state 0)')
    failed_patch = mpatches.Patch(facecolor='0.35', edgecolor='black', label='Failed (state 1)')
    fig.legend(handles=[working_patch, failed_patch], loc='upper right', fontsize=9)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()
