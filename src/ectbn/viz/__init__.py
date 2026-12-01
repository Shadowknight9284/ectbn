"""
Visualization: network topology, trajectories, results, and animated diagnostics.

All figures are grayscale, so they stay readable when printed in black and white.
"""
from ectbn.viz.dynamic_plots import (
    plot_rate_matrix_configurations,
    plot_rate_matrix_evolution,
    plot_simulation_animation,
)
from ectbn.viz.network_plot import plot_network
from ectbn.viz.results_plot import (
    plot_availability_comparison,
    plot_cascade_distribution,
)
from ectbn.viz.trajectory_plot import plot_trajectory

__all__ = [
    "plot_network",
    "plot_trajectory",
    "plot_availability_comparison",
    "plot_cascade_distribution",
    "plot_simulation_animation",
    "plot_rate_matrix_evolution",
    "plot_rate_matrix_configurations",
]
