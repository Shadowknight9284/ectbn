"""
Visualization module for network topology, trajectory plots, results comparison,
and dynamic/animated diagnostics.
"""
from ectbn.viz.network_plot import plot_network
from ectbn.viz.trajectory_plot import plot_trajectory
from ectbn.viz.results_plot import (
    plot_availability_comparison,
    plot_cascade_distribution,
)
from ectbn.viz.dynamic_plots import (
    plot_simulation_animation,
    plot_rate_matrix_evolution,
    plot_rate_matrix_configurations,
)

__all__ = [
    "plot_network",
    "plot_trajectory",
    "plot_availability_comparison",
    "plot_cascade_distribution",
    "plot_simulation_animation",
    "plot_rate_matrix_evolution",
    "plot_rate_matrix_configurations",
]
