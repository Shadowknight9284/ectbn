"""
Learning from data.

``fit_event_log`` and ``fit_network`` fit a whole network. ``learn.params`` has
the estimators behind them; ``learn.structure`` is planned.
"""

from ectbn.learn.fit import FitResult, fit_event_log, fit_network

__all__ = ["FitResult", "fit_event_log", "fit_network"]
