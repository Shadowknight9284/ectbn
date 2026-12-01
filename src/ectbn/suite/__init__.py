"""
Simulation suite: YAML-driven sweeps over random networks.

Each sweep reports estimation-recovery metrics and builds an HTML visualizer.

    python -m ectbn.suite run sweeps/demo.yaml --out output/suite/demo --workers 4
    python -m ectbn.suite report output/suite/demo

"""
from ectbn.suite.config import RunSpec, expand_sweep
from ectbn.suite.execute import aggregate, run_metrics, run_sweep
from ectbn.suite.report import build_report
from ectbn.suite.run import run_one

__all__ = ["RunSpec", "expand_sweep", "run_one", "run_sweep", "aggregate", "run_metrics", "build_report"]
