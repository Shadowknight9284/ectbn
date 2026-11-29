"""
Command-line entry point: ``python -m ectbn.suite run|report``.
"""
import argparse
import json

from ectbn.suite import build_report, run_sweep


def main():
    """
    Parse command-line arguments and run a sweep or rebuild a report.

    ``run SWEEP --out DIR [--workers N] [--no-report]`` runs a sweep (resuming
    any finished runs) and writes ``report.html``; ``report DIR [--title T]``
    rebuilds the report from existing results.
    """
    ap = argparse.ArgumentParser(prog="python -m ectbn.suite")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run a sweep (resumable) and build its report")
    r.add_argument("sweep"); r.add_argument("--out", required=True)
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--no-report", action="store_true")
    p = sub.add_parser("report", help="rebuild the HTML report for a sweep directory")
    p.add_argument("out"); p.add_argument("--title", default="Simulation suite report")
    a = ap.parse_args()
    if a.cmd == "run":
        print(json.dumps(run_sweep(a.sweep, a.out, workers=a.workers), indent=2))
        if not a.no_report:
            print("report:", build_report(a.out))
    else:
        print("report:", build_report(a.out, title=a.title))


if __name__ == "__main__":
    main()
