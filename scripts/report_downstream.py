#!/usr/bin/env python
"""Generate standalone downstream plots/tables from saved aggregates, without inference."""

import argparse
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, help="Completed downstream run containing metrics.json and history")
    parser.add_argument("--output-dir", help="Separate report directory; default: sibling RUN_DIR_plot")
    parser.add_argument("--overwrite", action="store_true", help="Replace only unmodified, reporter-owned artifacts")
    args = parser.parse_args()
    try:
        from flowyforge.analysis.classification_report import generate_downstream_report
        result = generate_downstream_report(args.run_dir, output_dir=args.output_dir, overwrite=args.overwrite)
        print(f"Report: {result['html']}; mode={result['mode']}; view={result['view']}")
        return 0
    except (ValueError, TypeError, KeyError, OSError, ImportError) as exc:
        print(f"Downstream report failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
