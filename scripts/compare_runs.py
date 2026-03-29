#!/usr/bin/env python3
"""
Compare two result directories (baseline vs attractor).

Usage:
    python scripts/compare_runs.py results/run_A/baseline/ results/run_A/attractor/
"""

import json
import sys
from pathlib import Path


def load_metrics(metrics_file: Path) -> dict:
    """Load metrics.json from a results directory."""
    if not metrics_file.exists():
        raise FileNotFoundError(f"metrics.json not found: {metrics_file}")

    with open(metrics_file, "r") as f:
        return json.load(f)


def main() -> int:
    """Main entry point."""
    if len(sys.argv) < 3:
        print(__doc__)
        return 1

    baseline_dir = Path(sys.argv[1])
    attractor_dir = Path(sys.argv[2])

    try:
        baseline_metrics = load_metrics(baseline_dir / "metrics.json")
        attractor_metrics = load_metrics(attractor_dir / "metrics.json")

        # Print comparison table
        print("\n" + "=" * 80)
        print("EVALUATION COMPARISON")
        print("=" * 80)

        print(f"\n{'Metric':<30} {'Baseline':<20} {'Attractor':<20}")
        print("-" * 80)

        # Overall stats
        baseline_total = baseline_metrics.get("total", 0)
        attractor_total = attractor_metrics.get("total", 0)
        print(f"{'Total Instances':<30} {baseline_total:<20} {attractor_total:<20}")

        # By mode stats
        baseline_by_mode = baseline_metrics.get("by_mode", {}).get("baseline", {})
        attractor_by_mode = attractor_metrics.get("by_mode", {}).get("attractor", {})

        baseline_pass = baseline_by_mode.get("resolved", 0)
        attractor_pass = attractor_by_mode.get("resolved", 0)

        baseline_pass_rate = baseline_by_mode.get("pass_rate", 0.0)
        attractor_pass_rate = attractor_by_mode.get("pass_rate", 0.0)

        print(f"{'Pass (FULL resolution)':<30} {baseline_pass:<20} {attractor_pass:<20}")
        print(
            f"{'Pass Rate':<30} {baseline_pass_rate*100:>18.1f}% {attractor_pass_rate*100:>18.1f}%"
        )

        baseline_partial = baseline_by_mode.get("partial", 0)
        attractor_partial = attractor_by_mode.get("partial", 0)
        print(f"{'Partial (PARTIAL)':<30} {baseline_partial:<20} {attractor_partial:<20}")

        baseline_failed = baseline_by_mode.get("failed", 0)
        attractor_failed = attractor_by_mode.get("failed", 0)
        print(f"{'Failed (NO)':<30} {baseline_failed:<20} {attractor_failed:<20}")

        # Improvement
        improvement = attractor_pass - baseline_pass
        improvement_pct = (improvement / baseline_total * 100) if baseline_total > 0 else 0

        print("-" * 80)
        print(f"{'Improvement':<30} {improvement:>20+d} {improvement_pct:>18+.1f}%")

        # Regime distribution
        baseline_regimes = baseline_metrics.get("regime_distribution", {})
        attractor_regimes = attractor_metrics.get("regime_distribution", {})

        all_regimes = set(baseline_regimes.keys()) | set(attractor_regimes.keys())

        if all_regimes:
            print("\nRegime Distribution:")
            print(f"{'Regime':<30} {'Baseline':<20} {'Attractor':<20}")
            print("-" * 80)

            for regime in sorted(all_regimes):
                baseline_count = baseline_regimes.get(regime, 0)
                attractor_count = attractor_regimes.get(regime, 0)
                print(f"{regime:<30} {baseline_count:<20} {attractor_count:<20}")

        # Intervention stats
        baseline_interventions = baseline_metrics.get("interventions", {})
        attractor_interventions = attractor_metrics.get("interventions", {})

        all_interventions = set(baseline_interventions.keys()) | set(attractor_interventions.keys())

        if all_interventions:
            print("\nIntervention Application:")
            print(f"{'Intervention':<30} {'Baseline':<20} {'Attractor':<20}")
            print("-" * 80)

            for intervention in sorted(all_interventions):
                baseline_count = baseline_interventions.get(intervention, 0)
                attractor_count = attractor_interventions.get(intervention, 0)
                print(f"{intervention:<30} {baseline_count:<20} {attractor_count:<20}")

        print("=" * 80 + "\n")
        return 0

    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
