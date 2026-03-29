#!/usr/bin/env python3
"""
Preview script to show what instances would be sampled.

Usage:
    python scripts/stratified_sample.py --instances 30 --stratify balanced --seed 42
"""

import argparse
import sys
from pathlib import Path

# Add parent dir to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from swebench_af.harness.instance_loader import InstanceLoader


def main() -> int:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Preview stratified instance sampling for SWE-bench Verified"
    )

    parser.add_argument(
        "--instances",
        type=int,
        default=30,
        help="Number of instances to sample (default: 30)",
    )

    parser.add_argument(
        "--stratify",
        choices=["easy", "medium", "hard", "balanced"],
        default="balanced",
        help="Stratification strategy (default: balanced)",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )

    args = parser.parse_args()

    try:
        print(f"Loading {args.instances} instances with stratify={args.stratify}, seed={args.seed}...")
        instances = InstanceLoader.load_instances(
            num=args.instances,
            stratify=args.stratify,
            seed=args.seed,
        )

        # Print table
        print("\n" + "=" * 100)
        print(f"{'Instance ID':<40} {'Repo':<30} {'Difficulty':<10} {'Fail->Pass':<12}")
        print("=" * 100)

        difficulty_counts = {"easy": 0, "medium": 0, "hard": 0}

        for instance in instances:
            fail_to_pass_count = len(instance.fail_to_pass)
            difficulty = instance.difficulty or "unknown"
            difficulty_counts[difficulty] += 1

            print(
                f"{instance.instance_id:<40} {instance.repo:<30} "
                f"{difficulty:<10} {fail_to_pass_count:<12}"
            )

        print("=" * 100)
        print(f"\nDifficulty Distribution:")
        for difficulty in sorted(difficulty_counts.keys()):
            count = difficulty_counts[difficulty]
            pct = (count / len(instances) * 100) if instances else 0
            print(f"  {difficulty:<10} {count:>3} ({pct:>5.1f}%)")

        print(f"\nTotal: {len(instances)} instances")
        return 0

    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
