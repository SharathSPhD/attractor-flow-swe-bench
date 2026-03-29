#!/usr/bin/env python3
"""
Main CLI entry point for SWE-bench evaluation with AttractorFlow integration.

Usage:
    python scripts/run_eval.py \\
      --mode [baseline|attractor|both] \\
      --instances 30 \\
      --stratify [easy|medium|hard|balanced] \\
      --model claude-sonnet-4-6 \\
      --max-steps 30 \\
      --output results/run_2026-03-29/ \\
      --seed 42
"""

import argparse
import asyncio
import logging
import sys
from pathlib import Path
from datetime import datetime

import yaml

# Add parent dir to path to import swebench_af
sys.path.insert(0, str(Path(__file__).parent.parent))

from swebench_af.orchestrator import Orchestrator
from swebench_af.harness.instance_loader import InstanceLoader
from swebench_af.harness.results import ResultsCollector
from swebench_af.types import PatchResult, ResolutionGrade


def load_config(config_file: Path, cli_overrides: dict) -> dict:
    """
    Load config from YAML file and apply CLI overrides.

    Args:
        config_file: Path to YAML config file
        cli_overrides: Dictionary of CLI argument overrides

    Returns:
        Merged configuration dictionary
    """
    with open(config_file, "r") as f:
        config = yaml.safe_load(f)

    if config is None:
        config = {}

    # Apply CLI overrides
    for key, value in cli_overrides.items():
        if value is not None:
            config[key] = value

    return config


def setup_logging(log_level: str) -> None:
    """Setup logging configuration."""
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )


async def main() -> int:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="SWE-bench Verified evaluation with AttractorFlow integration",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).parent.parent / "configs" / "default.yaml",
        help="Path to config YAML file (default: configs/default.yaml)",
    )

    parser.add_argument(
        "--mode",
        choices=["baseline", "attractor", "both"],
        help="Evaluation mode: baseline (no AttractorFlow), attractor (with AF), or both",
    )

    parser.add_argument(
        "--instances",
        type=int,
        help="Number of instances to evaluate",
    )

    parser.add_argument(
        "--stratify",
        choices=["easy", "medium", "hard", "balanced"],
        help="Stratification strategy for instance selection",
    )

    parser.add_argument(
        "--model",
        help="Claude model name (e.g., claude-sonnet-4-6)",
    )

    parser.add_argument(
        "--max-steps",
        type=int,
        dest="max_steps",
        help="Maximum steps per instance evaluation",
    )

    parser.add_argument(
        "--output",
        type=Path,
        help="Output directory for results (default: results/run_<timestamp>/)",
    )

    parser.add_argument(
        "--seed",
        type=int,
        help="Random seed for instance sampling",
    )

    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level",
    )

    args = parser.parse_args()

    # Setup logging
    setup_logging(args.log_level)
    logger = logging.getLogger(__name__)

    # Load config
    if not args.config.exists():
        logger.error(f"Config file not found: {args.config}")
        return 1

    cli_overrides = {
        "mode": args.mode,
        "instances": args.instances,
        "stratify": args.stratify,
        "model": args.model,
        "max_steps": args.max_steps,
        "seed": args.seed,
    }

    try:
        config = load_config(args.config, cli_overrides)
    except Exception as e:
        logger.error(f"Failed to parse config file {args.config}: {e}")
        return 1

    # Validate required config
    required_keys = ["mode", "max_steps", "model"]
    for key in required_keys:
        if key not in config or config[key] is None:
            logger.error(f"Missing required config key: {key}")
            return 1

    # Set output directory
    if args.output:
        output_dir = Path(args.output)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path(__file__).parent.parent / "results" / f"run_{timestamp}"

    logger.info(f"Output directory: {output_dir}")

    # Load instances
    try:
        num_instances = config.get("instances", 1)
        stratify = config.get("stratify", "balanced")
        seed = config.get("seed", 42)

        logger.info(f"Loading {num_instances} instances with stratify={stratify}, seed={seed}")
        instances = InstanceLoader.load_instances(
            num=num_instances,
            stratify=stratify,
            seed=seed,
        )
        logger.info(f"Loaded {len(instances)} instances")
    except Exception as e:
        logger.error(f"Failed to load instances: {e}", exc_info=True)
        return 1

    # Run evaluation
    try:
        logger.info("Starting evaluation orchestration")
        orchestrator = Orchestrator(config)
        eval_result = await orchestrator.run_evaluation(instances)

        # Convert result dicts back to PatchResult objects for ResultsCollector
        results_collector = ResultsCollector()
        for result_dict in eval_result["patches"]:
            patch_result = PatchResult(
                instance_id=result_dict["instance_id"],
                patch=result_dict["patch"],
                mode=result_dict["mode"],
                resolution=ResolutionGrade(result_dict["resolution"]),
                steps_taken=result_dict["steps_taken"],
                parallel_branches=result_dict["parallel_branches"],
                regimes_observed=result_dict["regimes_observed"],
                interventions_applied=result_dict["interventions_applied"],
                error=result_dict["error"],
            )
            results_collector.record(patch_result)

        # Write results
        logger.info(f"Writing results to {output_dir}")
        results_collector.write(output_dir)

        # Print summary
        _print_summary(results_collector.results, config)

        logger.info("Evaluation complete!")
        return 0

    except Exception as e:
        logger.error(f"Evaluation failed: {e}", exc_info=True)
        return 1


def _print_summary(results: list[PatchResult], config: dict) -> None:
    """Print evaluation summary to stdout."""
    mode = config.get("mode", "unknown")

    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)

    if mode == "both":
        # Split by mode
        baseline_results = [r for r in results if r.mode == "baseline"]
        attractor_results = [r for r in results if r.mode == "attractor"]

        print(f"\nBaseline (n={len(baseline_results)}):")
        _print_mode_summary(baseline_results)

        print(f"\nAttractor (n={len(attractor_results)}):")
        _print_mode_summary(attractor_results)

        # Comparison
        if baseline_results and attractor_results:
            baseline_pass = sum(1 for r in baseline_results if r.resolution == ResolutionGrade.FULL)
            attractor_pass = sum(1 for r in attractor_results if r.resolution == ResolutionGrade.FULL)

            print(f"\nImprovement: {attractor_pass - baseline_pass:+d} instances")
            print(f"Improvement Rate: {(attractor_pass - baseline_pass) / len(baseline_results) * 100:+.1f}%")
    else:
        print(f"\n{mode.capitalize()} (n={len(results)}):")
        _print_mode_summary(results)

    print("=" * 60 + "\n")


def _print_mode_summary(results: list[PatchResult]) -> None:
    """Print summary for a single mode."""
    full = sum(1 for r in results if r.resolution == ResolutionGrade.FULL)
    partial = sum(1 for r in results if r.resolution == ResolutionGrade.PARTIAL)
    failed = sum(1 for r in results if r.resolution == ResolutionGrade.NO)
    errored = sum(1 for r in results if r.resolution == ResolutionGrade.ERROR)

    total = len(results)
    pass_rate = full / total if total > 0 else 0.0

    print(f"  Pass Rate: {pass_rate * 100:.1f}% ({full}/{total})")
    print(f"  Partial:   {partial}")
    print(f"  Failed:    {failed}")
    print(f"  Errors:    {errored}")

    # Regime stats
    regime_counts = {}
    for result in results:
        for regime in result.regimes_observed:
            regime_counts[regime] = regime_counts.get(regime, 0) + 1

    if regime_counts:
        print(f"  Regimes observed: {regime_counts}")


if __name__ == "__main__":
    exit_code = asyncio.run(main())
    sys.exit(exit_code)
