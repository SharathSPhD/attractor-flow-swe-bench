"""
Collect and write evaluation results.
"""

import json
from collections import defaultdict
from pathlib import Path
from typing import Optional

from swebench_af.types import PatchResult, ResolutionGrade


class ResultsCollector:
    """Collect and persist evaluation results."""

    def __init__(self):
        """Initialize the results collector."""
        self.results: list[PatchResult] = []

    def record(self, result: PatchResult) -> None:
        """
        Record a single evaluation result.

        Args:
            result: A PatchResult to accumulate
        """
        self.results.append(result)

    def write(self, output_dir: Path) -> None:
        """
        Write results to output directory.

        Creates:
        - predictions.jsonl: SWE-bench standard format
        - metrics.json: Summary statistics

        Args:
            output_dir: Directory to write results to

        Raises:
            RuntimeError: If writing to output_dir fails due to I/O issues
        """
        try:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

            # Write predictions.jsonl (SWE-bench format)
            self._write_predictions(output_dir)

            # Write metrics.json (summary stats)
            self._write_metrics(output_dir)
        except (IOError, OSError, PermissionError) as e:
            raise RuntimeError(
                f"Failed to write results to {output_dir}: {e}"
            ) from e

    def _write_predictions(self, output_dir: Path) -> None:
        """Write predictions in SWE-bench format."""
        predictions_file = output_dir / "predictions.jsonl"

        with open(predictions_file, "w") as f:
            for result in self.results:
                line = {
                    "instance_id": result.instance_id,
                    "model_patch": result.patch,
                    "model_name_or_path": "attractor-flow-swe-bench"
                }
                f.write(json.dumps(line) + "\n")

    def _write_metrics(self, output_dir: Path) -> None:
        """Write summary metrics."""
        metrics_file = output_dir / "metrics.json"

        # Aggregate by mode
        by_mode = defaultdict(lambda: {"resolved": 0, "partial": 0, "failed": 0})
        regime_stats = defaultdict(int)
        intervention_stats = defaultdict(int)

        for result in self.results:
            mode = result.mode
            if result.resolution == ResolutionGrade.FULL:
                by_mode[mode]["resolved"] += 1
            elif result.resolution == ResolutionGrade.PARTIAL:
                by_mode[mode]["partial"] += 1
            else:
                by_mode[mode]["failed"] += 1

            # Count regime observations
            for regime in result.regimes_observed:
                regime_stats[regime] += 1

            # Count interventions
            for intervention in result.interventions_applied:
                intervention_stats[intervention] += 1

        # Calculate pass rates
        for mode_data in by_mode.values():
            total = sum(mode_data.values())
            mode_data["pass_rate"] = (
                mode_data["resolved"] / total if total > 0 else 0.0
            )

        # Build metrics dict
        metrics = {
            "total": len(self.results),
            "by_mode": dict(by_mode),
            "regime_distribution": dict(regime_stats),
            "interventions": dict(intervention_stats),
        }

        with open(metrics_file, "w") as f:
            json.dump(metrics, f, indent=2)
