"""Unit tests for results module."""

import json
import tempfile
from pathlib import Path
import pytest

from swebench_af.harness.results import ResultsCollector
from swebench_af.types import PatchResult, ResolutionGrade


class TestResultsCollectorRecord:
    """Test ResultsCollector.record() method."""

    def test_record_single_result(self):
        """Test recording a single result."""
        collector = ResultsCollector()
        result = PatchResult(
            instance_id="test-1",
            patch="--- a/file.py\n+++ b/file.py",
            mode="baseline",
        )

        collector.record(result)

        assert len(collector.results) == 1
        assert collector.results[0].instance_id == "test-1"

    def test_record_multiple_results(self):
        """Test recording multiple results accumulates correctly."""
        collector = ResultsCollector()

        for i in range(5):
            result = PatchResult(
                instance_id=f"test-{i}",
                patch=f"--- a/file{i}.py\n+++ b/file{i}.py",
                mode="baseline" if i % 2 == 0 else "attractor",
            )
            collector.record(result)

        assert len(collector.results) == 5
        assert collector.results[0].instance_id == "test-0"
        assert collector.results[4].instance_id == "test-4"

    def test_record_preserves_resolution(self):
        """Test that recording preserves resolution grade."""
        collector = ResultsCollector()
        result = PatchResult(
            instance_id="test-resolved",
            patch="--- a/file.py\n+++ b/file.py",
            mode="attractor",
            resolution=ResolutionGrade.FULL,
        )

        collector.record(result)

        assert collector.results[0].resolution == ResolutionGrade.FULL


class TestResultsCollectorWrite:
    """Test ResultsCollector.write() method."""

    def test_write_creates_predictions_jsonl(self):
        """Test write() creates predictions.jsonl file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            collector = ResultsCollector()
            result = PatchResult(
                instance_id="test-1",
                patch="--- a/file.py\n+++ b/file.py",
                mode="baseline",
            )
            collector.record(result)

            collector.write(Path(tmpdir))

            predictions_file = Path(tmpdir) / "predictions.jsonl"
            assert predictions_file.exists()

    def test_write_creates_metrics_json(self):
        """Test write() creates metrics.json file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            collector = ResultsCollector()
            result = PatchResult(
                instance_id="test-1",
                patch="--- a/file.py\n+++ b/file.py",
                mode="baseline",
            )
            collector.record(result)

            collector.write(Path(tmpdir))

            metrics_file = Path(tmpdir) / "metrics.json"
            assert metrics_file.exists()

    def test_predictions_jsonl_format(self):
        """Test predictions.jsonl contains correct format per line."""
        with tempfile.TemporaryDirectory() as tmpdir:
            collector = ResultsCollector()
            collector.record(
                PatchResult(
                    instance_id="test-1",
                    patch="--- a/file.py\n+++ b/file.py",
                    mode="baseline",
                )
            )
            collector.record(
                PatchResult(
                    instance_id="test-2",
                    patch="--- a/file2.py\n+++ b/file2.py",
                    mode="attractor",
                )
            )

            collector.write(Path(tmpdir))

            predictions_file = Path(tmpdir) / "predictions.jsonl"
            lines = predictions_file.read_text().strip().split("\n")

            assert len(lines) == 2

            # Verify first line
            line1 = json.loads(lines[0])
            assert line1["instance_id"] == "test-1"
            assert "model_patch" in line1
            assert line1["model_name_or_path"] == "attractor-flow-swe-bench"

            # Verify second line
            line2 = json.loads(lines[1])
            assert line2["instance_id"] == "test-2"

    def test_metrics_json_structure(self):
        """Test metrics.json contains correct structure."""
        with tempfile.TemporaryDirectory() as tmpdir:
            collector = ResultsCollector()
            collector.record(
                PatchResult(
                    instance_id="test-1",
                    patch="patch1",
                    mode="baseline",
                    resolution=ResolutionGrade.FULL,
                )
            )
            collector.record(
                PatchResult(
                    instance_id="test-2",
                    patch="patch2",
                    mode="attractor",
                    resolution=ResolutionGrade.PARTIAL,
                )
            )
            collector.record(
                PatchResult(
                    instance_id="test-3",
                    patch="patch3",
                    mode="baseline",
                    resolution=ResolutionGrade.NO,
                )
            )

            collector.write(Path(tmpdir))

            metrics_file = Path(tmpdir) / "metrics.json"
            metrics = json.loads(metrics_file.read_text())

            assert "total" in metrics
            assert metrics["total"] == 3
            assert "by_mode" in metrics
            assert isinstance(metrics["by_mode"], dict)
            assert "regime_distribution" in metrics
            assert isinstance(metrics["regime_distribution"], dict)
            assert "interventions" in metrics
            assert isinstance(metrics["interventions"], dict)

    def test_metrics_by_mode_aggregation(self):
        """Test metrics by_mode correctly aggregates results."""
        with tempfile.TemporaryDirectory() as tmpdir:
            collector = ResultsCollector()

            # Two baseline results: one FULL, one PARTIAL
            collector.record(
                PatchResult(
                    instance_id="test-1",
                    patch="patch1",
                    mode="baseline",
                    resolution=ResolutionGrade.FULL,
                )
            )
            collector.record(
                PatchResult(
                    instance_id="test-2",
                    patch="patch2",
                    mode="baseline",
                    resolution=ResolutionGrade.PARTIAL,
                )
            )

            # One attractor result: FULL
            collector.record(
                PatchResult(
                    instance_id="test-3",
                    patch="patch3",
                    mode="attractor",
                    resolution=ResolutionGrade.FULL,
                )
            )

            collector.write(Path(tmpdir))

            metrics_file = Path(tmpdir) / "metrics.json"
            metrics = json.loads(metrics_file.read_text())

            by_mode = metrics["by_mode"]
            assert by_mode["baseline"]["resolved"] == 1
            assert by_mode["baseline"]["partial"] == 1
            assert by_mode["attractor"]["resolved"] == 1
            assert "pass_rate" in by_mode["baseline"]
            assert "pass_rate" in by_mode["attractor"]

    def test_metrics_regime_distribution(self):
        """Test metrics regime_distribution aggregates correctly."""
        with tempfile.TemporaryDirectory() as tmpdir:
            collector = ResultsCollector()

            collector.record(
                PatchResult(
                    instance_id="test-1",
                    patch="patch1",
                    mode="baseline",
                    regimes_observed=["STUCK", "EXPLORING"],
                )
            )
            collector.record(
                PatchResult(
                    instance_id="test-2",
                    patch="patch2",
                    mode="baseline",
                    regimes_observed=["EXPLORING", "CONVERGING"],
                )
            )

            collector.write(Path(tmpdir))

            metrics_file = Path(tmpdir) / "metrics.json"
            metrics = json.loads(metrics_file.read_text())

            regime_dist = metrics["regime_distribution"]
            assert regime_dist["STUCK"] == 1
            assert regime_dist["EXPLORING"] == 2
            assert regime_dist["CONVERGING"] == 1

    def test_metrics_interventions(self):
        """Test metrics interventions aggregation."""
        with tempfile.TemporaryDirectory() as tmpdir:
            collector = ResultsCollector()

            collector.record(
                PatchResult(
                    instance_id="test-1",
                    patch="patch1",
                    mode="baseline",
                    interventions_applied=["CHECKPOINT", "NUDGE"],
                )
            )
            collector.record(
                PatchResult(
                    instance_id="test-2",
                    patch="patch2",
                    mode="baseline",
                    interventions_applied=["CHECKPOINT"],
                )
            )

            collector.write(Path(tmpdir))

            metrics_file = Path(tmpdir) / "metrics.json"
            metrics = json.loads(metrics_file.read_text())

            interventions = metrics["interventions"]
            assert interventions["CHECKPOINT"] == 2
            assert interventions["NUDGE"] == 1

    def test_write_with_no_records(self):
        """Test write() with empty results (no records)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            collector = ResultsCollector()

            collector.write(Path(tmpdir))

            metrics_file = Path(tmpdir) / "metrics.json"
            assert metrics_file.exists()

            metrics = json.loads(metrics_file.read_text())
            assert metrics["total"] == 0
            assert metrics["by_mode"] == {}
            assert metrics["regime_distribution"] == {}
            assert metrics["interventions"] == {}

            predictions_file = Path(tmpdir) / "predictions.jsonl"
            assert predictions_file.exists()
            assert predictions_file.read_text() == ""

    def test_write_creates_output_dir_if_missing(self):
        """Test write() creates output directory if it doesn't exist."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "nested" / "output"
            assert not output_path.exists()

            collector = ResultsCollector()
            collector.record(
                PatchResult(
                    instance_id="test-1",
                    patch="patch1",
                    mode="baseline",
                )
            )

            collector.write(output_path)

            assert output_path.exists()
            assert (output_path / "predictions.jsonl").exists()
            assert (output_path / "metrics.json").exists()

    def test_write_to_readonly_dir_raises_runtime_error(self):
        """Test write() to read-only directory raises RuntimeError."""
        with tempfile.TemporaryDirectory() as tmpdir:
            readonly_path = Path(tmpdir) / "readonly"
            readonly_path.mkdir()

            # Make directory read-only
            import os
            os.chmod(readonly_path, 0o444)

            try:
                collector = ResultsCollector()
                collector.record(
                    PatchResult(
                        instance_id="test-1",
                        patch="patch1",
                        mode="baseline",
                    )
                )

                with pytest.raises(RuntimeError) as exc_info:
                    collector.write(readonly_path)

                error_msg = str(exc_info.value)
                assert "Failed to write results" in error_msg
                assert "readonly_path" in error_msg or str(readonly_path) in error_msg
            finally:
                # Restore permissions for cleanup
                os.chmod(readonly_path, 0o755)
