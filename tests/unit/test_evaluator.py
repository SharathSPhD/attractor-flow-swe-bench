"""Unit tests for evaluator module."""

import pytest
from unittest.mock import patch, MagicMock

from swebench_af.harness.evaluator import (
    InstanceEvaluator,
    _parse_swebench_result,
)
from swebench_af.types import (
    SWEbenchInstance,
    EvaluationResults,
    ResolutionGrade,
)


class TestInstanceEvaluator:
    """Test InstanceEvaluator class."""

    def test_instantiation(self):
        """Test InstanceEvaluator can be instantiated."""
        evaluator = InstanceEvaluator()
        assert evaluator is not None

    def test_evaluate_raises_not_implemented_without_swebench(self):
        """Test evaluate raises NotImplementedError when swebench is not available."""
        instance = SWEbenchInstance(
            instance_id="test-1",
            repo="django/django",
            base_commit="abc123",
            problem_statement="Fix the bug",
            hints_text="",
            fail_to_pass=["test.py::test_a"],
            pass_to_pass=["test.py::test_b"],
            environment_setup_commit="def456",
            version="1.0",
        )
        patch_str = "--- a/file.py\n+++ b/file.py"

        with patch("builtins.__import__", side_effect=ImportError):
            with pytest.raises(NotImplementedError) as exc_info:
                InstanceEvaluator.evaluate(instance, patch_str)

            error_msg = str(exc_info.value)
            assert "swebench" in error_msg or "docker" in error_msg


class TestParseSwebenchResult:
    """Test _parse_swebench_result function."""

    def test_parse_well_formed_result(self):
        """Test parsing a well-formed swebench result dict."""
        instance = SWEbenchInstance(
            instance_id="test-1",
            repo="django/django",
            base_commit="abc123",
            problem_statement="Fix",
            hints_text="",
            fail_to_pass=["test.py::test_a", "test.py::test_b"],
            pass_to_pass=["test.py::test_c"],
            environment_setup_commit="def456",
            version="1.0",
        )

        result = {
            "fail_to_pass": {
                "PASSED": ["test.py::test_a", "test.py::test_b"],
                "FAILED": [],
            },
            "pass_to_pass": {
                "PASSED": ["test.py::test_c"],
                "FAILED": [],
            },
        }

        eval_results = _parse_swebench_result(result, instance)

        assert isinstance(eval_results, EvaluationResults)
        assert eval_results.fail_to_pass_passed == ["test.py::test_a", "test.py::test_b"]
        assert eval_results.fail_to_pass_failed == []
        assert eval_results.pass_to_pass_passed == ["test.py::test_c"]
        assert eval_results.pass_to_pass_regressed == []
        assert eval_results.grade == ResolutionGrade.FULL
        assert eval_results.resolved is True

    def test_parse_partial_result(self):
        """Test parsing a partial resolution result."""
        instance = SWEbenchInstance(
            instance_id="test-2",
            repo="numpy/numpy",
            base_commit="xyz789",
            problem_statement="Issue",
            hints_text="",
            fail_to_pass=["test.py::test_a", "test.py::test_b"],
            pass_to_pass=["test.py::test_c"],
            environment_setup_commit="uvw012",
            version="2.0",
        )

        result = {
            "fail_to_pass": {
                "PASSED": ["test.py::test_a"],
                "FAILED": ["test.py::test_b"],
            },
            "pass_to_pass": {
                "PASSED": ["test.py::test_c"],
                "FAILED": [],
            },
        }

        eval_results = _parse_swebench_result(result, instance)

        assert eval_results.grade == ResolutionGrade.PARTIAL
        assert eval_results.resolved is False
        assert eval_results.fail_to_pass_count == 1

    def test_parse_failed_result(self):
        """Test parsing a failed resolution result."""
        instance = SWEbenchInstance(
            instance_id="test-3",
            repo="scipy/scipy",
            base_commit="abc999",
            problem_statement="Issue",
            hints_text="",
            fail_to_pass=["test.py::test_a"],
            pass_to_pass=["test.py::test_b"],
            environment_setup_commit="def999",
            version="3.0",
        )

        result = {
            "fail_to_pass": {
                "PASSED": [],
                "FAILED": ["test.py::test_a"],
            },
            "pass_to_pass": {
                "PASSED": ["test.py::test_b"],
                "FAILED": [],
            },
        }

        eval_results = _parse_swebench_result(result, instance)

        assert eval_results.grade == ResolutionGrade.NO
        assert eval_results.resolved is False

    def test_parse_result_with_regression(self):
        """Test parsing result with pass_to_pass regression."""
        instance = SWEbenchInstance(
            instance_id="test-4",
            repo="flask/flask",
            base_commit="reg123",
            problem_statement="Issue",
            hints_text="",
            fail_to_pass=["test.py::test_a"],
            pass_to_pass=["test.py::test_b", "test.py::test_c"],
            environment_setup_commit="reg456",
            version="1.5",
        )

        result = {
            "fail_to_pass": {
                "PASSED": ["test.py::test_a"],
                "FAILED": [],
            },
            "pass_to_pass": {
                "PASSED": ["test.py::test_b"],
                "FAILED": ["test.py::test_c"],  # Regression!
            },
        }

        eval_results = _parse_swebench_result(result, instance)

        assert eval_results.grade == ResolutionGrade.NO
        assert len(eval_results.pass_to_pass_regressed) == 1

    def test_parse_result_missing_keys(self):
        """Test parsing result with missing keys (graceful handling)."""
        instance = SWEbenchInstance(
            instance_id="test-5",
            repo="requests/requests",
            base_commit="miss123",
            problem_statement="Issue",
            hints_text="",
            fail_to_pass=["test.py::test_a"],
            pass_to_pass=["test.py::test_b"],
            environment_setup_commit="miss456",
            version="2.0",
        )

        # Minimal result dict with missing nested keys
        result = {}

        eval_results = _parse_swebench_result(result, instance)

        assert isinstance(eval_results, EvaluationResults)
        assert eval_results.fail_to_pass_passed == []
        assert eval_results.fail_to_pass_failed == []
        assert eval_results.pass_to_pass_passed == []
        assert eval_results.pass_to_pass_regressed == []
        # Should default to NO grade when nothing passes
        assert eval_results.grade == ResolutionGrade.NO
