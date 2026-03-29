"""
Unit tests for StateTextFormatter.
"""

import pytest
from swebench_af.agent.state_formatter import StateTextFormatter
from swebench_af.types import MetricsSnapshot, SWEbenchInstance


@pytest.fixture
def formatter():
    """Create a StateTextFormatter instance."""
    return StateTextFormatter()


@pytest.fixture
def sample_instance():
    """Create a sample SWEbenchInstance."""
    return SWEbenchInstance(
        instance_id="test_issue_001",
        repo="test/repo",
        base_commit="abc123",
        problem_statement="Fix the parsing bug in datetime handling",
        hints_text="Check utils/parsing.py",
        fail_to_pass=["test_parsing.py::test_datetime_with_tz"],
        pass_to_pass=["test_core.py::test_basic"],
        environment_setup_commit="def456",
        version="1.0.0",
    )


def test_format_basic(formatter, sample_instance):
    """Test basic format output."""
    metrics = MetricsSnapshot(
        step=5,
        tool_call_count=10,
        edited_files=["utils/parsing.py"],
        fail_to_pass_passing=["test_parsing.py::test_datetime_with_tz"],
        fail_to_pass_total=2,
        last_error="ImportError: cannot import name 'parse_datetime_with_tz'",
        last_action_summary="Applied str_replace to add timezone handling",
    )

    result = formatter.format(5, "error output", metrics, sample_instance)

    assert "Step 5: Code Evolution Progress" in result
    assert "Phase:" in result
    assert "Test Progress:" in result
    assert "Error Summary:" in result
    assert "Files Modified:" in result
    assert "Total Tool Calls: 10" in result
    assert "Recent Action:" in result


def test_infer_phase_converging(formatter, sample_instance):
    """Test phase inference when >50% tests passing."""
    metrics = MetricsSnapshot(
        step=10,
        tool_call_count=20,
        edited_files=["file1.py", "file2.py"],
        fail_to_pass_passing=["test1", "test2", "test3"],
        fail_to_pass_total=5,
    )

    phase = formatter._infer_phase(10, metrics, sample_instance)
    assert phase == "CONVERGING"


def test_infer_phase_exploring(formatter, sample_instance):
    """Test phase inference when many files touched."""
    metrics = MetricsSnapshot(
        step=10,
        tool_call_count=20,
        edited_files=["file1.py", "file2.py", "file3.py", "file4.py"],
        fail_to_pass_passing=["test1"],
        fail_to_pass_total=5,
    )

    phase = formatter._infer_phase(10, metrics, sample_instance)
    assert phase == "EXPLORING"


def test_infer_phase_initializing_no_progress(formatter, sample_instance):
    """Test phase inference with no test progress."""
    metrics = MetricsSnapshot(
        step=2,
        tool_call_count=2,
        edited_files=[],
        fail_to_pass_passing=[],
        fail_to_pass_total=3,
    )

    phase = formatter._infer_phase(2, metrics, sample_instance)
    assert phase == "INITIALIZING"


def test_infer_phase_initializing_zero_tests(formatter, sample_instance):
    """Test phase inference when no tests defined."""
    metrics = MetricsSnapshot(
        step=2,
        tool_call_count=2,
        edited_files=["file1.py"],
        fail_to_pass_passing=[],
        fail_to_pass_total=0,
    )

    phase = formatter._infer_phase(2, metrics, sample_instance)
    assert phase == "INITIALIZING"


def test_format_test_status(formatter):
    """Test test status formatting."""
    metrics = MetricsSnapshot(
        step=5,
        tool_call_count=1,
        edited_files=[],
        fail_to_pass_passing=["test1", "test2"],
        fail_to_pass_total=8,
    )

    status = formatter._format_test_status(metrics)
    assert status == "2/8 FAIL_TO_PASS tests passing"


def test_format_test_status_all_passing(formatter):
    """Test test status when all passing."""
    metrics = MetricsSnapshot(
        step=5,
        tool_call_count=1,
        edited_files=[],
        fail_to_pass_passing=["test1", "test2", "test3"],
        fail_to_pass_total=3,
    )

    status = formatter._format_test_status(metrics)
    assert status == "3/3 FAIL_TO_PASS tests passing"


def test_extract_error_with_exception(formatter):
    """Test error extraction with Exception keyword."""
    observation = "Some output\nException: ValueError: invalid literal\nMore output"

    error = formatter._extract_error(observation)
    assert "ValueError: invalid literal" in error


def test_extract_error_with_error_keyword(formatter):
    """Test error extraction with Error keyword."""
    observation = "Running test\nError: ImportError: cannot import\nNext line"

    error = formatter._extract_error(observation)
    assert "ImportError: cannot import" in error


def test_extract_error_with_traceback(formatter):
    """Test error extraction with Traceback."""
    observation = "Output\nTraceback (most recent call last):\nFile ...\nNext"

    error = formatter._extract_error(observation)
    assert "Traceback (most recent call last):" in error


def test_extract_error_with_failed_test(formatter):
    """Test error extraction with FAILED keyword."""
    observation = "test output\nFAILED test_something.py::test_case\nMore output"

    error = formatter._extract_error(observation)
    assert "FAILED test_something.py" in error


def test_extract_error_no_error(formatter):
    """Test error extraction when no error present."""
    observation = "Some normal output\nNo errors here\nAll good"

    error = formatter._extract_error(observation)
    assert error == "None"


def test_extract_error_truncation(formatter):
    """Test that extracted error is truncated to 150 chars."""
    long_error = "Error: " + "A" * 200
    observation = f"Output\n{long_error}\nMore"

    error = formatter._extract_error(observation)
    assert len(error) <= 150


def test_format_files_multiple(formatter):
    """Test formatting multiple files."""
    files = ["utils/parsing.py", "tests/test_parsing.py", "conf.py"]

    result = formatter._format_files(files)
    assert "3 (" in result
    assert "utils/parsing.py" in result
    assert "tests/test_parsing.py" in result
    assert "conf.py" in result


def test_format_files_many(formatter):
    """Test formatting many files (should show only first 3)."""
    files = ["file1.py", "file2.py", "file3.py", "file4.py", "file5.py"]

    result = formatter._format_files(files)
    assert "5 (" in result
    assert "file1.py" in result
    assert "file2.py" in result
    assert "file3.py" in result
    # Should not show file4 or file5
    assert "file4.py" not in result


def test_format_files_empty(formatter):
    """Test formatting no files."""
    files = []

    result = formatter._format_files(files)
    assert result == "0 (none)"


def test_format_files_single(formatter):
    """Test formatting single file."""
    files = ["single.py"]

    result = formatter._format_files(files)
    assert "1 (single.py)" in result


def test_make_goal_text(formatter):
    """Test goal text creation."""
    instance = SWEbenchInstance(
        instance_id="test",
        repo="test/repo",
        base_commit="abc",
        problem_statement="This is a test issue about fixing the datetime module with a very long description that might exceed limits",
        hints_text="",
        fail_to_pass=[],
        pass_to_pass=[],
        environment_setup_commit="def",
        version="1.0",
    )

    goal = formatter.make_goal_text(instance)
    assert goal.startswith("Goal:")
    assert "test issue" in goal
    # Should be truncated to ~200 chars
    assert len(goal) <= 210


def test_make_goal_text_whitespace_cleanup(formatter):
    """Test that goal text cleans up whitespace."""
    instance = SWEbenchInstance(
        instance_id="test",
        repo="test/repo",
        base_commit="abc",
        problem_statement="This   has   extra    spaces\n  and newlines\n\n  everywhere",
        hints_text="",
        fail_to_pass=[],
        pass_to_pass=[],
        environment_setup_commit="def",
        version="1.0",
    )

    goal = formatter.make_goal_text(instance)
    # Should normalize whitespace
    assert "extra    spaces" not in goal
    assert "  " not in goal


def test_format_integration(formatter, sample_instance):
    """Integration test with realistic metrics."""
    metrics = MetricsSnapshot(
        step=7,
        tool_call_count=14,
        edited_files=["utils/parsing.py", "tests/test_parsing.py", "conf.py"],
        fail_to_pass_passing=["test_parsing.py::test_datetime_with_tz"],
        fail_to_pass_total=2,
        last_error="ImportError: cannot import name 'parse_datetime_with_tz'",
        last_action_summary="Applied str_replace_editor to add timezone handling",
    )

    observation = (
        "Output: [some output]\nError: ImportError: cannot import name 'parse_datetime_with_tz'\n"
        "Trace info..."
    )

    result = formatter.format(7, observation, metrics, sample_instance)

    # Check all required sections present
    assert "Step 7:" in result
    assert "Phase:" in result
    assert "Test Progress: 1/2" in result
    assert "Error Summary: Error: ImportError" in result
    assert "Files Modified: 3" in result
    assert "Total Tool Calls: 14" in result
    assert "Recent Action:" in result
