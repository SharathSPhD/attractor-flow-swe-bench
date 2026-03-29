"""
Unit tests for MetricsTracker.
"""

import pytest
from swebench_af.agent.metrics_tracker import MetricsTracker
from swebench_af.types import MetricsSnapshot


@pytest.fixture
def tracker():
    """Create a MetricsTracker with sample fail_to_pass tests."""
    fail_to_pass = [
        "test_parsing.py::test_datetime_with_tz",
        "test_parsing.py::test_parse_iso",
    ]
    return MetricsTracker(fail_to_pass)


def test_init(tracker):
    """Test basic initialization."""
    assert tracker._fail_to_pass == [
        "test_parsing.py::test_datetime_with_tz",
        "test_parsing.py::test_parse_iso",
    ]
    assert tracker._tool_calls == 0
    assert len(tracker._edited_files) == 0
    assert tracker._last_error is None


def test_record_tool_call(tracker):
    """Test recording a tool call."""
    tracker.record_tool_call("str_replace_based_edit_tool", {"file_name": "utils/parsing.py"})
    assert tracker._tool_calls == 1
    assert "utils/parsing.py" in tracker._edited_files

    tracker.record_tool_call("str_replace_based_edit_tool", {"file_name": "tests/test_parsing.py"})
    assert tracker._tool_calls == 2
    assert len(tracker._edited_files) == 2


def test_record_tool_call_no_file(tracker):
    """Test recording a tool call without file info."""
    tracker.record_tool_call("bash", {"command": "ls"})
    assert tracker._tool_calls == 1
    assert len(tracker._edited_files) == 0


def test_record_observation_with_error(tracker):
    """Test extracting error from observation."""
    observation = """
    Traceback (most recent call last):
      File "test.py", line 10, in <module>
    ImportError: cannot import name 'parse_datetime_with_tz'
    """
    tracker.record_observation(observation)
    assert tracker._last_error is not None
    assert "ImportError" in tracker._last_error


def test_record_observation_with_exception(tracker):
    """Test extracting exception from observation."""
    observation = "RuntimeError: Connection failed"
    tracker.record_observation(observation)
    assert tracker._last_error is not None
    assert "RuntimeError" in tracker._last_error


def test_record_observation_no_error(tracker):
    """Test observation with no error."""
    observation = "Successfully completed all tasks"
    tracker.record_observation(observation)
    assert tracker._last_error is None


def test_update_test_results(tracker):
    """Test updating test results."""
    passing_tests = ["test_parsing.py::test_datetime_with_tz", "other_test.py::test_other"]
    tracker.update_test_results(passing_tests)
    assert len(tracker._fail_to_pass_passing) == 1
    assert "test_parsing.py::test_datetime_with_tz" in tracker._fail_to_pass_passing


def test_snapshot(tracker):
    """Test generating a metrics snapshot."""
    tracker.record_tool_call("str_replace_based_edit_tool", {"file_name": "utils/parsing.py"})
    tracker.update_test_results(["test_parsing.py::test_datetime_with_tz"])
    tracker.record_observation("Error: test failed")

    snapshot = tracker.snapshot(5)

    assert isinstance(snapshot, MetricsSnapshot)
    assert snapshot.step == 5
    assert snapshot.tool_call_count == 1
    assert "utils/parsing.py" in snapshot.edited_files
    assert len(snapshot.fail_to_pass_passing) == 1
    assert snapshot.fail_to_pass_total == 2
    assert snapshot.last_error is not None


def test_snapshot_empty(tracker):
    """Test snapshot with no activity."""
    snapshot = tracker.snapshot(0)

    assert snapshot.step == 0
    assert snapshot.tool_call_count == 0
    assert len(snapshot.edited_files) == 0
    assert len(snapshot.fail_to_pass_passing) == 0
    assert snapshot.fail_to_pass_total == 2


def test_reset(tracker):
    """Test resetting the tracker."""
    tracker.record_tool_call("str_replace_based_edit_tool", {"file_name": "utils/parsing.py"})
    tracker.update_test_results(["test_parsing.py::test_datetime_with_tz"])

    tracker.reset()

    assert tracker._tool_calls == 0
    assert len(tracker._edited_files) == 0
    assert len(tracker._fail_to_pass_passing) == 0
    assert tracker._last_error is None
    assert tracker._last_action_summary is None


def test_multiple_operations(tracker):
    """Test multiple operations in sequence."""
    # Record several tool calls
    tracker.record_tool_call("str_replace_based_edit_tool", {"file_name": "file1.py"})
    tracker.record_tool_call("str_replace_based_edit_tool", {"file_name": "file2.py"})
    tracker.record_tool_call("bash", {"command": "python -m pytest test_file.py"})

    # Update test results
    tracker.update_test_results(["test_parsing.py::test_datetime_with_tz"])

    # Record error
    tracker.record_observation("AssertionError: Expected 5, got 3")

    # Get snapshot
    snapshot = tracker.snapshot(10)

    assert snapshot.step == 10
    assert snapshot.tool_call_count == 3
    assert len(snapshot.edited_files) == 2
    assert snapshot.fail_to_pass_total == 2
    assert len(snapshot.fail_to_pass_passing) == 1
    assert "AssertionError" in snapshot.last_error
