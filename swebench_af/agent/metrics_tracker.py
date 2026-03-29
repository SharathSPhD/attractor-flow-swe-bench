"""
Metrics tracking for SWE-bench evaluation steps.

Accumulates per-step metrics (tool calls, file edits, test results, errors)
and produces MetricsSnapshot at any point in time.
"""

import re
from typing import Optional
from swebench_af.types import MetricsSnapshot


class MetricsTracker:
    """
    Accumulates per-step metrics for a single SWE-bench instance evaluation.

    Tracks: files edited, tool calls made, test results, most recent error.
    Produces MetricsSnapshot at any point in time.
    """

    def __init__(self, fail_to_pass: list[str]):
        """
        Initialize tracker.

        Args:
            fail_to_pass: List of test names that must go from FAIL to PASS.
        """
        self._fail_to_pass = fail_to_pass      # from instance
        self._edited_files: set[str] = set()
        self._tool_calls: int = 0
        self._fail_to_pass_passing: list[str] = []
        self._last_error: Optional[str] = None
        self._last_action_summary: Optional[str] = None

    def record_tool_call(self, tool_name: str, args: dict) -> None:
        """
        Record that a tool was called.

        Extract file edits from str_replace_based_edit_tool or create_file args.

        Args:
            tool_name: Name of the tool called (e.g. 'str_replace_based_edit_tool')
            args: Arguments dict passed to the tool
        """
        self._tool_calls += 1

        # Extract file path and update summary
        file_path = args.get('file_name') or args.get('path') or args.get('file')
        if file_path:
            self._edited_files.add(file_path)
            self._last_action_summary = f"Called {tool_name} on {file_path}"
        else:
            self._last_action_summary = f"Called {tool_name}"

    def record_observation(self, observation: str) -> None:
        """
        Extract error text from observation.

        Looks for lines containing Exception/Error/Traceback patterns.

        Args:
            observation: The agent's observation (output from a tool call)
        """
        lines = observation.split("\n")
        # First pass: look for specific error patterns (ImportError, RuntimeError, etc.)
        for line in lines:
            if any(kw in line for kw in ["Error", "Exception", "FAILED", "FAIL"]):
                # Skip generic "Traceback" lines, look for actual error messages
                if "Error" in line or "Exception" in line or "FAILED" in line or "FAIL" in line:
                    error_text = line.strip()[:200]
                    if error_text:
                        self._last_error = error_text
                        return

        # Second pass: accept Traceback as fallback
        for line in lines:
            if "Traceback" in line:
                error_text = line.strip()[:200]
                if error_text:
                    self._last_error = error_text
                    break

    def update_test_results(self, passing_tests: list[str]) -> None:
        """
        Update which FAIL_TO_PASS tests are currently passing.

        Args:
            passing_tests: List of test names that are currently passing
        """
        self._fail_to_pass_passing = [
            t for t in self._fail_to_pass if t in passing_tests
        ]

    def snapshot(self, step: int) -> MetricsSnapshot:
        """
        Return a MetricsSnapshot at the current step.

        Args:
            step: Current step number

        Returns:
            MetricsSnapshot with current metrics
        """
        return MetricsSnapshot(
            step=step,
            tool_call_count=self._tool_calls,
            edited_files=sorted(list(self._edited_files)),
            fail_to_pass_passing=self._fail_to_pass_passing.copy(),
            fail_to_pass_total=len(self._fail_to_pass),
            last_error=self._last_error,
            last_action_summary=self._last_action_summary,
        )

    def reset(self) -> None:
        """Reset all tracking (for reuse across instances)."""
        self._edited_files.clear()
        self._tool_calls = 0
        self._fail_to_pass_passing = []
        self._last_error = None
        self._last_action_summary = None
