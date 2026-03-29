"""
State text formatter for AttractorFlow embedding.

Encodes SWE-bench step context into narrative text for attractorflow_record_state.
The text is embedded by AttractorFlow's all-MiniLM-L6-v2 sentence transformer
into 384-dimensional space for trajectory analysis.
"""

from typing import List
from swebench_af.types import MetricsSnapshot, SWEbenchInstance


class StateTextFormatter:
    """
    Encodes SWE-bench step context into narrative text for attractorflow_record_state.
    """

    def format(
        self,
        step: int,
        observation: str,
        metrics: MetricsSnapshot,
        instance: SWEbenchInstance,
    ) -> str:
        """
        Produces text like:

        Step 7: Code Evolution Progress

        Phase: EXPLORING
        Test Progress: 2/8 FAIL_TO_PASS tests passing
        Error Summary: ImportError: cannot import name 'parse_datetime_with_tz'
        Files Modified: 3 (utils/parsing.py, tests/test_parsing.py, conf.py)
        Total Tool Calls: 14
        Recent Action: Applied str_replace_editor to add timezone handling...
        """
        phase = self._infer_phase(step, metrics, instance)
        test_status = self._format_test_status(metrics)
        error_summary = self._extract_error(observation)
        files_str = self._format_files(metrics.edited_files)
        action_summary = (metrics.last_action_summary or observation[:200]).strip()

        return f"""Step {step}: Code Evolution Progress

Phase: {phase}
Test Progress: {test_status}
Error Summary: {error_summary}
Files Modified: {files_str}
Total Tool Calls: {metrics.tool_call_count}
Recent Action: {action_summary}"""

    def _infer_phase(self, step: int, metrics: MetricsSnapshot, instance: SWEbenchInstance) -> str:
        """
        Heuristic phase inference:
        - If >50% of FAIL_TO_PASS passing → CONVERGING
        - Else if many files touched → EXPLORING
        - Else → INITIALIZING (early steps)
        """
        if metrics.fail_to_pass_total == 0:
            return "INITIALIZING"

        passing_ratio = metrics.fail_to_pass_passing.__len__() / metrics.fail_to_pass_total
        if passing_ratio > 0.5:
            return "CONVERGING"

        if len(metrics.edited_files) > 2:
            return "EXPLORING"

        return "INITIALIZING"

    def _format_test_status(self, metrics: MetricsSnapshot) -> str:
        """Format test progress as 'X/Y FAIL_TO_PASS tests passing'."""
        passing = len(metrics.fail_to_pass_passing)
        total = metrics.fail_to_pass_total
        return f"{passing}/{total} FAIL_TO_PASS tests passing"

    def _extract_error(self, observation: str) -> str:
        """
        Extract first line containing Error/Exception/Traceback from observation.
        Returns first such line or 'None' if not found.
        """
        lines = observation.split("\n")
        for line in lines:
            if any(keyword in line for keyword in ["Error", "Exception", "Traceback", "FAILED"]):
                return line.strip()[:150]
        return "None"

    def _format_files(self, files: List[str]) -> str:
        """
        Format files as 'N (file1, file2, file3)' or '0 (none)'.
        """
        if not files:
            return "0 (none)"
        # Show up to 3 files
        shown_files = files[:3]
        files_str = ", ".join(shown_files)
        return f"{len(files)} ({files_str})"

    def make_goal_text(self, instance: SWEbenchInstance) -> str:
        """
        Summarize the problem_statement as a goal (first 200 chars, cleaned).
        """
        # Clean up whitespace
        goal = " ".join(instance.problem_statement.split())[:200]
        return f"Goal: {goal}"
