"""
Evaluate patches against SWE-bench test suites.

Note: Docker/swebench evaluation backend is a Task 4 concern (deliberately stubbed).
      Full integration deferred pending swebench container setup and API finalization.
"""

import subprocess
from typing import Optional

from swebench_af.types import SWEbenchInstance, EvaluationResults, ResolutionGrade


class InstanceEvaluator:
    """Evaluate a patch against a SWE-bench instance."""

    @staticmethod
    def evaluate(instance: SWEbenchInstance, patch: str) -> EvaluationResults:
        """
        Evaluate a patch by applying it and running tests.

        Args:
            instance: The SWE-bench instance to evaluate
            patch: Unified diff patch string

        Returns:
            EvaluationResults with pass/fail counts and resolution grade

        Raises:
            NotImplementedError: If swebench docker is not available
        """
        # Try to use swebench harness first
        try:
            from swebench.harness import run_evaluation
            return _evaluate_with_swebench(instance, patch, run_evaluation)
        except ImportError:
            pass

        # Fallback to docker subprocess
        try:
            return _evaluate_with_docker(instance, patch)
        except Exception as e:
            raise NotImplementedError(
                "Neither swebench harness nor docker evaluation is available. "
                "Install swebench with: pip install swebench[docker] "
                f"Error: {e}"
            ) from e


def _evaluate_with_swebench(
    instance: SWEbenchInstance,
    patch: str,
    run_evaluation_func
) -> EvaluationResults:
    """
    Use swebench.harness.run_evaluation if available.

    TODO: Task 4 - Full swebench integration pending container and API finalization.
    """
    try:
        # Call swebench's evaluation function
        # This is a placeholder that would need to be customized based on swebench API
        result = run_evaluation_func(
            instance_id=instance.instance_id,
            repo=instance.repo,
            base_commit=instance.base_commit,
            patch=patch
        )

        # Parse result and return EvaluationResults
        # This is pseudo-code; actual format depends on swebench API
        return _parse_swebench_result(result, instance)

    except Exception as e:
        raise RuntimeError(
            f"swebench evaluation failed for {instance.instance_id}: {e}"
        ) from e


def _evaluate_with_docker(
    instance: SWEbenchInstance,
    patch: str
) -> EvaluationResults:
    """
    Use docker subprocess to run evaluation.

    TODO: Task 4 - Docker evaluation backend deferred.
    """
    # This would invoke docker to:
    # 1. Clone/checkout the repo at base_commit
    # 2. Apply the patch
    # 3. Run fail_to_pass tests
    # 4. Run pass_to_pass tests
    # 5. Parse results

    raise NotImplementedError(
        "Docker evaluation not yet implemented. "
        "Install swebench with: pip install swebench[docker]"
    )


def _parse_swebench_result(
    result: dict,
    instance: SWEbenchInstance
) -> EvaluationResults:
    """
    Parse swebench evaluation result into EvaluationResults.

    This is a placeholder; actual parsing depends on swebench's result format.
    """
    # Assuming result has structure like:
    # {
    #     "fail_to_pass": {"PASSED": [...], "FAILED": [...]},
    #     "pass_to_pass": {"PASSED": [...], "FAILED": [...]},
    # }

    fail_to_pass_passed = result.get("fail_to_pass", {}).get("PASSED", [])
    fail_to_pass_failed = result.get("fail_to_pass", {}).get("FAILED", [])
    pass_to_pass_passed = result.get("pass_to_pass", {}).get("PASSED", [])
    pass_to_pass_regressed = result.get("pass_to_pass", {}).get("FAILED", [])

    # Determine grade
    all_fail_to_pass_passed = (
        len(fail_to_pass_passed) == len(instance.fail_to_pass)
        and len(fail_to_pass_failed) == 0
    )
    no_pass_to_pass_regressed = len(pass_to_pass_regressed) == 0

    if all_fail_to_pass_passed and no_pass_to_pass_regressed:
        grade = ResolutionGrade.FULL
    elif len(fail_to_pass_passed) > 0 and no_pass_to_pass_regressed:
        grade = ResolutionGrade.PARTIAL
    else:
        grade = ResolutionGrade.NO

    return EvaluationResults(
        fail_to_pass_passed=fail_to_pass_passed,
        fail_to_pass_failed=fail_to_pass_failed,
        pass_to_pass_passed=pass_to_pass_passed,
        pass_to_pass_regressed=pass_to_pass_regressed,
        grade=grade,
    )
