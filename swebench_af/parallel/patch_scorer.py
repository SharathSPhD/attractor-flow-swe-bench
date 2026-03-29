"""
Patch scoring for parallel branch selection in PITCHFORK bifurcation.

Scores patches by running FAIL_TO_PASS tests in Docker.
"""

import re
from typing import Optional
from swebench_af.types import ScoreResult, SWEbenchInstance

logger = None
try:
    import logging
    logger = logging.getLogger(__name__)
except Exception:
    pass


class PatchScorer:
    """
    Scores a patch by running FAIL_TO_PASS tests in Docker.

    Used by ParallelManager to pick the best patch from parallel branches.
    """

    async def score(self, patch: str, instance: SWEbenchInstance) -> ScoreResult:
        """
        Apply patch to Docker container, run FAIL_TO_PASS tests, return ScoreResult.

        If Docker not available, returns ScoreResult with patch_applied=False, error="Docker not available".
        If patch fails to apply, returns ScoreResult with patch_applied=False.

        Args:
            patch: Unified diff patch string
            instance: SWEbenchInstance with fail_to_pass test list

        Returns:
            ScoreResult with test counts and patch application status
        """
        # Check if patch is valid
        if not patch or not self._apply_patch_fallback(patch):
            return ScoreResult(
                fail_to_pass_count=0,
                fail_to_pass_total=len(instance.fail_to_pass),
                pass_to_pass_regressed=0,
                patch_applied=False,
                error="Patch validation failed",
            )

        try:
            # Try to run tests in Docker
            passing_tests = await self._run_tests_in_docker(patch, instance)
            fail_to_pass_count = len(
                [t for t in instance.fail_to_pass if t in passing_tests]
            )
            return ScoreResult(
                fail_to_pass_count=fail_to_pass_count,
                fail_to_pass_total=len(instance.fail_to_pass),
                pass_to_pass_regressed=0,  # Would need to run pass_to_pass tests
                patch_applied=True,
            )
        except Exception as e:
            # Docker not available or test run failed
            if logger:
                logger.debug(f"Docker test run failed: {e}")
            # Fallback to basic patch validation
            return ScoreResult(
                fail_to_pass_count=0,
                fail_to_pass_total=len(instance.fail_to_pass),
                pass_to_pass_regressed=0,
                patch_applied=False,
                error="Docker not available",
            )

    async def _run_tests_in_docker(
        self, patch: str, instance: SWEbenchInstance
    ) -> list[str]:
        """
        Run FAIL_TO_PASS tests in Docker container.

        This is a placeholder for the actual Docker integration.
        A real implementation would:
        1. Spin up a Docker container for the repo/commit
        2. Apply the patch
        3. Run each test in instance.fail_to_pass
        4. Return list of passing test names

        Args:
            patch: Unified diff patch string
            instance: SWEbenchInstance with test list

        Returns:
            List of test names that pass

        Raises:
            Exception: If Docker not available or test run fails
        """
        # Placeholder: raise to indicate Docker not available
        raise RuntimeError("Docker integration not yet implemented")

    def _apply_patch_fallback(self, patch: str) -> bool:
        """
        Lightweight local check: does the patch parse as a valid unified diff?

        Used as a fallback when Docker is unavailable.

        Args:
            patch: Unified diff patch string

        Returns:
            True if patch appears to be valid unified diff format
        """
        if not patch or not isinstance(patch, str):
            return False

        # Check for unified diff markers
        has_file_header = bool(re.search(r'^--- ', patch, re.MULTILINE))
        has_content_change = bool(re.search(r'^[+-]', patch, re.MULTILINE))

        return has_file_header and has_content_change
