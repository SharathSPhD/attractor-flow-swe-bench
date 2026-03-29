"""
Parallel manager for PITCHFORK bifurcation handling.

Spawns concurrent sub-agent branches and selects the best patch.
"""

import asyncio
import logging
import re
from typing import TYPE_CHECKING

from swebench_af.types import SWEbenchInstance, AgentState, ScoreResult
from swebench_af.parallel.subagent import AttractorSubAgent
from swebench_af.parallel.patch_scorer import PatchScorer
from swebench_af.constants import PITCHFORK_MAX_STEPS_PER_BRANCH

if TYPE_CHECKING:
    from swebench_af.agent.swe_agent_wrapper import SWEAgentWrapper

logger = logging.getLogger(__name__)


class ParallelManager:
    """
    Handles PITCHFORK bifurcation: spawns 2 AttractorSubAgent branches,
    scores both patches, returns the best one.
    """

    def __init__(self):
        """Initialize the parallel manager."""
        self.scorer = PatchScorer()

    async def handle_bifurcation(
        self,
        bifurc_result: dict,
        agent_state: AgentState,
        instance: SWEbenchInstance,
        wrapper: "SWEAgentWrapper",
    ) -> tuple[str, list[dict]]:
        """
        Handle PITCHFORK bifurcation by running two concurrent branches.

        1. Parse decomposition_hint from bifurc_result
        2. Create 2 AttractorSubAgent instances with different hints
        3. Run both concurrently via asyncio.gather()
        4. Score both patches with PatchScorer
        5. Return (best_patch, [patch_a_info, patch_b_info])

        Selection logic:
        - If both passed all tests: prefer the one with more FAIL_TO_PASS passing
        - If one passed all: return that one
        - If neither: return the one with more FAIL_TO_PASS passing
        - If tie: return patch_a

        Args:
            bifurc_result: Dictionary from attractorflow_detect_bifurcation()
            agent_state: Current AgentState
            instance: SWEbenchInstance being evaluated
            wrapper: SWEAgentWrapper for spawning sub-agents

        Returns:
            Tuple of (best_patch_string, [patch_a_info_dict, patch_b_info_dict])
        """
        try:
            # Parse decomposition hint
            decomposition_hint = bifurc_result.get("decomposition_hint", "")
            hint_a, hint_b = self._parse_hints(decomposition_hint)

            logger.info(f"PITCHFORK bifurcation: Hint A={hint_a}, Hint B={hint_b}")

            # Create two sub-agents with different hints
            sub_agent_a = AttractorSubAgent(
                wrapper=wrapper,
                semantic_hint=hint_a,
                max_steps=PITCHFORK_MAX_STEPS_PER_BRANCH,
            )
            sub_agent_b = AttractorSubAgent(
                wrapper=wrapper,
                semantic_hint=hint_b,
                max_steps=PITCHFORK_MAX_STEPS_PER_BRANCH,
            )

            # Run both branches concurrently
            logger.info("Spawning parallel branches for bifurcation...")
            results = await asyncio.gather(
                sub_agent_a.run(instance),
                sub_agent_b.run(instance),
                return_exceptions=True,
            )

            # Handle per-branch exceptions
            if isinstance(results[0], Exception):
                patch_a, metadata_a = "", {"error": str(results[0]), "branch": "A"}
            else:
                patch_a, metadata_a = results[0]

            if isinstance(results[1], Exception):
                patch_b, metadata_b = "", {"error": str(results[1]), "branch": "B"}
            else:
                patch_b, metadata_b = results[1]

            logger.info(f"Branch A complete. Patch length: {len(patch_a)}")
            logger.info(f"Branch B complete. Patch length: {len(patch_b)}")

            # Score both patches
            score_a = await self.scorer.score(patch_a, instance)
            score_b = await self.scorer.score(patch_b, instance)

            # Select the best patch
            _, best_is_a = self._select_best_patch(score_a, score_b)
            best_patch = patch_a if best_is_a else patch_b

            # Prepare info dicts
            info_a = {
                "branch": "A",
                "hint": hint_a,
                "patch_length": len(patch_a),
                "fail_to_pass_count": score_a.fail_to_pass_count,
                "fail_to_pass_total": score_a.fail_to_pass_total,
                "passed_all": score_a.passed_all,
                "metadata": metadata_a,
            }
            info_b = {
                "branch": "B",
                "hint": hint_b,
                "patch_length": len(patch_b),
                "fail_to_pass_count": score_b.fail_to_pass_count,
                "fail_to_pass_total": score_b.fail_to_pass_total,
                "passed_all": score_b.passed_all,
                "metadata": metadata_b,
            }

            selected_branch = "A" if best_is_a else "B"
            logger.info(f"Selected branch {selected_branch} as best")

            return (best_patch, [info_a, info_b])

        except Exception as e:
            logger.error(f"Error in handle_bifurcation: {e}", exc_info=True)
            # Return empty patch and error info
            return ("", [{"error": str(e)}, {}])

    def _select_best_patch(
        self, score_a: ScoreResult, score_b: ScoreResult
    ) -> tuple[str, bool]:
        """
        Select the best patch based on test results.

        Selection logic:
        - If both passed all tests: prefer the one with more FAIL_TO_PASS passing
        - If one passed all: return that one
        - If neither: return the one with more FAIL_TO_PASS passing
        - If tie: return patch_a (best_is_a=True)

        Args:
            score_a: ScoreResult for patch A
            score_b: ScoreResult for patch B

        Returns:
            Tuple of (best_patch_for_formatting, best_is_a_flag)
            Note: The actual patch is selected by the caller using this flag
        """
        # Both passed all tests: pick one with more FAIL_TO_PASS passing
        if score_a.passed_all and score_b.passed_all:
            return ("", score_a.fail_to_pass_count >= score_b.fail_to_pass_count)

        # One passed all: return that one
        if score_a.passed_all:
            return ("", True)
        if score_b.passed_all:
            return ("", False)

        # Neither passed all: pick one with more FAIL_TO_PASS passing
        if score_a.fail_to_pass_count > score_b.fail_to_pass_count:
            return ("", True)
        if score_b.fail_to_pass_count > score_a.fail_to_pass_count:
            return ("", False)

        # Tie: return patch_a
        return ("", True)

    def _parse_hints(self, decomposition_hint: str) -> tuple[str, str]:
        """
        Split decomposition_hint into two cluster hints (A and B).

        Format: "Cluster A: <hint_a> OR Cluster B: <hint_b>"
        If parsing fails, use hint_a = decomposition_hint, hint_b = "alternative approach"

        Args:
            decomposition_hint: Decomposition hint string from bifurcation

        Returns:
            Tuple of (hint_a, hint_b)
        """
        if not decomposition_hint:
            return ("Focus on implementation", "Focus on testing")

        # Try to parse "Cluster A: ... OR Cluster B: ..." format (case insensitive)
        pattern = r"[Cc]luster\s+[Aa]:\s*([^OR]*?)\s+[OR]{2,}\s+[Cc]luster\s+[Bb]:\s*(.*)"
        match = re.search(pattern, decomposition_hint, re.IGNORECASE)

        if match:
            hint_a = match.group(1).strip()
            hint_b = match.group(2).strip()
            return (f"Cluster A: {hint_a}", f"Cluster B: {hint_b}")

        # Try simpler split on "OR" (case insensitive)
        parts = re.split(r"\s+[OR]{2,}\s+", decomposition_hint, flags=re.IGNORECASE)
        if len(parts) == 2:
            return (parts[0].strip(), parts[1].strip())

        # Fallback: use hint as-is and suggest alternative
        return (
            decomposition_hint.strip(),
            "Try alternative implementation approach",
        )
