"""
Sub-agent for parallel execution during PITCHFORK bifurcation.

Each branch gets the same instance state but a different semantic hint.
"""

import logging
from typing import TYPE_CHECKING
from swebench_af.types import SWEbenchInstance

if TYPE_CHECKING:
    from swebench_af.agent.swe_agent_wrapper import SWEAgentWrapper

logger = logging.getLogger(__name__)


class AttractorSubAgent:
    """
    A lightweight SWE-agent branch for parallel execution during PITCHFORK bifurcation.

    Each branch gets the same instance state but a different semantic hint.
    """

    def __init__(
        self,
        wrapper: "SWEAgentWrapper",
        semantic_hint: str,
        max_steps: int = 15,
    ):
        """
        Initialize the sub-agent.

        Args:
            wrapper: SWEAgentWrapper instance for running the agent
            semantic_hint: Semantic hint for this branch (e.g., "Cluster A: focus on X")
            max_steps: Maximum steps for this branch (PITCHFORK_MAX_STEPS_PER_BRANCH)
        """
        self.wrapper = wrapper
        self.semantic_hint = semantic_hint
        self.max_steps = max_steps

    async def run(self, instance: SWEbenchInstance) -> tuple[str, dict]:
        """
        Run this sub-agent branch on the instance.

        Returns (patch, metadata_dict).
        The semantic_hint is prepended to the problem_statement as extra context.

        Args:
            instance: SWEbenchInstance to evaluate

        Returns:
            Tuple of (patch_string, metadata_dict) with results from this branch
        """
        # Create a modified instance with hint prepended to problem statement
        modified_instance = self._augment_instance_with_hint(instance)

        try:
            # Run wrapper with temporary max_steps override
            original_max_steps = self.wrapper.max_steps
            self.wrapper.max_steps = self.max_steps

            try:
                result = await self.wrapper.run_instance(modified_instance)

                # Return patch and metadata
                metadata = {
                    "hint": self.semantic_hint,
                    "steps_taken": result.steps_taken,
                    "error": result.error,
                }
                return (result.patch, metadata)

            finally:
                # Restore original max_steps, even if error occurs
                self.wrapper.max_steps = original_max_steps

        except Exception as e:
            logger.error(f"Error in sub-agent branch: {e}", exc_info=True)
            return ("", {"hint": self.semantic_hint, "error": str(e)})

    def _augment_instance_with_hint(self, instance: SWEbenchInstance) -> SWEbenchInstance:
        """
        Create a modified instance with semantic hint prepended to problem_statement.

        Args:
            instance: Original SWEbenchInstance

        Returns:
            New SWEbenchInstance with augmented problem_statement
        """
        # Prepend hint to problem statement
        augmented_problem = f"{self.semantic_hint}\n\nOriginal problem:\n{instance.problem_statement}"

        # Create new instance with same fields but modified problem_statement
        return SWEbenchInstance(
            instance_id=instance.instance_id,
            repo=instance.repo,
            base_commit=instance.base_commit,
            problem_statement=augmented_problem,
            hints_text=instance.hints_text,
            fail_to_pass=instance.fail_to_pass,
            pass_to_pass=instance.pass_to_pass,
            environment_setup_commit=instance.environment_setup_commit,
            version=instance.version,
            difficulty=instance.difficulty,
        )
