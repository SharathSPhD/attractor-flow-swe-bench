"""
Wrapper for SWE-agent integration with AttractorFlow hooks.

Runs SWE-agent on a single instance, firing AgentHook callbacks at each step.
"""

import uuid
import logging
from typing import Optional, Callable, TYPE_CHECKING
from swebench_af.agent.agent_hook import AgentHook, HookContext
from swebench_af.agent.metrics_tracker import MetricsTracker
from swebench_af.types import PatchResult, SWEbenchInstance, ResolutionGrade

if TYPE_CHECKING:
    from swebench_af.agent.agent_hook import AgentHook

logger = logging.getLogger(__name__)


class SWEAgentNotAvailableError(Exception):
    """Raised when swe-agent is not installed."""
    pass


class SWEAgentWrapper:
    """
    Wraps SWE-agent to integrate AttractorFlow hooks into the evaluation loop.

    If swe_agent is not installed, raises SWEAgentNotAvailableError on init.
    """

    def __init__(
        self,
        model_name: str = "claude-sonnet-4-6",
        max_steps: int = 30,
        hook: Optional[AgentHook] = None,
        temperature: float = 1.0,
        agent_factory: Optional[Callable] = None,
    ):
        """
        Initialize the wrapper.

        Args:
            model_name: Claude model name for SWE-agent
            max_steps: Maximum steps per evaluation
            hook: Optional AgentHook for callbacks (e.g. AttractorFlowHook)
            temperature: Sampling temperature for the model
            agent_factory: Optional callable for testing; defaults to real SWE-agent

        Raises:
            SWEAgentNotAvailableError: If swe-agent is not installed and no agent_factory provided
        """
        self.model_name = model_name
        self.max_steps = max_steps
        self.hook = hook
        self.temperature = temperature
        self._agent_factory = agent_factory or self._default_swe_agent_factory

        # Try to import swe_agent early to fail fast if not available
        if agent_factory is None:
            try:
                import swe_agent  # noqa: F401
            except ImportError:
                raise SWEAgentNotAvailableError(
                    "swe-agent is not installed. Please install it or provide an agent_factory."
                )

    def _default_swe_agent_factory(self) -> object:
        """Factory for creating a real SWE-agent instance."""
        # This would create the actual SWE-agent in a real implementation
        # For now, this is a placeholder; the actual integration would depend on
        # swe-agent's public API
        try:
            from swe_agent import Agent
            return Agent(
                model=self.model_name,
                max_steps=self.max_steps,
                temperature=self.temperature,
            )
        except ImportError:
            raise SWEAgentNotAvailableError("swe-agent not installed")

    async def run_instance(self, instance: SWEbenchInstance) -> PatchResult:
        """
        Run SWE-agent on one instance, firing hooks at each step.

        Returns PatchResult with the generated patch and metadata.

        Flow:
        1. Setup episode_id (uuid4)
        2. hook.on_instance_start(instance_id, problem_statement, repo_name)
        3. Initialize SWE-agent environment for instance
        4. Loop max_steps:
           a. Build HookContext with current MetricsSnapshot
           b. hook.on_step_start(ctx, step, action)
           c. agent.step() → observation
           d. tracker.record_observation(observation)
           e. tracker.record_tool_call(tool_name, args) for each tool called
           f. hook.on_step_end(ctx_with_metrics, observation, tool_calls)
           g. If agent is done (patch ready), break
        5. Extract patch from agent
        6. hook.on_instance_end(instance_id, patch, {})
        7. Return PatchResult

        Args:
            instance: SWEbenchInstance to evaluate

        Returns:
            PatchResult with patch and metadata
        """
        episode_id = str(uuid.uuid4())
        tracker = MetricsTracker(instance.fail_to_pass)
        patch = ""
        error_message = None
        # Use local hook reference so failures can disable it without mutating self.hook
        hook = self.hook

        try:
            # Call on_instance_start hook — isolated so hook failures don't abort evaluation
            if hook:
                try:
                    await hook.on_instance_start(
                        instance.instance_id,
                        instance.problem_statement,
                        instance.repo,
                    )
                except Exception as hook_exc:
                    logger.warning(
                        f"Hook on_instance_start failed for {instance.instance_id}: {hook_exc}. "
                        f"Continuing without hook."
                    )
                    hook = None

            # Initialize SWE-agent for this instance
            agent = self._agent_factory()

            # Main evaluation loop
            for step in range(self.max_steps):
                try:
                    # Build HookContext with current metrics
                    ctx = self._build_hook_context(
                        instance, episode_id, step, tracker
                    )

                    # Call on_step_start hook
                    if hook:
                        current_action = getattr(agent, 'last_action', 'unknown')
                        await hook.on_step_start(ctx, step_number=step, current_action=str(current_action))

                    # Execute one step of SWE-agent
                    observation = getattr(agent, 'step', lambda: "")()
                    tool_calls = getattr(agent, 'last_tool_calls', [])

                    # Record metrics from observation
                    tracker.record_observation(observation)

                    # Record tool calls (parse from agent state)
                    for tool_call in tool_calls:
                        # Simple parsing: tool_call may be dict or object
                        if isinstance(tool_call, dict):
                            tool_name = tool_call.get('tool_name', 'unknown')
                            args = tool_call.get('tool_input', {})
                        else:
                            tool_name = getattr(tool_call, 'tool_name', 'unknown')
                            args = getattr(tool_call, 'tool_input', {})
                        tracker.record_tool_call(tool_name, args)

                    # Call on_step_end hook
                    ctx_with_metrics = self._build_hook_context(
                        instance, episode_id, step, tracker
                    )
                    if hook:
                        await hook.on_step_end(
                            ctx_with_metrics,
                            observation,
                            [str(tc) for tc in tool_calls],
                        )

                    # Check if agent is done
                    is_done = getattr(agent, 'is_done', False)
                    if is_done:
                        break

                except Exception as e:
                    logger.error(f"Error in step {step}: {e}", exc_info=True)
                    tracker.record_observation(str(e))
                    # Continue to next step even if one fails
                    continue

            # Extract patch from agent
            patch = getattr(agent, 'patch', "")

            # Call on_instance_end hook
            if hook:
                await hook.on_instance_end(
                    instance.instance_id,
                    patch,
                    {},
                )

        except Exception as e:
            logger.error(f"Error in run_instance: {e}", exc_info=True)
            error_message = str(e)

        # Determine resolution grade (simplified)
        resolution = ResolutionGrade.NO
        if patch:
            # Would need to run tests to determine actual resolution
            # For now, assume any patch is at least partial
            resolution = ResolutionGrade.PARTIAL

        # Extract regime history and interventions from original hook reference
        regimes_observed = []
        interventions_applied = []
        if hasattr(self.hook, 'regime_history'):
            regimes_observed = list(self.hook.regime_history)
        if hasattr(self.hook, 'interventions'):
            interventions_applied = list(self.hook.interventions)

        # Determine mode based on original hook presence (not local which may be cleared)


        mode = "attractor" if self.hook else "baseline"

        return PatchResult(
            instance_id=instance.instance_id,
            patch=patch,
            mode=mode,
            resolution=resolution,
            steps_taken=self.max_steps,
            regimes_observed=regimes_observed,
            interventions_applied=interventions_applied,
            error=error_message,
        )

    def _build_hook_context(
        self,
        instance: SWEbenchInstance,
        episode_id: str,
        step: int,
        tracker: MetricsTracker,
    ) -> HookContext:
        """
        Build HookContext with real MetricsSnapshot (fixes dummy-object anti-pattern).

        Args:
            instance: The SWEbenchInstance being evaluated
            episode_id: Unique episode ID
            step: Current step number
            tracker: MetricsTracker with current metrics

        Returns:
            HookContext with real metrics and instance
        """
        metrics_snapshot = tracker.snapshot(step)
        return HookContext(
            instance_id=instance.instance_id,
            episode_id=episode_id,
            step_number=step,
            max_steps=self.max_steps,
            repo_name=instance.repo,
            metrics=metrics_snapshot,
            instance=instance,
        )
