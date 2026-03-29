"""
Concrete AgentHook implementation integrating AttractorFlow into SWE-agent loop.
"""

import logging
from typing import Optional, List

from swebench_af.agent.agent_hook import AgentHook, HookContext
from swebench_af.agent.state_formatter import StateTextFormatter
from swebench_af.attractor.client import AttractorFlowClient
from swebench_af.attractor.session_manager import AttractorFlowSessionManager
from swebench_af.attractor.regime_policy import RegimePolicy
from swebench_af.constants import (
    REGIME_CHECK_EVERY_N_STEPS,
    BIFURCATION_CHECK_EVERY_N_STEPS,
)
from swebench_af.types import AgentState, PolicyAction

logger = logging.getLogger(__name__)


class AttractorFlowHook(AgentHook):
    """
    Concrete AgentHook that integrates AttractorFlow into SWE-agent loop.

    Cadence:
    - on_instance_start: setup session namespace, record initial state with goal
    - on_step_end (every step): call record_state
    - on_step_end (every 3 steps): call get_regime + get_lyapunov → apply RegimePolicy
    - on_step_end (every 10 steps): call detect_bifurcation → check PITCHFORK
    - on_instance_end: cleanup session, log regime trajectory
    """

    def __init__(self, af_client: AttractorFlowClient):
        self.af = af_client
        self.policy = RegimePolicy()
        self.formatter = StateTextFormatter()
        self._regime_history: List[str] = []
        self._interventions: List[str] = []
        self._current_session_id: Optional[str] = None
        self._last_policy_action: Optional[PolicyAction] = None
        self._repo_name: Optional[str] = None
        self._on_step_end_count: int = 0
        self._regime_check_steps: List[int] = []
        self._bifurcation_check_steps: List[int] = []

    async def on_instance_start(
        self, instance_id: str, problem_statement: str, repo_name: str
    ) -> None:
        """Setup session namespace, record goal."""
        try:
            # Store repo_name for use in on_step_end
            self._repo_name = repo_name

            # Setup session with unique ID
            episode_id = f"{repo_name}_{instance_id}".replace("/", "_")[:30]
            self._current_session_id = AttractorFlowSessionManager.setup_for_instance(
                instance_id, episode_id
            )

            logger.debug(f"AttractorFlow session started: {self._current_session_id}")

            # Record initial state with goal
            goal_text = self.formatter.make_goal_text(
                type("Instance", (), {"problem_statement": problem_statement})()
            )
            initial_state = f"Instance: {instance_id}\nRepo: {repo_name}\n\n{goal_text}"

            await self.af.record_state(initial_state, goal_text)
            logger.debug("Initial state recorded with AttractorFlow")

        except Exception as e:
            logger.error(f"Error in on_instance_start: {e}", exc_info=True)
            raise

    async def on_step_start(self, ctx: HookContext, step_number: int, current_action: str) -> None:
        """No-op for now."""
        pass

    async def on_step_end(
        self, ctx: HookContext, observation: str, tool_calls: List[str]
    ) -> None:
        """
        Record state every step.
        Check regime every 3 steps.
        Check bifurcation every 10 steps.
        Apply policy when appropriate.
        """
        try:
            # Track on_step_end call count
            self._on_step_end_count += 1

            # Use real metrics and instance from HookContext (fixes dummy-object anti-pattern)
            metrics_obj = ctx.metrics
            instance_obj = ctx.instance

            # If metrics/instance not available, fall back to minimal defaults
            if metrics_obj is None:
                from swebench_af.types import MetricsSnapshot
                metrics_obj = MetricsSnapshot(
                    step=ctx.step_number,
                    tool_call_count=len(tool_calls),
                    edited_files=[],
                    fail_to_pass_passing=[],
                    fail_to_pass_total=0,
                    last_error=None,
                    last_action_summary=observation[:200] if observation else None,
                )

            if instance_obj is None:
                from swebench_af.types import SWEbenchInstance
                instance_obj = SWEbenchInstance(
                    instance_id=ctx.instance_id,
                    repo=ctx.repo_name,
                    base_commit="",
                    problem_statement="Instance in progress",
                    hints_text="",
                    fail_to_pass=[],
                    pass_to_pass=[],
                    environment_setup_commit="",
                    version="",
                )

            # Record state every step
            state_text = self.formatter.format(ctx.step_number, observation, metrics_obj, instance_obj)
            await self.af.record_state(state_text, "")

            # Get regime every N steps
            if ctx.step_number % REGIME_CHECK_EVERY_N_STEPS == 0:
                self._regime_check_steps.append(ctx.step_number)
                regime_result = await self.af.get_regime()
                regime_name = regime_result.get("regime", "UNKNOWN")
                self._regime_history.append(regime_name)
                logger.debug(f"Step {ctx.step_number}: Regime = {regime_name}")

                # Check bifurcation every M steps
                bifurc_result = None
                if ctx.step_number % BIFURCATION_CHECK_EVERY_N_STEPS == 0:
                    self._bifurcation_check_steps.append(ctx.step_number)
                    bifurc_result = await self.af.detect_bifurcation()
                    bifurc_type = bifurc_result.get("bifurcation_type", "NONE")
                    logger.debug(f"Step {ctx.step_number}: Bifurcation check = {bifurc_type}")

                # Apply policy
                agent_state = AgentState(
                    instance_id=ctx.instance_id,
                    episode_id=ctx.episode_id,
                    step=ctx.step_number,
                )
                action = self.policy.apply(regime_result, agent_state, bifurc_result)
                self._last_policy_action = action

                if action != PolicyAction.CONTINUE:
                    self._interventions.append(f"step_{ctx.step_number}:{action.value}")
                    logger.info(f"Step {ctx.step_number}: Policy action = {action.value}")

        except Exception as e:
            logger.error(f"Error in on_step_end: {e}", exc_info=True)
            # Don't raise—hook failures should not crash evaluation

    async def on_instance_end(
        self, instance_id: str, final_patch: str, test_results: dict
    ) -> None:
        """Cleanup session file, log final regime trajectory."""
        try:
            if self._current_session_id:
                AttractorFlowSessionManager.cleanup_session(self._current_session_id)
                logger.debug(f"AttractorFlow session cleaned up: {self._current_session_id}")

            # Log trajectory summary
            logger.info(
                f"Instance {instance_id} complete. "
                f"Regimes observed: {len(self._regime_history)}, "
                f"Interventions: {len(self._interventions)}"
            )

        except Exception as e:
            logger.error(f"Error in on_instance_end: {e}", exc_info=True)

    @property
    def regime_history(self) -> List[str]:
        """Return copy of regime history."""
        return self._regime_history.copy()

    @property
    def interventions(self) -> List[str]:
        """Return copy of interventions."""
        return self._interventions.copy()

    @property
    def on_step_end_count(self) -> int:
        """Return the number of times on_step_end was called."""
        return self._on_step_end_count

    @property
    def regime_check_steps(self) -> List[int]:
        """Return copy of steps at which get_regime was called."""
        return self._regime_check_steps.copy()

    @property
    def bifurcation_check_steps(self) -> List[int]:
        """Return copy of steps at which detect_bifurcation was called."""
        return self._bifurcation_check_steps.copy()

    def get_last_policy_action(self) -> Optional[PolicyAction]:
        """Return the last PolicyAction taken, or None."""
        return self._last_policy_action
