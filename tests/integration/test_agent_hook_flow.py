"""
Integration tests for the agent hook callback sequence.

Tests the full flow from SWE-agent wrapper through AttractorFlow hook callbacks.
"""

import pytest
from swebench_af.agent.swe_agent_wrapper import SWEAgentWrapper
from swebench_af.agent.agent_hook import HookContext
from swebench_af.attractor.hook_impl import AttractorFlowHook
from swebench_af.constants import (
    REGIME_CHECK_EVERY_N_STEPS,
    BIFURCATION_CHECK_EVERY_N_STEPS,
)
from swebench_af.types import (
    SWEbenchInstance,
    MetricsSnapshot,
    ResolutionGrade,
)
from tests.mocks.mock_attractor_client import MockAttractorFlowClient
from tests.mocks.mock_swe_agent import MockSWEAgent


@pytest.mark.asyncio
async def test_hook_callback_sequence():
    """
    Test that hook callbacks are called in the correct sequence.

    Creates:
    - MockAttractorFlowClient (preset responses)
    - AttractorFlowHook (concrete hook implementation)
    - SWEAgentWrapper with the hook
    - Runs one instance
    - Asserts callbacks were called with correct parameters
    """
    # Setup mock AF client
    af_client = MockAttractorFlowClient(
        regime_sequence=["EXPLORING", "CONVERGING", "CONVERGING"]
    )

    # Create hook
    hook = AttractorFlowHook(af_client)

    # Create wrapper with mock factory
    max_steps = 5
    def mock_agent_factory():
        return MockSWEAgent(max_steps=max_steps, should_succeed=True)

    wrapper = SWEAgentWrapper(
        model_name="claude-sonnet-4-6",
        max_steps=max_steps,
        hook=hook,
        agent_factory=mock_agent_factory,
    )

    # Create instance
    instance = SWEbenchInstance(
        instance_id="test-instance-001",
        repo="test/repo",
        base_commit="abc123",
        problem_statement="Fix the bug in module X",
        hints_text="Check the imports",
        fail_to_pass=["test_feature_1", "test_feature_2"],
        pass_to_pass=["test_existing"],
        environment_setup_commit="def456",
        version="1.0.0",
        difficulty="easy",
    )

    # Run instance
    result = await wrapper.run_instance(instance)

    # Assertions
    assert result.instance_id == instance.instance_id
    assert result.mode == "attractor"
    assert result.steps_taken == max_steps
    assert result.patch is not None
    assert len(af_client.calls) > 0

    # Fix 1: Verify on_instance_start was called by checking session ID
    assert hook._current_session_id is not None

    # Fix 2: Verify on_step_end was called for each step
    assert hook.on_step_end_count == max_steps

    # Check that record_state was called once per step + once at instance start
    record_state_calls = [c for c in af_client.calls if c[0] == "record_state"]
    assert len(record_state_calls) == max_steps + 1  # +1 for on_instance_start

    # Fix 3: Verify get_regime called at correct steps
    expected_regime_steps = [s for s in range(max_steps) if s % REGIME_CHECK_EVERY_N_STEPS == 0]
    assert hook.regime_check_steps == expected_regime_steps
    assert len(hook.regime_check_steps) > 0

    # Fix 4: Verify get_regime calls tracked in mock
    get_regime_calls = [c for c in af_client.calls if c[0] == "get_regime"]
    assert len(get_regime_calls) == len(expected_regime_steps)

    # Check that the hook has regime history (regimes observed every 3 steps)
    # With max_steps=5, regimes should be checked at steps 0 and 3
    assert len(hook.regime_history) > 0
    assert hook.regime_history[0] in ["EXPLORING", "CONVERGING"]

    # Fix 5: Verify detect_bifurcation called at correct steps (every 10 steps, so step 0)
    expected_bifurcation_steps = [s for s in range(max_steps) if s % BIFURCATION_CHECK_EVERY_N_STEPS == 0]
    assert hook.bifurcation_check_steps == expected_bifurcation_steps

    # Fix 6: Verify regimes_observed is populated
    assert result.regimes_observed == hook.regime_history
    assert len(result.regimes_observed) > 0


@pytest.mark.asyncio
async def test_hook_context_with_metrics():
    """
    Test that HookContext is properly populated with metrics.
    """
    af_client = MockAttractorFlowClient()
    hook = AttractorFlowHook(af_client)

    # Create a HookContext manually
    instance = SWEbenchInstance(
        instance_id="test-ctx-001",
        repo="test/repo",
        base_commit="abc123",
        problem_statement="Test problem",
        hints_text="",
        fail_to_pass=["test_1"],
        pass_to_pass=[],
        environment_setup_commit="def456",
        version="1.0.0",
        difficulty="medium",
    )

    metrics = MetricsSnapshot(
        step=3,
        tool_call_count=5,
        edited_files=["file1.py", "file2.py"],
        fail_to_pass_passing=["test_1"],
        fail_to_pass_total=2,
        last_error=None,
        last_action_summary="Applied str_replace",
    )

    ctx = HookContext(
        instance_id=instance.instance_id,
        episode_id="test-episode-001",
        step_number=3,
        max_steps=30,
        repo_name="test/repo",
        instance=instance,
        metrics=metrics,
    )

    # Verify context
    assert ctx.instance_id == instance.instance_id
    assert ctx.step_number == 3
    assert ctx.metrics.step == 3
    assert ctx.metrics.tool_call_count == 5
    assert len(ctx.metrics.edited_files) == 2


@pytest.mark.asyncio
async def test_baseline_mode_no_hook():
    """
    Test that baseline mode (no AttractorFlow hook) runs successfully.
    """
    # Create wrapper with no hook
    def mock_agent_factory():
        return MockSWEAgent(max_steps=3, should_succeed=True)

    wrapper = SWEAgentWrapper(
        model_name="claude-sonnet-4-6",
        max_steps=3,
        hook=None,
        agent_factory=mock_agent_factory,
    )

    instance = SWEbenchInstance(
        instance_id="baseline-001",
        repo="test/repo",
        base_commit="abc123",
        problem_statement="Fix something",
        hints_text="",
        fail_to_pass=["test_1"],
        pass_to_pass=[],
        environment_setup_commit="def456",
        version="1.0.0",
        difficulty="easy",
    )

    result = await wrapper.run_instance(instance)

    # Assertions
    assert result.instance_id == instance.instance_id
    assert result.patch is not None
    assert result.regimes_observed == []  # No AF hook, so no regimes


@pytest.mark.asyncio
async def test_attractor_mode_with_hook():
    """
    Test that attractor mode with hook properly populates regime data.
    """
    af_client = MockAttractorFlowClient(
        regime_sequence=["EXPLORING", "CONVERGING", "CONVERGING"]
    )
    hook = AttractorFlowHook(af_client)

    def mock_agent_factory():
        return MockSWEAgent(max_steps=6, should_succeed=True)

    wrapper = SWEAgentWrapper(
        model_name="claude-sonnet-4-6",
        max_steps=6,
        hook=hook,
        agent_factory=mock_agent_factory,
    )

    instance = SWEbenchInstance(
        instance_id="attractor-001",
        repo="test/repo",
        base_commit="abc123",
        problem_statement="Fix the parser",
        hints_text="",
        fail_to_pass=["test_parser_1", "test_parser_2"],
        pass_to_pass=["test_existing"],
        environment_setup_commit="def456",
        version="1.0.0",
        difficulty="hard",
    )

    result = await wrapper.run_instance(instance)

    # Assertions
    assert result.instance_id == instance.instance_id
    assert result.patch is not None
    # With max_steps=6, regimes should be checked at steps 0 and 3
    assert len(hook.regime_history) >= 2
    assert hook.regime_history[0] in ["EXPLORING", "CONVERGING"]


@pytest.mark.asyncio
async def test_error_handling_in_hook():
    """
    Test that errors in the hook are caught gracefully.
    """
    # Create a hook that might throw
    class FailingMockClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def record_state(self, state_text, goal_text=""):
            raise RuntimeError("AF service unavailable")

    af_client = FailingMockClient()
    hook = AttractorFlowHook(af_client)

    def mock_agent_factory():
        return MockSWEAgent(max_steps=2, should_succeed=True)

    wrapper = SWEAgentWrapper(
        model_name="claude-sonnet-4-6",
        max_steps=2,
        hook=hook,
        agent_factory=mock_agent_factory,
    )

    instance = SWEbenchInstance(
        instance_id="error-001",
        repo="test/repo",
        base_commit="abc123",
        problem_statement="Test error handling",
        hints_text="",
        fail_to_pass=["test_1"],
        pass_to_pass=[],
        environment_setup_commit="def456",
        version="1.0.0",
        difficulty="easy",
    )

    # Should not crash even if AF client fails
    result = await wrapper.run_instance(instance)

    # Might have an error, but shouldn't crash
    assert result.instance_id == instance.instance_id
    assert result.patch is not None
