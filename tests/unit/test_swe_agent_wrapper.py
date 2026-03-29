"""
Unit tests for SWEAgentWrapper.
"""

import pytest
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch
from swebench_af.agent.swe_agent_wrapper import SWEAgentWrapper, SWEAgentNotAvailableError
from swebench_af.agent.agent_hook import AgentHook, HookContext
from swebench_af.types import SWEbenchInstance, PatchResult, ResolutionGrade


@pytest.fixture
def sample_instance():
    """Create a sample SWEbenchInstance."""
    return SWEbenchInstance(
        instance_id="test_issue_001",
        repo="test/repo",
        base_commit="abc123",
        problem_statement="Fix the parsing bug",
        hints_text="Check parsing.py",
        fail_to_pass=["test_parsing.py::test_datetime"],
        pass_to_pass=["test_core.py::test_basic"],
        environment_setup_commit="def456",
        version="1.0.0",
    )


@pytest.fixture
def mock_agent_factory():
    """Create a mock agent factory."""
    def factory():
        agent = MagicMock()
        agent.step = MagicMock(return_value="Test output")
        agent.is_done = False
        agent.last_tool_calls = []
        agent.patch = "--- file.py\n+++ file.py\n@@ -1,1 +1,2 @@\n+fixed line"
        return agent
    return factory


@pytest.fixture
def mock_hook():
    """Create a mock AgentHook."""
    hook = AsyncMock(spec=AgentHook)
    return hook


def test_init_without_swe_agent():
    """Test that init raises error when swe-agent not installed and no factory provided."""
    with patch.dict("sys.modules", {"swe_agent": None}):
        with pytest.raises(SWEAgentNotAvailableError):
            SWEAgentWrapper()


def test_init_with_agent_factory(mock_agent_factory):
    """Test initialization with agent_factory provided."""
    wrapper = SWEAgentWrapper(agent_factory=mock_agent_factory)
    assert wrapper.model_name == "claude-sonnet-4-6"
    assert wrapper.max_steps == 30
    assert wrapper.temperature == 1.0
    assert wrapper._agent_factory is mock_agent_factory


def test_init_with_custom_params(mock_agent_factory):
    """Test initialization with custom parameters."""
    wrapper = SWEAgentWrapper(
        model_name="claude-opus",
        max_steps=50,
        temperature=0.5,
        agent_factory=mock_agent_factory,
    )
    assert wrapper.model_name == "claude-opus"
    assert wrapper.max_steps == 50
    assert wrapper.temperature == 0.5


@pytest.mark.asyncio
async def test_run_instance_basic(sample_instance, mock_agent_factory, mock_hook):
    """Test basic run_instance execution."""
    wrapper = SWEAgentWrapper(agent_factory=mock_agent_factory, hook=mock_hook)
    result = await wrapper.run_instance(sample_instance)

    # Verify result structure
    assert isinstance(result, PatchResult)
    assert result.instance_id == sample_instance.instance_id
    assert result.mode == "attractor"
    assert result.steps_taken == 30

    # Verify hook calls
    mock_hook.on_instance_start.assert_called_once()
    mock_hook.on_instance_end.assert_called_once()


@pytest.mark.asyncio
async def test_run_instance_hook_callbacks(sample_instance, mock_agent_factory, mock_hook):
    """Test that hooks are called at appropriate times."""
    wrapper = SWEAgentWrapper(agent_factory=mock_agent_factory, hook=mock_hook)
    result = await wrapper.run_instance(sample_instance)

    # Check on_instance_start called with correct args
    mock_hook.on_instance_start.assert_called_once_with(
        sample_instance.instance_id,
        sample_instance.problem_statement,
        sample_instance.repo,
    )

    # Check on_instance_end called
    assert mock_hook.on_instance_end.called
    call_args = mock_hook.on_instance_end.call_args
    assert call_args[0][0] == sample_instance.instance_id  # instance_id


@pytest.mark.asyncio
async def test_run_instance_without_hook(sample_instance, mock_agent_factory):
    """Test run_instance without a hook."""
    wrapper = SWEAgentWrapper(agent_factory=mock_agent_factory, hook=None)
    result = await wrapper.run_instance(sample_instance)

    assert isinstance(result, PatchResult)
    assert result.instance_id == sample_instance.instance_id


@pytest.mark.asyncio
async def test_run_instance_with_patch(sample_instance, mock_agent_factory):
    """Test run_instance returns patch from agent."""
    wrapper = SWEAgentWrapper(agent_factory=mock_agent_factory)
    result = await wrapper.run_instance(sample_instance)

    assert result.patch == "--- file.py\n+++ file.py\n@@ -1,1 +1,2 @@\n+fixed line"
    assert result.resolution == ResolutionGrade.PARTIAL


@pytest.mark.asyncio
async def test_run_instance_with_error(sample_instance):
    """Test run_instance handling of errors."""
    def error_factory():
        raise RuntimeError("Agent initialization failed")

    wrapper = SWEAgentWrapper(agent_factory=error_factory)
    result = await wrapper.run_instance(sample_instance)

    assert result.error is not None
    assert result.patch == ""


def test_build_hook_context(sample_instance, mock_agent_factory):
    """Test building HookContext with real metrics and instance."""
    wrapper = SWEAgentWrapper(agent_factory=mock_agent_factory)
    from swebench_af.agent.metrics_tracker import MetricsTracker

    tracker = MetricsTracker(sample_instance.fail_to_pass)
    tracker.record_tool_call("str_replace", {"file_name": "test.py"})

    ctx = wrapper._build_hook_context(sample_instance, "episode123", 5, tracker)

    # Check context has real metrics and instance
    assert ctx.metrics is not None
    assert ctx.instance is not None
    assert ctx.metrics.step == 5
    assert ctx.metrics.tool_call_count == 1
    assert ctx.instance.instance_id == sample_instance.instance_id
    assert ctx.instance.problem_statement == sample_instance.problem_statement


@pytest.mark.asyncio
async def test_run_instance_step_callbacks(sample_instance, mock_agent_factory, mock_hook):
    """Test that step-level callbacks are invoked."""
    wrapper = SWEAgentWrapper(agent_factory=mock_agent_factory, hook=mock_hook, max_steps=2)
    result = await wrapper.run_instance(sample_instance)

    # Should have called on_step_start and on_step_end for each step
    assert mock_hook.on_step_start.call_count >= 1
    assert mock_hook.on_step_end.call_count >= 1


@pytest.mark.asyncio
async def test_run_instance_metrics_in_context(sample_instance, mock_agent_factory, mock_hook):
    """Test that HookContext contains real metrics and instance."""
    wrapper = SWEAgentWrapper(agent_factory=mock_agent_factory, hook=mock_hook, max_steps=1)
    result = await wrapper.run_instance(sample_instance)

    # Get the first on_step_end call
    if mock_hook.on_step_end.called:
        call_args = mock_hook.on_step_end.call_args
        ctx = call_args[0][0]  # First positional arg is HookContext

        # Verify context has real metrics and instance
        assert ctx.metrics is not None
        assert ctx.instance is not None
        assert isinstance(ctx.metrics.step, int)
        assert ctx.instance.instance_id == sample_instance.instance_id
