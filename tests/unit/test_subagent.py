"""
Unit tests for AttractorSubAgent.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock
from swebench_af.parallel.subagent import AttractorSubAgent
from swebench_af.types import SWEbenchInstance, PatchResult, ResolutionGrade
from swebench_af.constants import PITCHFORK_MAX_STEPS_PER_BRANCH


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
def mock_wrapper():
    """Create a mock SWEAgentWrapper."""
    wrapper = MagicMock()
    wrapper.max_steps = 30
    return wrapper


def test_subagent_init_stores_semantic_hint(mock_wrapper):
    """Test AttractorSubAgent.__init__() stores semantic_hint."""
    hint = "Focus on parsing logic"
    subagent = AttractorSubAgent(
        wrapper=mock_wrapper,
        semantic_hint=hint,
        max_steps=15,
    )

    assert subagent.semantic_hint == hint
    assert subagent.wrapper is mock_wrapper
    assert subagent.max_steps == 15


def test_subagent_init_max_steps_from_constant(mock_wrapper):
    """Test AttractorSubAgent.__init__() sets max_steps correctly."""
    subagent = AttractorSubAgent(
        wrapper=mock_wrapper,
        semantic_hint="Some hint",
        max_steps=PITCHFORK_MAX_STEPS_PER_BRANCH,
    )

    assert subagent.max_steps == PITCHFORK_MAX_STEPS_PER_BRANCH


@pytest.mark.asyncio
async def test_subagent_run_augments_problem_statement(sample_instance, mock_wrapper):
    """Test run() augments instance problem_statement with hint before passing to wrapper."""
    hint = "Cluster A: Focus on parsing"
    mock_wrapper.run_instance = AsyncMock(
        return_value=PatchResult(
            instance_id=sample_instance.instance_id,
            patch="test patch",
            mode="attractor",
            steps_taken=5,
            error=None,
        )
    )

    subagent = AttractorSubAgent(
        wrapper=mock_wrapper,
        semantic_hint=hint,
        max_steps=15,
    )

    patch, metadata = await subagent.run(sample_instance)

    # Verify wrapper.run_instance was called
    assert mock_wrapper.run_instance.called

    # Get the modified instance passed to wrapper
    call_args = mock_wrapper.run_instance.call_args
    modified_instance = call_args[0][0]

    # Verify the problem_statement includes the hint
    assert hint in modified_instance.problem_statement
    assert "Original problem:" in modified_instance.problem_statement
    assert sample_instance.problem_statement in modified_instance.problem_statement


@pytest.mark.asyncio
async def test_subagent_run_wrapper_called_with_modified_instance(sample_instance, mock_wrapper):
    """Test run() wrapper called with modified instance, not original."""
    original_problem = sample_instance.problem_statement
    hint = "Cluster A: Focus on parsing"

    mock_wrapper.run_instance = AsyncMock(
        return_value=PatchResult(
            instance_id=sample_instance.instance_id,
            patch="test patch",
            mode="attractor",
            steps_taken=5,
            error=None,
        )
    )

    subagent = AttractorSubAgent(
        wrapper=mock_wrapper,
        semantic_hint=hint,
        max_steps=15,
    )

    await subagent.run(sample_instance)

    # Verify wrapper was called
    assert mock_wrapper.run_instance.called

    # Get the instance passed
    call_args = mock_wrapper.run_instance.call_args
    passed_instance = call_args[0][0]

    # Verify it's different from the original
    assert passed_instance.problem_statement != original_problem
    assert passed_instance.instance_id == sample_instance.instance_id


@pytest.mark.asyncio
async def test_subagent_run_wrapper_max_steps_overridden(sample_instance, mock_wrapper):
    """Test run() wrapper.max_steps temporarily overridden to self.max_steps."""
    original_max_steps = mock_wrapper.max_steps
    subagent_max_steps = 15

    mock_wrapper.run_instance = AsyncMock(
        return_value=PatchResult(
            instance_id=sample_instance.instance_id,
            patch="test patch",
            mode="attractor",
            steps_taken=5,
            error=None,
        )
    )

    subagent = AttractorSubAgent(
        wrapper=mock_wrapper,
        semantic_hint="test hint",
        max_steps=subagent_max_steps,
    )

    await subagent.run(sample_instance)

    # Verify max_steps was set during the call
    # (after the call, it should be restored, so we check the restore logic)
    assert mock_wrapper.max_steps == original_max_steps


@pytest.mark.asyncio
async def test_subagent_run_returns_tuple(sample_instance, mock_wrapper):
    """Test run() returns (patch, metadata) tuple."""
    patch_content = "test patch content"
    mock_wrapper.run_instance = AsyncMock(
        return_value=PatchResult(
            instance_id=sample_instance.instance_id,
            patch=patch_content,
            mode="attractor",
            steps_taken=5,
            error=None,
        )
    )

    subagent = AttractorSubAgent(
        wrapper=mock_wrapper,
        semantic_hint="test hint",
        max_steps=15,
    )

    result = await subagent.run(sample_instance)

    # Verify return type is tuple
    assert isinstance(result, tuple)
    assert len(result) == 2

    patch, metadata = result
    assert patch == patch_content
    assert isinstance(metadata, dict)
    assert "hint" in metadata
    assert "steps_taken" in metadata


@pytest.mark.asyncio
async def test_subagent_run_error_handling(sample_instance, mock_wrapper):
    """Test run() returns ("", {"error": "...", "branch_hint": ...}) on wrapper error."""
    error_msg = "Agent failed"
    mock_wrapper.run_instance = AsyncMock(side_effect=RuntimeError(error_msg))

    hint = "Cluster A: Focus"
    subagent = AttractorSubAgent(
        wrapper=mock_wrapper,
        semantic_hint=hint,
        max_steps=15,
    )

    patch, metadata = await subagent.run(sample_instance)

    # Verify error handling
    assert patch == ""
    assert "error" in metadata
    assert error_msg in metadata["error"]
    assert metadata["hint"] == hint


@pytest.mark.asyncio
async def test_subagent_run_restores_max_steps_on_success(sample_instance, mock_wrapper):
    """Test run() restores original wrapper.max_steps after run, even on success."""
    original_max_steps = 30
    mock_wrapper.max_steps = original_max_steps

    # Track what max_steps is during the wrapper call
    captured_max_steps = []

    async def capture_max_steps(instance):
        captured_max_steps.append(mock_wrapper.max_steps)
        return PatchResult(
            instance_id=sample_instance.instance_id,
            patch="test patch",
            mode="attractor",
            steps_taken=5,
            error=None,
        )

    mock_wrapper.run_instance = capture_max_steps

    subagent = AttractorSubAgent(
        wrapper=mock_wrapper,
        semantic_hint="test hint",
        max_steps=15,
    )

    await subagent.run(sample_instance)

    # Verify max_steps was changed during call and restored after
    assert captured_max_steps[0] == 15  # Was overridden during call
    assert mock_wrapper.max_steps == original_max_steps  # Restored after


@pytest.mark.asyncio
async def test_subagent_run_restores_max_steps_on_error(sample_instance, mock_wrapper):
    """Test run() restores original wrapper.max_steps after run, even on error."""
    original_max_steps = 30
    mock_wrapper.max_steps = original_max_steps

    mock_wrapper.run_instance = AsyncMock(side_effect=RuntimeError("Test error"))

    subagent = AttractorSubAgent(
        wrapper=mock_wrapper,
        semantic_hint="test hint",
        max_steps=15,
    )

    await subagent.run(sample_instance)

    # Verify max_steps was restored even after error
    assert mock_wrapper.max_steps == original_max_steps
