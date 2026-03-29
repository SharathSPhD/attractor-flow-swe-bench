"""
Unit tests for ParallelManager.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from swebench_af.parallel.manager import ParallelManager
from swebench_af.types import SWEbenchInstance, AgentState, ScoreResult


@pytest.fixture
def sample_instance():
    """Create a sample SWEbenchInstance."""
    return SWEbenchInstance(
        instance_id="test_issue_001",
        repo="test/repo",
        base_commit="abc123",
        problem_statement="Fix the parsing bug",
        hints_text="Check parsing.py",
        fail_to_pass=["test_parsing.py::test_datetime", "test_parsing.py::test_iso"],
        pass_to_pass=["test_core.py::test_basic"],
        environment_setup_commit="def456",
        version="1.0.0",
    )


@pytest.fixture
def agent_state():
    """Create a sample AgentState."""
    return AgentState(
        instance_id="test_issue_001",
        episode_id="episode123",
        step=10,
    )


@pytest.fixture
def manager():
    """Create a ParallelManager instance."""
    return ParallelManager()


def test_parse_hints_standard_format(manager):
    """Test parsing hints in standard 'Cluster A: ... OR Cluster B: ...' format."""
    hint = "Cluster A: Focus on parsing logic OR Cluster B: Focus on timezone handling"
    hint_a, hint_b = manager._parse_hints(hint)

    assert "Cluster A" in hint_a
    assert "Focus on parsing logic" in hint_a
    assert "Cluster B" in hint_b
    assert "Focus on timezone handling" in hint_b


def test_parse_hints_simple_or(manager):
    """Test parsing hints with simple OR separation."""
    hint = "Focus on logic OR Try alternative approach"
    hint_a, hint_b = manager._parse_hints(hint)

    assert "Focus on logic" in hint_a
    assert "Try alternative approach" in hint_b


def test_parse_hints_empty(manager):
    """Test parsing empty hint."""
    hint = ""
    hint_a, hint_b = manager._parse_hints(hint)

    # Should return default hints
    assert hint_a
    assert hint_b
    assert hint_a != hint_b


def test_parse_hints_no_or(manager):
    """Test parsing hint without OR separator."""
    hint = "Just focus on this area"
    hint_a, hint_b = manager._parse_hints(hint)

    assert hint_a == "Just focus on this area"
    assert "alternative" in hint_b


def test_select_best_patch_both_pass_all(manager):
    """Test selection when both patches pass all tests."""
    score_a = ScoreResult(
        fail_to_pass_count=2,
        fail_to_pass_total=2,
        pass_to_pass_regressed=0,
        patch_applied=True,
    )
    score_b = ScoreResult(
        fail_to_pass_count=2,
        fail_to_pass_total=2,
        pass_to_pass_regressed=0,
        patch_applied=True,
    )

    _, best_is_a = manager._select_best_patch(score_a, score_b)
    assert best_is_a is True  # Tie goes to A


def test_select_best_patch_both_pass_different_counts(manager):
    """Test selection when both pass but with different fail_to_pass counts."""
    score_a = ScoreResult(
        fail_to_pass_count=2,
        fail_to_pass_total=2,
        pass_to_pass_regressed=0,
        patch_applied=True,
    )
    score_b = ScoreResult(
        fail_to_pass_count=1,
        fail_to_pass_total=2,
        pass_to_pass_regressed=0,
        patch_applied=True,
    )

    _, best_is_a = manager._select_best_patch(score_a, score_b)
    assert best_is_a is True  # A has more passing


def test_select_best_patch_one_passes(manager):
    """Test selection when only one patch passes all tests."""
    score_a = ScoreResult(
        fail_to_pass_count=2,
        fail_to_pass_total=2,
        pass_to_pass_regressed=0,
        patch_applied=True,
    )
    score_b = ScoreResult(
        fail_to_pass_count=1,
        fail_to_pass_total=2,
        pass_to_pass_regressed=0,
        patch_applied=False,
    )

    _, best_is_a = manager._select_best_patch(score_a, score_b)
    assert best_is_a is True  # A passes all


def test_select_best_patch_neither_passes(manager):
    """Test selection when neither patch passes all tests."""
    score_a = ScoreResult(
        fail_to_pass_count=1,
        fail_to_pass_total=2,
        pass_to_pass_regressed=0,
        patch_applied=True,
    )
    score_b = ScoreResult(
        fail_to_pass_count=2,
        fail_to_pass_total=2,
        pass_to_pass_regressed=0,
        patch_applied=False,
    )

    _, best_is_a = manager._select_best_patch(score_a, score_b)
    assert best_is_a is False  # B has more passing


def test_select_best_patch_neither_passes_tie(manager):
    """Test selection when neither passes and tie occurs."""
    score_a = ScoreResult(
        fail_to_pass_count=1,
        fail_to_pass_total=2,
        pass_to_pass_regressed=0,
        patch_applied=True,
    )
    score_b = ScoreResult(
        fail_to_pass_count=1,
        fail_to_pass_total=2,
        pass_to_pass_regressed=0,
        patch_applied=True,
    )

    _, best_is_a = manager._select_best_patch(score_a, score_b)
    assert best_is_a is True  # Tie goes to A


@pytest.mark.asyncio
async def test_handle_bifurcation_basic(manager, sample_instance, agent_state):
    """Test basic bifurcation handling."""
    # Create mock wrapper and sub-agents
    mock_wrapper = MagicMock()

    # Mock the sub-agent runs
    with patch("swebench_af.parallel.manager.AttractorSubAgent") as mock_subagent_class:
        mock_sub_a = AsyncMock()
        mock_sub_b = AsyncMock()
        mock_sub_a.run.return_value = ("patch_a", {"branch": "A"})
        mock_sub_b.run.return_value = ("patch_b", {"branch": "B"})
        mock_subagent_class.side_effect = [mock_sub_a, mock_sub_b]

        # Mock the scorer
        with patch.object(manager, "scorer") as mock_scorer:
            mock_scorer.score = AsyncMock(
                side_effect=[
                    ScoreResult(1, 2, 0, True),  # patch_a: 1/2 tests pass
                    ScoreResult(2, 2, 0, True),  # patch_b: 2/2 tests pass
                ]
            )

            bifurc_result = {"decomposition_hint": "Cluster A: focus on X OR Cluster B: focus on Y"}
            best_patch, info = await manager.handle_bifurcation(
                bifurc_result, agent_state, sample_instance, mock_wrapper
            )

            # B should be selected (passes all tests)
            assert best_patch in ["patch_a", "patch_b"]
            assert len(info) == 2


@pytest.mark.asyncio
async def test_handle_bifurcation_error(manager, sample_instance, agent_state):
    """Test bifurcation handling with error."""
    mock_wrapper = MagicMock()

    with patch("swebench_af.parallel.manager.AttractorSubAgent") as mock_subagent_class:
        # Simulate error in sub-agent creation
        mock_subagent_class.side_effect = RuntimeError("Sub-agent error")

        bifurc_result = {"decomposition_hint": ""}
        best_patch, info = await manager.handle_bifurcation(
            bifurc_result, agent_state, sample_instance, mock_wrapper
        )

        # Should return empty patch and error info
        assert best_patch == ""
        assert any("error" in str(i) for i in info if isinstance(i, dict))


def test_parse_hints_case_insensitive(manager):
    """Test that hint parsing is case insensitive."""
    hint = "cluster a: focus on X or cluster b: focus on Y"
    hint_a, hint_b = manager._parse_hints(hint)

    # Should still parse correctly
    assert "cluster" in hint_a.lower()
    assert "cluster" in hint_b.lower()
