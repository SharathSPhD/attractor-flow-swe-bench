"""Unit tests for types module."""

import pytest
from swebench_af.types import (
    Regime,
    PolicyAction,
    ResolutionGrade,
    SWEbenchInstance,
    EvaluationResults,
    ScoreResult,
    PatchResult,
    MetricsSnapshot,
    AgentState,
)


class TestRegimeEnum:
    """Test Regime enum."""

    def test_regime_values(self):
        """Test all regime values exist."""
        assert Regime.STUCK.value == "STUCK"
        assert Regime.DIVERGING.value == "DIVERGING"
        assert Regime.CONVERGING.value == "CONVERGING"
        assert Regime.OSCILLATING.value == "OSCILLATING"
        assert Regime.EXPLORING.value == "EXPLORING"
        assert Regime.PLATEAU.value == "PLATEAU"
        assert Regime.CYCLING.value == "CYCLING"

    def test_regime_is_str_enum(self):
        """Test Regime is a string enum."""
        assert isinstance(Regime.STUCK, str)
        assert Regime.STUCK == "STUCK"


class TestPolicyActionEnum:
    """Test PolicyAction enum."""

    def test_policy_action_values(self):
        """Test all policy action values exist."""
        assert PolicyAction.INJECT_PERTURBATION.value == "INJECT_PERTURBATION"
        assert PolicyAction.RESTORE_CHECKPOINT.value == "RESTORE_CHECKPOINT"
        assert PolicyAction.CHECKPOINT.value == "CHECKPOINT"
        assert PolicyAction.SPAWN_PARALLEL.value == "SPAWN_PARALLEL"
        assert PolicyAction.CONTINUE.value == "CONTINUE"
        assert PolicyAction.REDUCE_TEMPERATURE.value == "REDUCE_TEMPERATURE"
        assert PolicyAction.NUDGE.value == "NUDGE"

    def test_policy_action_is_str_enum(self):
        """Test PolicyAction is a string enum."""
        assert isinstance(PolicyAction.CONTINUE, str)
        assert PolicyAction.CONTINUE == "CONTINUE"


class TestSWEbenchInstance:
    """Test SWEbenchInstance dataclass."""

    def test_create_instance(self):
        """Test creating a SWEbenchInstance."""
        instance = SWEbenchInstance(
            instance_id="test-1",
            repo="django/django",
            base_commit="abc123",
            problem_statement="Fix the bug",
            hints_text="Look here",
            fail_to_pass=["test1.py::test_a", "test1.py::test_b"],
            pass_to_pass=["test2.py::test_c"],
            environment_setup_commit="def456",
            version="1.0",
            difficulty="easy",
        )

        assert instance.instance_id == "test-1"
        assert instance.repo == "django/django"
        assert instance.difficulty == "easy"
        assert len(instance.fail_to_pass) == 2
        assert len(instance.pass_to_pass) == 1

    def test_instance_without_difficulty(self):
        """Test creating instance without difficulty."""
        instance = SWEbenchInstance(
            instance_id="test-2",
            repo="numpy/numpy",
            base_commit="xyz789",
            problem_statement="Issue",
            hints_text="",
            fail_to_pass=[],
            pass_to_pass=[],
            environment_setup_commit="",
            version="2.0",
        )

        assert instance.difficulty is None


class TestEvaluationResults:
    """Test EvaluationResults dataclass."""

    def test_resolved_property_full(self):
        """Test resolved property when grade is FULL."""
        results = EvaluationResults(
            fail_to_pass_passed=["test1", "test2"],
            fail_to_pass_failed=[],
            pass_to_pass_passed=["test3"],
            pass_to_pass_regressed=[],
            grade=ResolutionGrade.FULL,
        )

        assert results.resolved is True
        assert results.fail_to_pass_count == 2

    def test_resolved_property_partial(self):
        """Test resolved property when grade is PARTIAL."""
        results = EvaluationResults(
            fail_to_pass_passed=["test1"],
            fail_to_pass_failed=["test2"],
            pass_to_pass_passed=["test3"],
            pass_to_pass_regressed=[],
            grade=ResolutionGrade.PARTIAL,
        )

        assert results.resolved is False
        assert results.fail_to_pass_count == 1

    def test_resolved_property_no(self):
        """Test resolved property when grade is NO."""
        results = EvaluationResults(
            fail_to_pass_passed=[],
            fail_to_pass_failed=["test1", "test2"],
            pass_to_pass_passed=[],
            pass_to_pass_regressed=["test3"],
            grade=ResolutionGrade.NO,
        )

        assert results.resolved is False
        assert results.fail_to_pass_count == 0

    def test_fail_to_pass_count_property(self):
        """Test fail_to_pass_count property."""
        results = EvaluationResults(
            fail_to_pass_passed=["a", "b", "c"],
            fail_to_pass_failed=["d"],
            pass_to_pass_passed=[],
            pass_to_pass_regressed=[],
            grade=ResolutionGrade.PARTIAL,
        )

        assert results.fail_to_pass_count == 3


class TestScoreResult:
    """Test ScoreResult dataclass."""

    def test_passed_all_property_true(self):
        """Test passed_all property when all tests pass."""
        score = ScoreResult(
            fail_to_pass_count=5,
            fail_to_pass_total=5,
            pass_to_pass_regressed=0,
            patch_applied=True,
        )

        assert score.passed_all is True

    def test_passed_all_property_false_incomplete(self):
        """Test passed_all when fail_to_pass not complete."""
        score = ScoreResult(
            fail_to_pass_count=3,
            fail_to_pass_total=5,
            pass_to_pass_regressed=0,
            patch_applied=True,
        )

        assert score.passed_all is False

    def test_passed_all_property_false_regressed(self):
        """Test passed_all when pass_to_pass regressed."""
        score = ScoreResult(
            fail_to_pass_count=5,
            fail_to_pass_total=5,
            pass_to_pass_regressed=1,
            patch_applied=True,
        )

        assert score.passed_all is False

    def test_passed_all_property_false_not_applied(self):
        """Test passed_all when patch not applied."""
        score = ScoreResult(
            fail_to_pass_count=5,
            fail_to_pass_total=5,
            pass_to_pass_regressed=0,
            patch_applied=False,
        )

        assert score.passed_all is False

    def test_score_result_with_error(self):
        """Test ScoreResult with error message."""
        score = ScoreResult(
            fail_to_pass_count=0,
            fail_to_pass_total=5,
            pass_to_pass_regressed=0,
            patch_applied=False,
            error="Patch failed to apply",
        )

        assert score.error == "Patch failed to apply"


class TestPatchResult:
    """Test PatchResult dataclass."""

    def test_patch_result_defaults(self):
        """Test PatchResult with default values."""
        patch = PatchResult(
            instance_id="test-1",
            patch="--- a/file.py\n+++ b/file.py",
            mode="baseline",
        )

        assert patch.instance_id == "test-1"
        assert patch.resolution == ResolutionGrade.NO
        assert patch.steps_taken == 0
        assert patch.parallel_branches == 0
        assert patch.regimes_observed == []
        assert patch.interventions_applied == []
        assert patch.error is None

    def test_patch_result_full(self):
        """Test PatchResult with all fields."""
        patch = PatchResult(
            instance_id="test-2",
            patch="--- a/file.py\n+++ b/file.py",
            mode="attractor",
            resolution=ResolutionGrade.FULL,
            steps_taken=15,
            parallel_branches=2,
            regimes_observed=["EXPLORING", "CONVERGING"],
            interventions_applied=["CHECKPOINT", "NUDGE"],
            error=None,
        )

        assert patch.resolution == ResolutionGrade.FULL
        assert patch.steps_taken == 15
        assert patch.parallel_branches == 2
        assert len(patch.regimes_observed) == 2
        assert len(patch.interventions_applied) == 2


class TestMetricsSnapshot:
    """Test MetricsSnapshot dataclass."""

    def test_metrics_snapshot(self):
        """Test creating a MetricsSnapshot."""
        snapshot = MetricsSnapshot(
            step=5,
            tool_call_count=10,
            edited_files=["file1.py", "file2.py"],
            fail_to_pass_passing=["test1"],
            fail_to_pass_total=3,
            last_error=None,
            last_action_summary="Applied patch to file1.py",
        )

        assert snapshot.step == 5
        assert snapshot.tool_call_count == 10
        assert len(snapshot.edited_files) == 2
        assert len(snapshot.fail_to_pass_passing) == 1
        assert snapshot.fail_to_pass_total == 3

    def test_metrics_snapshot_with_error(self):
        """Test MetricsSnapshot with error."""
        snapshot = MetricsSnapshot(
            step=1,
            tool_call_count=1,
            edited_files=[],
            fail_to_pass_passing=[],
            fail_to_pass_total=2,
            last_error="ImportError: module not found",
        )

        assert snapshot.last_error == "ImportError: module not found"


class TestAgentState:
    """Test AgentState dataclass."""

    def test_agent_state_defaults(self):
        """Test AgentState with default values."""
        state = AgentState(
            instance_id="test-1",
            episode_id="episode-uuid-123",
        )

        assert state.instance_id == "test-1"
        assert state.episode_id == "episode-uuid-123"
        assert state.step == 0
        assert state.max_steps == 30
        assert state.checkpoint_step is None
        assert state.checkpoint_context is None
        assert state.consecutive_stuck_steps == 0
        assert state.temperature == 1.0
        assert state.metrics is None

    def test_remaining_steps_property(self):
        """Test remaining_steps property."""
        state = AgentState(
            instance_id="test-1",
            episode_id="episode-123",
            step=10,
            max_steps=30,
        )

        assert state.remaining_steps == 20

    def test_remaining_steps_zero(self):
        """Test remaining_steps when at max."""
        state = AgentState(
            instance_id="test-1",
            episode_id="episode-123",
            step=30,
            max_steps=30,
        )

        assert state.remaining_steps == 0

    def test_agent_state_with_checkpoint(self):
        """Test AgentState with checkpoint information."""
        state = AgentState(
            instance_id="test-1",
            episode_id="episode-123",
            step=15,
            checkpoint_step=10,
            checkpoint_context=["message1", "message2"],
            consecutive_stuck_steps=2,
            temperature=0.8,
        )

        assert state.checkpoint_step == 10
        assert state.checkpoint_context == ["message1", "message2"]
        assert state.consecutive_stuck_steps == 2
        assert state.temperature == 0.8
        assert state.remaining_steps == 15


class TestResolutionGrade:
    """Test ResolutionGrade enum."""

    def test_all_grades_exist(self):
        """Test all resolution grades exist."""
        assert ResolutionGrade.FULL.value == "FULL"
        assert ResolutionGrade.PARTIAL.value == "PARTIAL"
        assert ResolutionGrade.NO.value == "NO"
        assert ResolutionGrade.ERROR.value == "ERROR"
