"""
Integration tests for the Orchestrator.

Tests the top-level orchestration of baseline vs. attractor evaluations.
"""

import pytest
from swebench_af.orchestrator import Orchestrator
from swebench_af.types import SWEbenchInstance, ResolutionGrade
from tests.mocks.mock_swe_agent import MockSWEAgent


@pytest.mark.asyncio
async def test_orchestrator_baseline_mode():
    """
    Test orchestrator in baseline-only mode.
    """
    config = {
        "mode": "baseline",
        "max_steps": 5,
        "model": "claude-sonnet-4-6",
    }

    orchestrator = Orchestrator(config)

    instances = [
        SWEbenchInstance(
            instance_id="test-1",
            repo="test/repo",
            base_commit="abc",
            problem_statement="Fix 1",
            hints_text="",
            fail_to_pass=["test_1"],
            pass_to_pass=[],
            environment_setup_commit="def",
            version="1.0.0",
            difficulty="easy",
        ),
        SWEbenchInstance(
            instance_id="test-2",
            repo="test/repo",
            base_commit="abc",
            problem_statement="Fix 2",
            hints_text="",
            fail_to_pass=["test_2"],
            pass_to_pass=[],
            environment_setup_commit="def",
            version="1.0.0",
            difficulty="medium",
        ),
    ]

    # Monkey-patch SWEAgentWrapper to use mock
    from unittest.mock import AsyncMock, patch
    from swebench_af.types import PatchResult

    async def mock_run_instance(instance):
        return PatchResult(
            instance_id=instance.instance_id,
            patch="fake patch",
            mode="baseline",
            resolution=ResolutionGrade.FULL,
            steps_taken=3,
        )

    with patch(
        "swebench_af.orchestrator.SWEAgentWrapper.run_instance",
        new=mock_run_instance,
    ):
        result = await orchestrator.run_evaluation(instances)

    # Assertions
    assert "patches" in result
    assert len(result["patches"]) == 2
    assert all(p["mode"] == "baseline" for p in result["patches"])
    assert all(p["instance_id"] in ["test-1", "test-2"] for p in result["patches"])


@pytest.mark.asyncio
async def test_orchestrator_both_mode():
    """
    Test orchestrator in both-mode (baseline + attractor).
    """
    config = {
        "mode": "both",
        "max_steps": 5,
        "model": "claude-sonnet-4-6",
    }

    orchestrator = Orchestrator(config)

    instances = [
        SWEbenchInstance(
            instance_id="test-both",
            repo="test/repo",
            base_commit="abc",
            problem_statement="Fix",
            hints_text="",
            fail_to_pass=["test_1"],
            pass_to_pass=[],
            environment_setup_commit="def",
            version="1.0.0",
            difficulty="easy",
        ),
    ]

    # Monkey-patch
    from unittest.mock import patch
    from swebench_af.types import PatchResult

    baseline_result = PatchResult(
        instance_id="test-both",
        patch="baseline patch",
        mode="baseline",
        resolution=ResolutionGrade.PARTIAL,
        steps_taken=3,
    )

    attractor_result = PatchResult(
        instance_id="test-both",
        patch="attractor patch",
        mode="attractor",
        resolution=ResolutionGrade.FULL,
        steps_taken=5,
        regimes_observed=["EXPLORING", "CONVERGING"],
    )

    call_count = [0]

    async def mock_run_single(self, instance, mode):
        call_count[0] += 1
        if mode == "baseline":
            return baseline_result
        else:
            return attractor_result

    with patch.object(Orchestrator, "_run_single", new=mock_run_single):
        result = await orchestrator.run_evaluation(instances)

    # Assertions
    assert "patches" in result
    assert len(result["patches"]) == 2  # baseline + attractor

    modes = [p["mode"] for p in result["patches"]]
    assert "baseline" in modes
    assert "attractor" in modes

    # Check regimes in attractor result
    attractor_patch = [p for p in result["patches"] if p["mode"] == "attractor"][0]
    assert len(attractor_patch["regimes_observed"]) > 0


@pytest.mark.asyncio
async def test_orchestrator_invalid_mode():
    """
    Test that orchestrator raises on invalid mode.
    """
    config = {
        "mode": "invalid",
        "max_steps": 5,
    }

    with pytest.raises(ValueError, match="mode must be"):
        Orchestrator(config)


@pytest.mark.asyncio
async def test_orchestrator_error_handling():
    """
    Test that orchestrator gracefully handles errors in individual instances.
    """
    config = {
        "mode": "baseline",
        "max_steps": 5,
        "model": "claude-sonnet-4-6",
    }

    orchestrator = Orchestrator(config)

    instances = [
        SWEbenchInstance(
            instance_id="failing-test",
            repo="test/repo",
            base_commit="abc",
            problem_statement="This will fail",
            hints_text="",
            fail_to_pass=["test_1"],
            pass_to_pass=[],
            environment_setup_commit="def",
            version="1.0.0",
            difficulty="easy",
        ),
    ]

    # Patch SWEAgentWrapper to raise an error
    from unittest.mock import patch, AsyncMock

    async def mock_run_instance_error(instance):
        raise Exception("Simulated error")

    with patch(
        "swebench_af.orchestrator.SWEAgentWrapper.run_instance",
        new=mock_run_instance_error,
    ):
        result = await orchestrator.run_evaluation(instances)

    # Should still return result with error
    assert "patches" in result
    assert len(result["patches"]) == 1
    # The error handling in _run_single catches exceptions and returns a PatchResult with error
    assert result["patches"][0].get("error") is not None
    assert result["patches"][0]["patch"] == ""
