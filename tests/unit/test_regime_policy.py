"""
Unit tests for RegimePolicy.
"""

import pytest
from swebench_af.attractor.regime_policy import RegimePolicy
from swebench_af.types import PolicyAction, AgentState


@pytest.fixture
def policy():
    """Create a RegimePolicy instance."""
    return RegimePolicy()


@pytest.fixture
def agent_state():
    """Create a sample AgentState."""
    return AgentState(
        instance_id="test_001",
        episode_id="test_episode_001",
        step=10,
        max_steps=30,
    )


def test_pitchfork_bifurcation_overrides_regime(policy, agent_state):
    """PITCHFORK bifurcation should always return SPAWN_PARALLEL."""
    regime_result = {
        "regime": "STUCK",
        "lyapunov_exponent": 0.0,
        "confidence": 0.9,
    }
    bifurc_result = {"bifurcation_type": "PITCHFORK"}

    action = policy.apply(regime_result, agent_state, bifurc_result)
    assert action == PolicyAction.SPAWN_PARALLEL


def test_pitchfork_case_insensitive(policy, agent_state):
    """PITCHFORK detection should be case-insensitive."""
    regime_result = {"regime": "EXPLORING"}
    bifurc_result = {"bifurcation_type": "pitchfork"}

    action = policy.apply(regime_result, agent_state, bifurc_result)
    assert action == PolicyAction.SPAWN_PARALLEL


def test_stuck_with_high_confidence_and_consecutive(policy, agent_state):
    """STUCK with confidence >0.8 and ≥3 consecutive should INJECT_PERTURBATION."""
    agent_state.consecutive_stuck_steps = 3
    regime_result = {
        "regime": "STUCK",
        "lyapunov_exponent": -0.01,
        "confidence": 0.85,
    }

    action = policy.apply(regime_result, agent_state)
    assert action == PolicyAction.INJECT_PERTURBATION


def test_stuck_low_confidence_continues(policy, agent_state):
    """STUCK with low confidence should CONTINUE."""
    agent_state.consecutive_stuck_steps = 3
    regime_result = {
        "regime": "STUCK",
        "lyapunov_exponent": 0.0,
        "confidence": 0.7,  # Below threshold
    }

    action = policy.apply(regime_result, agent_state)
    assert action == PolicyAction.CONTINUE


def test_stuck_insufficient_consecutive_continues(policy, agent_state):
    """STUCK without enough consecutive steps should CONTINUE."""
    agent_state.consecutive_stuck_steps = 2  # Below threshold
    regime_result = {
        "regime": "STUCK",
        "lyapunov_exponent": 0.0,
        "confidence": 0.9,
    }

    action = policy.apply(regime_result, agent_state)
    assert action == PolicyAction.CONTINUE


def test_diverging_with_high_lyapunov_and_checkpoint(policy, agent_state):
    """DIVERGING with λ > 0.25 + checkpoint set should RESTORE_CHECKPOINT."""
    agent_state.checkpoint_step = 5
    agent_state.step = 10
    regime_result = {
        "regime": "DIVERGING",
        "lyapunov_exponent": 0.3,
        "confidence": 0.8,
    }

    action = policy.apply(regime_result, agent_state)
    assert action == PolicyAction.RESTORE_CHECKPOINT


def test_diverging_early_step_continues(policy, agent_state):
    """DIVERGING at early step should CONTINUE."""
    agent_state.step = 3  # Early
    regime_result = {
        "regime": "DIVERGING",
        "lyapunov_exponent": 0.3,
        "confidence": 0.8,
    }

    action = policy.apply(regime_result, agent_state)
    assert action == PolicyAction.CONTINUE


def test_diverging_no_checkpoint_continues(policy, agent_state):
    """DIVERGING without checkpoint should CONTINUE."""
    agent_state.checkpoint_step = None
    regime_result = {
        "regime": "DIVERGING",
        "lyapunov_exponent": 0.3,
        "confidence": 0.8,
    }

    action = policy.apply(regime_result, agent_state)
    assert action == PolicyAction.CONTINUE


def test_oscillating_negative_autocorr_reduces_temp(policy, agent_state):
    """OSCILLATING with autocorr[1] < -0.6 should REDUCE_TEMPERATURE."""
    regime_result = {
        "regime": "OSCILLATING",
        "lyapunov_exponent": 0.05,
        "confidence": 0.7,
        "autocorrelation": [1.0, -0.65],
    }

    action = policy.apply(regime_result, agent_state)
    assert action == PolicyAction.REDUCE_TEMPERATURE


def test_oscillating_weak_negative_autocorr_continues(policy, agent_state):
    """OSCILLATING with weak negative autocorr should CONTINUE."""
    regime_result = {
        "regime": "OSCILLATING",
        "lyapunov_exponent": 0.05,
        "confidence": 0.7,
        "autocorrelation": [1.0, -0.5],  # > -0.6
    }

    action = policy.apply(regime_result, agent_state)
    assert action == PolicyAction.CONTINUE


def test_oscillating_missing_autocorr_continues(policy, agent_state):
    """OSCILLATING without second autocorr value should CONTINUE."""
    regime_result = {
        "regime": "OSCILLATING",
        "lyapunov_exponent": 0.05,
        "autocorrelation": [1.0],
    }

    action = policy.apply(regime_result, agent_state)
    assert action == PolicyAction.CONTINUE


def test_converging_strong_checkpoint(policy, agent_state):
    """CONVERGING with λ < -0.2 should CHECKPOINT."""
    regime_result = {
        "regime": "CONVERGING",
        "lyapunov_exponent": -0.25,
        "confidence": 0.8,
    }

    action = policy.apply(regime_result, agent_state)
    assert action == PolicyAction.CHECKPOINT


def test_converging_weak_continues(policy, agent_state):
    """CONVERGING with weak λ should CONTINUE."""
    regime_result = {
        "regime": "CONVERGING",
        "lyapunov_exponent": -0.1,  # > -0.2
        "confidence": 0.8,
    }

    action = policy.apply(regime_result, agent_state)
    assert action == PolicyAction.CONTINUE


def test_plateau_nudge(policy, agent_state):
    """PLATEAU should always return NUDGE."""
    regime_result = {
        "regime": "PLATEAU",
        "lyapunov_exponent": -0.02,
    }

    action = policy.apply(regime_result, agent_state)
    assert action == PolicyAction.NUDGE


def test_exploring_continues(policy, agent_state):
    """EXPLORING should CONTINUE."""
    regime_result = {
        "regime": "EXPLORING",
        "lyapunov_exponent": 0.1,
    }

    action = policy.apply(regime_result, agent_state)
    assert action == PolicyAction.CONTINUE


def test_unknown_regime_continues(policy, agent_state):
    """Unknown regime should default to CONTINUE."""
    regime_result = {
        "regime": "UNKNOWN_REGIME",
        "lyapunov_exponent": 0.0,
    }

    action = policy.apply(regime_result, agent_state)
    assert action == PolicyAction.CONTINUE


def test_default_missing_regime_continues(policy, agent_state):
    """Missing regime key should default to EXPLORING and CONTINUE."""
    regime_result = {
        "lyapunov_exponent": 0.0,
    }

    action = policy.apply(regime_result, agent_state)
    assert action == PolicyAction.CONTINUE


def test_perturbation_magnitude_low(policy):
    """Low consecutive stuck steps should return ~0.3."""
    agent_state = AgentState(
        instance_id="test",
        episode_id="test",
        consecutive_stuck_steps=0,
    )

    magnitude = policy.perturbation_magnitude(agent_state)
    assert magnitude == 0.3


def test_perturbation_magnitude_medium(policy):
    """Medium consecutive stuck steps should return ~0.5."""
    agent_state = AgentState(
        instance_id="test",
        episode_id="test",
        consecutive_stuck_steps=2,
    )

    magnitude = policy.perturbation_magnitude(agent_state)
    assert magnitude == 0.5


def test_perturbation_magnitude_high(policy):
    """High consecutive stuck steps should return ~0.7."""
    agent_state = AgentState(
        instance_id="test",
        episode_id="test",
        consecutive_stuck_steps=5,
    )

    magnitude = policy.perturbation_magnitude(agent_state)
    assert magnitude == 0.7


def test_perturbation_magnitude_clamped(policy):
    """Perturbation magnitude should be clamped to [0.3, 0.7]."""
    agent_state = AgentState(
        instance_id="test",
        episode_id="test",
        consecutive_stuck_steps=10,
    )

    magnitude = policy.perturbation_magnitude(agent_state)
    assert 0.3 <= magnitude <= 0.7


def test_case_insensitive_regime_names(policy, agent_state):
    """Regime names should be case-insensitive."""
    regime_result = {
        "regime": "stuck",  # lowercase
        "confidence": 0.9,
    }
    agent_state.consecutive_stuck_steps = 3

    action = policy.apply(regime_result, agent_state)
    # Should still detect stuck regime (converts to uppercase)
    assert action == PolicyAction.INJECT_PERTURBATION


def test_default_lyapunov_zero(policy, agent_state):
    """Missing lyapunov should default to 0.0."""
    regime_result = {
        "regime": "CONVERGING",
        # Missing lyapunov_exponent
    }

    action = policy.apply(regime_result, agent_state)
    # -0.2 is the threshold, so 0.0 (default) should continue
    assert action == PolicyAction.CONTINUE


def test_regime_policy_integration(policy, agent_state):
    """Test a realistic policy application scenario."""
    # Scenario: DIVERGING regime with high lyapunov, after checkpoint, mid-episode
    agent_state.checkpoint_step = 5
    agent_state.step = 8
    regime_result = {
        "regime": "DIVERGING",
        "lyapunov_exponent": 0.35,
        "confidence": 0.75,
    }

    action = policy.apply(regime_result, agent_state)
    assert action == PolicyAction.RESTORE_CHECKPOINT
