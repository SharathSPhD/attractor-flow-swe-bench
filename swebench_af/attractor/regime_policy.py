"""
Regime-aware policy for AttractorFlow interventions.

Decision table mapping AttractorFlow regime result → PolicyAction.
"""

from typing import Optional, Dict, Any
from swebench_af.types import PolicyAction, AgentState
from swebench_af.constants import (
    FTLE_STRONG_CONVERGING,
    FTLE_DIVERGING,
    STUCK_CONFIDENCE_THRESHOLD,
    STUCK_CONSECUTIVE_STEPS,
)


class RegimePolicy:
    """
    Decision table mapping AttractorFlow regime result → PolicyAction.
    """

    def apply(
        self,
        regime_result: Dict[str, Any],
        agent_state: AgentState,
        bifurc_result: Optional[Dict[str, Any]] = None,
    ) -> PolicyAction:
        """
        Decision table:
        - PITCHFORK bifurcation detected → SPAWN_PARALLEL
        - STUCK + confidence > 0.8 + ≥3 consecutive → INJECT_PERTURBATION
        - DIVERGING + λ > 0.25 + step > 5 → RESTORE_CHECKPOINT
        - OSCILLATING + autocorr[1] < -0.6 → REDUCE_TEMPERATURE
        - CONVERGING + λ < -0.2 → CHECKPOINT
        - EXPLORING + early step → CONTINUE
        - PLATEAU → NUDGE
        - default → CONTINUE
        """
        # Check bifurcation first (highest priority)
        if bifurc_result:
            bifurc_type = bifurc_result.get("bifurcation_type") or ""
            if bifurc_type and bifurc_type.upper() == "PITCHFORK":
                return PolicyAction.SPAWN_PARALLEL

        # Extract regime metrics
        regime_name = regime_result.get("regime", "EXPLORING").upper()
        lyapunov = regime_result.get("lyapunov_exponent", 0.0)
        confidence = regime_result.get("confidence", 0.0)
        autocorr_vals = regime_result.get("autocorrelation", [0.0])

        # STUCK regime decision
        if regime_name == "STUCK":
            if (
                confidence > STUCK_CONFIDENCE_THRESHOLD
                and agent_state.consecutive_stuck_steps >= STUCK_CONSECUTIVE_STEPS
            ):
                return PolicyAction.INJECT_PERTURBATION

        # DIVERGING regime decision
        if regime_name == "DIVERGING":
            if lyapunov > FTLE_DIVERGING and agent_state.step > 5:
                if agent_state.checkpoint_step is not None:
                    return PolicyAction.RESTORE_CHECKPOINT

        # OSCILLATING regime decision
        if regime_name == "OSCILLATING":
            if len(autocorr_vals) > 1 and autocorr_vals[1] < -0.6:
                return PolicyAction.REDUCE_TEMPERATURE

        # CONVERGING regime decision
        if regime_name == "CONVERGING":
            if lyapunov < FTLE_STRONG_CONVERGING:
                return PolicyAction.CHECKPOINT

        # PLATEAU regime decision
        if regime_name == "PLATEAU":
            return PolicyAction.NUDGE

        # Default: CONTINUE
        return PolicyAction.CONTINUE

    def perturbation_magnitude(self, agent_state: AgentState) -> float:
        """
        Return perturbation magnitude (0.3–0.7) based on consecutive stuck steps.

        More stuck steps → higher magnitude.
        """
        # Map consecutive stuck steps to magnitude range
        if agent_state.consecutive_stuck_steps < 1:
            magnitude = 0.3
        elif agent_state.consecutive_stuck_steps < 3:
            magnitude = 0.5
        else:
            magnitude = 0.7

        # Clamp to [0.3, 0.7]
        return max(0.3, min(0.7, magnitude))
