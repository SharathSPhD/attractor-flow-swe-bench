"""
Mock AttractorFlow client for testing.
"""


class MockAttractorFlowClient:
    """Simulates AttractorFlow MCP responses for testing."""

    def __init__(self, regime_sequence=None):
        """
        Initialize mock client.

        Args:
            regime_sequence: List of regime strings to return in sequence
                            (default: ["EXPLORING", "CONVERGING", "CONVERGING"])
        """
        self.calls = []
        self.regime_sequence = regime_sequence or ["EXPLORING", "CONVERGING", "CONVERGING"]
        self.call_count = 0          # total MCP calls across all methods
        self._regime_idx = 0         # separate index for regime_sequence cycling

    async def __aenter__(self):
        """Async context manager entry."""
        return self

    async def __aexit__(self, *args):
        """Async context manager exit."""
        pass

    async def record_state(self, state_text: str, goal_text: str = "") -> dict:
        """
        Mock record_state call.

        Args:
            state_text: State description
            goal_text: Goal description

        Returns:
            Response dict simulating successful recording
        """
        count = self.call_count
        self.calls.append(("record_state", state_text[:50] if len(state_text) > 50 else state_text))
        self.call_count += 1
        return {
            "step_index": count,
            "buffer_size": count + 1,
            "goal_set": bool(goal_text),
            "message": "ok",
        }

    async def get_regime(self) -> dict:
        """
        Mock get_regime call.

        Returns:
            Response dict with regime, confidence, and action
        """
        self.calls.append(("get_regime", self.call_count))
        regime = self.regime_sequence[min(self._regime_idx, len(self.regime_sequence) - 1)]
        self.call_count += 1
        self._regime_idx += 1
        return {
            "regime": regime,
            "confidence": 0.85,
            "lambda": -0.15 if regime == "CONVERGING" else 0.1,
            "action": "CONTINUE",
            "intervention_hint": "",
            "rationale": "test",
            "n_steps": self.call_count,
            "cycles_detected": False,
            "dominant_cycle_lag": 0,
        }

    async def get_lyapunov(self) -> dict:
        """
        Mock get_lyapunov call.

        Returns:
            Response dict with FTLE and stability info
        """
        self.calls.append(("get_lyapunov", self.call_count))
        self.call_count += 1
        return {
            "ftle": -0.15,
            "ftle_trend": -0.01,
            "is_stuck": False,
            "autocorrelation": [1.0, 0.1, 0.05],
            "dominant_lag": 1,
            "dominant_autocorr": 0.1,
            "stability_label": "stable",
            "message": "ok",
        }

    async def detect_bifurcation(self) -> dict:
        """
        Mock detect_bifurcation call.

        Returns:
            Response dict indicating no bifurcation
        """
        self.calls.append(("detect_bifurcation", self.call_count))
        self.call_count += 1
        return {
            "detected": False,
            "bifurcation_type": None,
            "proximity": 0.1,
            "recommended_n_subtasks": 1,
            "decomposition_hint": "",
            "evidence": "",
            "cluster_centroids": [],
        }

    async def inject_perturbation(self, magnitude: float = 0.5) -> dict:
        """
        Mock inject_perturbation call.

        Args:
            magnitude: Perturbation magnitude

        Returns:
            Response dict with perturbation text
        """
        return {
            "perturbation_text": "Try a different approach",
            "strategy": "explore",
            "magnitude": magnitude,
            "current_regime": "STUCK",
        }

    async def checkpoint(self) -> dict:
        """
        Mock checkpoint call.

        Returns:
            Response dict indicating successful checkpoint
        """
        return {
            "saved": True,
            "step_index": self.call_count,
            "buffer_size": self.call_count,
            "message": "ok",
        }

    async def get_trajectory(self, n_steps: int = 20) -> dict:
        """
        Mock get_trajectory call.

        Args:
            n_steps: Number of steps to retrieve

        Returns:
            Response dict with trajectory metrics
        """
        return {
            "n_steps": n_steps,
            "pca_2d": [[0.1, 0.2]],
            "distances": [0.5],
            "goal_distances": [0.3],
            "mean_distance": 0.5,
            "distance_trend": -0.01,
        }

    async def get_basin_depth(self) -> dict:
        """
        Mock get_basin_depth call.

        Returns:
            Response dict with basin depth metrics
        """
        return {
            "basin_depth": 0.6,
            "stability": "stable",
            "variance_of_distances": 0.1,
            "interpretation": "In a basin",
        }
