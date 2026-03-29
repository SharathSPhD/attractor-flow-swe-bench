"""
Top-level orchestrator for baseline vs. attractor evaluation modes.
"""

import logging
from typing import Optional
from swebench_af.types import PatchResult, SWEbenchInstance
from swebench_af.agent.swe_agent_wrapper import SWEAgentWrapper
from swebench_af.attractor.hook_impl import AttractorFlowHook
from swebench_af.attractor.client import AttractorFlowClient

logger = logging.getLogger(__name__)


class Orchestrator:
    """
    Top-level coordinator for baseline vs. attractor evaluation modes.

    Usage:
        config = {"mode": "both", "max_steps": 30, "model": "claude-sonnet-4-6", ...}
        orchestrator = Orchestrator(config)
        results = await orchestrator.run_evaluation(instances)
    """

    def __init__(self, config: dict):
        """
        Initialize the orchestrator.

        Args:
            config: Dictionary with keys:
                - mode: "baseline", "attractor", or "both"
                - max_steps: Maximum steps per evaluation (default 30)
                - model: Claude model name (default "claude-sonnet-4-6")
                - temperature: Sampling temperature (default 1.0)
                - enable_checkpointing: Enable AF checkpointing (default True)
                - enable_perturbations: Enable AF perturbations (default True)
                - check_regime_every_n_steps: Cadence for regime checks (default 3)
                - bifurcation_check_every_n_steps: Cadence for bifurcation checks (default 10)
        """
        self.config = config
        self.mode = config.get("mode", "both")
        self.max_steps = config.get("max_steps", 30)
        self.model = config.get("model", "claude-sonnet-4-6")
        self.temperature = config.get("temperature", 1.0)
        self.enable_checkpointing = config.get("enable_checkpointing", True)
        self.enable_perturbations = config.get("enable_perturbations", True)

        if self.mode not in ("baseline", "attractor", "both"):
            raise ValueError(f"mode must be 'baseline', 'attractor', or 'both', got {self.mode}")

        logger.info(f"Orchestrator initialized with mode={self.mode}, max_steps={self.max_steps}")

    async def run_evaluation(
        self, instances: list[SWEbenchInstance]
    ) -> dict:
        """
        Run evaluation on instances.

        Args:
            instances: List of SWEbenchInstance to evaluate

        Returns:
            Dictionary with keys:
                - "patches": list of PatchResult dicts
                - "metrics": summary dict (will be computed by ResultsCollector)

        Raises:
            ValueError: If mode is invalid
        """
        logger.info(f"Starting evaluation on {len(instances)} instances")
        patches = []

        for idx, instance in enumerate(instances, 1):
            logger.info(f"[{idx}/{len(instances)}] Evaluating {instance.instance_id}")

            if self.mode == "baseline":
                result = await self._run_single(instance, "baseline")
                patches.append(result)
            elif self.mode == "attractor":
                result = await self._run_single(instance, "attractor")
                patches.append(result)
            elif self.mode == "both":
                # Run baseline first, then attractor
                baseline_result = await self._run_single(instance, "baseline")
                patches.append(baseline_result)

                attractor_result = await self._run_single(instance, "attractor")
                patches.append(attractor_result)

        logger.info(f"Evaluation complete. {len(patches)} total results.")

        return {
            "patches": [self._patch_result_to_dict(p) for p in patches],
            "metrics": {},  # Will be computed by ResultsCollector
        }

    async def _run_single(
        self,
        instance: SWEbenchInstance,
        mode: str,
    ) -> PatchResult:
        """
        Run one instance in one mode.

        For "baseline": SWEAgentWrapper with no hook
        For "attractor": SWEAgentWrapper with AttractorFlowHook wrapped in async context manager

        Args:
            instance: SWEbenchInstance to evaluate
            mode: "baseline" or "attractor"

        Returns:
            PatchResult with patch, metadata, and any errors
        """
        try:
            if mode == "attractor":
                try:
                    async with AttractorFlowClient() as af_client:
                        hook = AttractorFlowHook(af_client)
                        wrapper = SWEAgentWrapper(
                            model_name=self.model,
                            max_steps=self.max_steps,
                            hook=hook,
                            temperature=self.temperature,
                        )
                        result = await wrapper.run_instance(instance)
                        result.mode = mode
                        logger.info(
                            f"Instance {instance.instance_id} (attractor): {result.resolution.value} "
                            f"(steps={result.steps_taken})"
                        )
                        return result
                except Exception as e:
                    logger.warning(
                        f"AttractorFlow unavailable for {instance.instance_id}: {e}. "
                        f"Falling back to baseline mode."
                    )
                    mode = "baseline"

            # baseline mode (or attractor fallback)
            wrapper = SWEAgentWrapper(
                model_name=self.model,
                max_steps=self.max_steps,
                hook=None,
                temperature=self.temperature,
            )
            result = await wrapper.run_instance(instance)
            result.mode = mode
            logger.info(
                f"Instance {instance.instance_id} ({mode}): {result.resolution.value} "
                f"(steps={result.steps_taken})"
            )
            return result

        except Exception as e:
            logger.error(f"Error running {instance.instance_id} in {mode} mode: {e}", exc_info=True)
            return PatchResult(
                instance_id=instance.instance_id,
                patch="",
                mode=mode,
                error=str(e),
            )

    @staticmethod
    def _patch_result_to_dict(result: PatchResult) -> dict:
        """Convert PatchResult to dict for serialization."""
        return {
            "instance_id": result.instance_id,
            "patch": result.patch,
            "mode": result.mode,
            "resolution": result.resolution.value,
            "steps_taken": result.steps_taken,
            "parallel_branches": result.parallel_branches,
            "regimes_observed": result.regimes_observed,
            "interventions_applied": result.interventions_applied,
            "error": result.error,
        }
