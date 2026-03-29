"""
Abstract base class for agent hooks.

This module defines the hook interface that integrates with SWE-agent's evaluation loop.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, List, TYPE_CHECKING

if TYPE_CHECKING:
    from swebench_af.types import MetricsSnapshot, SWEbenchInstance


@dataclass
class HookContext:
    """Context passed to hook methods during evaluation."""
    instance_id: str
    episode_id: str
    step_number: int
    max_steps: int
    repo_name: str
    current_observation: str = ""
    last_tool_calls: List[str] = field(default_factory=list)
    metrics: Optional["MetricsSnapshot"] = None  # Real MetricsSnapshot (not dummy)
    instance: Optional["SWEbenchInstance"] = None  # Real SWEbenchInstance (not dummy)


class AgentHook(ABC):
    """
    Abstract base class for hooks that integrate with SWE-agent's evaluation loop.

    Implementations should be async-safe for use in concurrent evaluation scenarios.
    """

    @abstractmethod
    async def on_instance_start(
        self,
        instance_id: str,
        problem_statement: str,
        repo_name: str,
    ) -> None:
        """Called when evaluation of an instance starts."""
        pass

    @abstractmethod
    async def on_step_start(self, ctx: HookContext, step_number: int, current_action: str) -> None:
        """Called at the start of each evaluation step."""
        pass

    @abstractmethod
    async def on_step_end(
        self,
        ctx: HookContext,
        observation: str,
        tool_calls: List[str],
    ) -> None:
        """Called at the end of each evaluation step."""
        pass

    @abstractmethod
    async def on_instance_end(
        self,
        instance_id: str,
        final_patch: str,
        test_results: dict,
    ) -> None:
        """Called when evaluation of an instance completes."""
        pass
