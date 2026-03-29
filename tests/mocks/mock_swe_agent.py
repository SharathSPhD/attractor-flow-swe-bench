"""
Mock SWE-agent for testing.
"""

from typing import Optional


class MockSWEAgent:
    """Simulates a SWE-agent instance for testing."""

    def __init__(
        self,
        max_steps: int = 10,
        should_succeed: bool = True,
        patch_content: str = "diff --git a/test.py b/test.py\n+# fixed\n",
    ):
        """
        Initialize mock agent.

        Args:
            max_steps: Maximum steps before returning patch
            should_succeed: Whether to return a successful patch
            patch_content: The patch to return
        """
        self.max_steps = max_steps
        self.should_succeed = should_succeed
        self.patch_content = patch_content
        self.step_count = 0
        self.messages = []
        self.is_done = False
        self.patch = ""
        self.last_tool_calls = []

    def step(self) -> str:
        """
        Simulate one step of agent execution.

        Returns:
            Observation string
        """
        self.step_count += 1

        if self.step_count >= self.max_steps:
            self.is_done = True
            self.patch = self.patch_content if self.should_succeed else ""
            return "Patch generated"

        self.last_tool_calls = ["bash", "str_replace_editor"]
        return f"Step {self.step_count}: Analyzing code"

    async def reset(self) -> None:
        """Reset agent state."""
        self.step_count = 0
        self.messages = []

    def add_message(self, role: str, content: str) -> None:
        """Add a message to the agent's context."""
        self.messages.append({"role": role, "content": content})

    def get_patch(self) -> Optional[str]:
        """Get the current patch (if any)."""
        return self.patch_content if self.should_succeed else None
