"""
AttractorFlow MCP client wrapper.

Async context manager that wraps AttractorFlow MCP tools.
Adapted from plugin-bench mcp_client.py pattern.
"""

import json
import subprocess
from pathlib import Path
from typing import Optional

try:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    MCP_AVAILABLE = True
except ImportError:
    MCP_AVAILABLE = False


class AttractorFlowConnectionError(Exception):
    """Raised when AttractorFlow MCP server cannot be started."""

    pass


class AttractorFlowClient:
    """
    Async context manager that wraps AttractorFlow MCP tools.

    Usage:
        async with AttractorFlowClient() as af:
            await af.record_state(state_text, goal_text)
            regime = await af.get_regime()
    """

    def __init__(self):
        self.session: Optional[ClientSession] = None
        self._server_process = None

    async def __aenter__(self) -> "AttractorFlowClient":
        """Initialize MCP session to AttractorFlow server."""
        if not MCP_AVAILABLE:
            raise AttractorFlowConnectionError(
                "MCP SDK not available. Install with: pip install mcp"
            )

        try:
            # Try to find .mcp.json or use default command
            mcp_config = self._load_mcp_config()
            if not mcp_config:
                raise AttractorFlowConnectionError(
                    "No MCP configuration found. "
                    "Please ensure AttractorFlow MCP plugin is installed and .mcp.json is present."
                )

            command = mcp_config.get("command")
            if not command:
                raise AttractorFlowConnectionError(
                    "No 'command' specified in .mcp.json for AttractorFlow server."
                )

            # Parse command (could be a string or list)
            if isinstance(command, str):
                import shlex

                cmd_parts = shlex.split(command)
            else:
                cmd_parts = command

            # Create stdio parameters
            params = StdioServerParameters(
                command=cmd_parts[0],
                args=cmd_parts[1:] if len(cmd_parts) > 1 else [],
            )

            # Start MCP session
            self.session = await stdio_client(params).__aenter__()
            return self

        except Exception as e:
            if isinstance(e, AttractorFlowConnectionError):
                raise
            raise AttractorFlowConnectionError(
                f"Failed to initialize AttractorFlow client: {str(e)}"
            ) from e

    async def __aexit__(self, *args) -> None:
        """Close MCP session."""
        if self.session:
            await self.session.__aexit__(*args)
            self.session = None

    async def record_state(self, state_text: str, goal_text: str = "") -> dict:
        """Record current state with optional goal. Returns tool result."""
        if not self.session:
            raise RuntimeError("Client not initialized. Use async with context manager.")

        result = await self.session.call_tool(
            "attractorflow_record_state",
            {"state_text": state_text, "goal_text": goal_text},
        )
        return self._parse_tool_result(result)

    async def get_regime(self) -> dict:
        """Get current regime classification. Returns tool result."""
        if not self.session:
            raise RuntimeError("Client not initialized. Use async with context manager.")

        result = await self.session.call_tool("attractorflow_get_regime", {})
        return self._parse_tool_result(result)

    async def get_lyapunov(self) -> dict:
        """Get Lyapunov exponent. Returns tool result."""
        if not self.session:
            raise RuntimeError("Client not initialized. Use async with context manager.")

        result = await self.session.call_tool("attractorflow_get_lyapunov", {})
        return self._parse_tool_result(result)

    async def get_trajectory(self, n_steps: int = 20) -> dict:
        """Get trajectory of last n_steps. Returns tool result."""
        if not self.session:
            raise RuntimeError("Client not initialized. Use async with context manager.")

        result = await self.session.call_tool(
            "attractorflow_get_trajectory", {"n_steps": n_steps}
        )
        return self._parse_tool_result(result)

    async def get_basin_depth(self) -> dict:
        """Get basin of attraction depth. Returns tool result."""
        if not self.session:
            raise RuntimeError("Client not initialized. Use async with context manager.")

        result = await self.session.call_tool("attractorflow_get_basin_depth", {})
        return self._parse_tool_result(result)

    async def detect_bifurcation(self) -> dict:
        """Detect bifurcation events. Returns tool result."""
        if not self.session:
            raise RuntimeError("Client not initialized. Use async with context manager.")

        result = await self.session.call_tool("attractorflow_detect_bifurcation", {})
        return self._parse_tool_result(result)

    async def inject_perturbation(self, magnitude: float = 0.5) -> dict:
        """Inject perturbation into trajectory. Returns tool result."""
        if not self.session:
            raise RuntimeError("Client not initialized. Use async with context manager.")

        result = await self.session.call_tool(
            "attractorflow_inject_perturbation", {"magnitude": magnitude}
        )
        return self._parse_tool_result(result)

    async def checkpoint(self) -> dict:
        """Create checkpoint of current state. Returns tool result."""
        if not self.session:
            raise RuntimeError("Client not initialized. Use async with context manager.")

        result = await self.session.call_tool("attractorflow_checkpoint", {})
        return self._parse_tool_result(result)

    @staticmethod
    def _load_mcp_config() -> Optional[dict]:
        """
        Load MCP configuration from .mcp.json in current directory or parent.

        Returns dict with 'command' key, or None if not found.
        """
        search_paths = [
            Path.cwd() / ".mcp.json",
            Path.home() / ".mcp.json",
        ]

        for path in search_paths:
            if path.exists():
                try:
                    with open(path) as f:
                        config = json.load(f)
                        if isinstance(config, dict):
                            return config
                        if isinstance(config, list) and len(config) > 0:
                            return config[0]
                except Exception:
                    continue

        return None

    @staticmethod
    def _parse_tool_result(result) -> dict:
        """
        Parse MCP tool result into a dict.

        Handles various MCP response formats.
        """
        if isinstance(result, dict):
            return result
        if isinstance(result, str):
            try:
                return json.loads(result)
            except json.JSONDecodeError:
                return {"output": result}
        if hasattr(result, "__dict__"):
            return vars(result)
        return {"output": str(result)}
