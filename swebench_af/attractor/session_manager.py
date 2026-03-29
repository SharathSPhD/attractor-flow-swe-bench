"""
AttractorFlow session manager.

Isolates AttractorFlow sessions per SWE-bench instance.
"""

import os
from pathlib import Path


class AttractorFlowSessionManager:
    """Isolates AttractorFlow sessions per SWE-bench instance."""

    @staticmethod
    def setup_for_instance(instance_id: str, episode_id: str) -> str:
        """
        Set ATTRACTORFLOW_SESSION_ID env var for this instance.

        Returns the session_id string.
        Session saved to ~/.attractorflow/sessions/{session_id}.json
        """
        # Sanitize session_id: replace / and : with _, limit to 60 chars
        session_id = f"{episode_id}_{instance_id}".replace("/", "_").replace(":", "_")[:60]

        os.environ["ATTRACTORFLOW_SESSION_ID"] = session_id

        # Ensure session directory exists
        session_dir = Path.home() / ".attractorflow" / "sessions"
        session_dir.mkdir(parents=True, exist_ok=True)

        return session_id

    @staticmethod
    def cleanup_session(session_id: str) -> None:
        """Delete persisted session file after instance completes."""
        session_path = Path.home() / ".attractorflow" / "sessions" / f"{session_id}.json"
        if session_path.exists():
            session_path.unlink()

        # Unset the env var
        os.environ.pop("ATTRACTORFLOW_SESSION_ID", None)
