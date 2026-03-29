"""
Unit tests for AttractorFlowSessionManager.
"""

import os
import pytest
from pathlib import Path
from swebench_af.attractor.session_manager import AttractorFlowSessionManager


@pytest.fixture
def cleanup_env():
    """Cleanup ATTRACTORFLOW_SESSION_ID after test."""
    yield
    os.environ.pop("ATTRACTORFLOW_SESSION_ID", None)


@pytest.fixture
def temp_session_dir(tmp_path, monkeypatch):
    """Create a temporary session directory for tests."""
    session_dir = tmp_path / ".attractorflow" / "sessions"
    session_dir.mkdir(parents=True, exist_ok=True)
    # Monkeypatch Path.home() to return tmp_path
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    return session_dir


def test_setup_for_instance_creates_session_id(cleanup_env):
    """Test that setup_for_instance returns a valid session_id."""
    instance_id = "django__django-1234"
    episode_id = "abc123def456"

    session_id = AttractorFlowSessionManager.setup_for_instance(instance_id, episode_id)

    assert isinstance(session_id, str)
    assert len(session_id) <= 60
    assert session_id == "abc123def456_django__django-1234"


def test_setup_for_instance_sets_env_var(cleanup_env):
    """Test that setup_for_instance sets the environment variable."""
    instance_id = "test_001"
    episode_id = "episode_001"

    session_id = AttractorFlowSessionManager.setup_for_instance(instance_id, episode_id)

    assert os.environ.get("ATTRACTORFLOW_SESSION_ID") == session_id


def test_setup_for_instance_sanitizes_slashes(cleanup_env):
    """Test that slashes in IDs are replaced with underscores."""
    instance_id = "repo/owner/issue"
    episode_id = "episode/001"

    session_id = AttractorFlowSessionManager.setup_for_instance(instance_id, episode_id)

    assert "/" not in session_id
    assert "_" in session_id


def test_setup_for_instance_sanitizes_colons(cleanup_env):
    """Test that colons in IDs are replaced with underscores."""
    instance_id = "repo:owner:issue"
    episode_id = "episode:001"

    session_id = AttractorFlowSessionManager.setup_for_instance(instance_id, episode_id)

    assert ":" not in session_id
    assert "_" in session_id


def test_setup_for_instance_truncates_long_ids(cleanup_env):
    """Test that session_id is truncated to 60 chars."""
    instance_id = "a" * 50
    episode_id = "b" * 50

    session_id = AttractorFlowSessionManager.setup_for_instance(instance_id, episode_id)

    assert len(session_id) <= 60


def test_setup_for_instance_creates_session_directory(cleanup_env, temp_session_dir):
    """Test that setup_for_instance creates the session directory."""
    instance_id = "test_001"
    episode_id = "episode_001"

    # Session dir should exist after setup
    AttractorFlowSessionManager.setup_for_instance(instance_id, episode_id)

    assert temp_session_dir.exists()
    assert temp_session_dir.is_dir()


def test_cleanup_session_removes_file(cleanup_env, temp_session_dir):
    """Test that cleanup_session removes the persisted session file."""
    session_id = "test_session_001"

    # Create a session file
    session_file = temp_session_dir / f"{session_id}.json"
    session_file.write_text('{"data": "test"}')
    assert session_file.exists()

    # Cleanup should remove it
    AttractorFlowSessionManager.cleanup_session(session_id)

    assert not session_file.exists()


def test_cleanup_session_unsets_env_var(cleanup_env):
    """Test that cleanup_session unsets the environment variable."""
    instance_id = "test_001"
    episode_id = "episode_001"

    # Setup first
    session_id = AttractorFlowSessionManager.setup_for_instance(instance_id, episode_id)
    assert os.environ.get("ATTRACTORFLOW_SESSION_ID") == session_id

    # Cleanup
    AttractorFlowSessionManager.cleanup_session(session_id)

    assert os.environ.get("ATTRACTORFLOW_SESSION_ID") is None


def test_cleanup_session_handles_missing_file(cleanup_env, temp_session_dir):
    """Test that cleanup_session handles missing session file gracefully."""
    session_id = "nonexistent_session"

    # Should not raise
    AttractorFlowSessionManager.cleanup_session(session_id)

    # Env var should still be unset
    assert os.environ.get("ATTRACTORFLOW_SESSION_ID") is None


def test_setup_and_cleanup_roundtrip(cleanup_env, temp_session_dir):
    """Test complete setup and cleanup cycle."""
    instance_id = "django__django-1234"
    episode_id = "abc123"

    # Setup
    session_id = AttractorFlowSessionManager.setup_for_instance(instance_id, episode_id)
    assert os.environ.get("ATTRACTORFLOW_SESSION_ID") == session_id

    # Create a session file
    session_file = temp_session_dir / f"{session_id}.json"
    session_file.write_text('{"data": "test"}')
    assert session_file.exists()

    # Cleanup
    AttractorFlowSessionManager.cleanup_session(session_id)
    assert not session_file.exists()
    assert os.environ.get("ATTRACTORFLOW_SESSION_ID") is None


def test_multiple_sequential_sessions(cleanup_env, temp_session_dir):
    """Test multiple sessions can be set up and cleaned up in sequence."""
    # First session
    session_1 = AttractorFlowSessionManager.setup_for_instance("issue_1", "ep_1")
    assert os.environ.get("ATTRACTORFLOW_SESSION_ID") == session_1

    file_1 = temp_session_dir / f"{session_1}.json"
    file_1.write_text("{}")

    # Second session
    session_2 = AttractorFlowSessionManager.setup_for_instance("issue_2", "ep_2")
    assert os.environ.get("ATTRACTORFLOW_SESSION_ID") == session_2
    assert session_1 != session_2

    file_2 = temp_session_dir / f"{session_2}.json"
    file_2.write_text("{}")

    # Cleanup first
    AttractorFlowSessionManager.cleanup_session(session_1)
    assert not file_1.exists()
    assert file_2.exists()

    # Cleanup second
    AttractorFlowSessionManager.cleanup_session(session_2)
    assert not file_2.exists()


def test_session_id_format_consistency(cleanup_env):
    """Test that session_id format is consistent."""
    instance_id = "django__django-1234"
    episode_id = "abc123"

    session_id_1 = AttractorFlowSessionManager.setup_for_instance(instance_id, episode_id)
    os.environ.pop("ATTRACTORFLOW_SESSION_ID")

    session_id_2 = AttractorFlowSessionManager.setup_for_instance(instance_id, episode_id)

    # Same inputs should produce same session_id
    assert session_id_1 == session_id_2


def test_session_id_format_with_special_chars(cleanup_env):
    """Test session_id formatting with various special characters."""
    instance_id = "repo/owner:issue#123"
    episode_id = "run:2024/001"

    session_id = AttractorFlowSessionManager.setup_for_instance(instance_id, episode_id)

    # Only / and : should be replaced
    assert "/" not in session_id
    assert ":" not in session_id
    assert "#" in session_id  # # should not be replaced
    assert "123" in session_id
