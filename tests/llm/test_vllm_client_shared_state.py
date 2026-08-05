"""Tests for VLLMClient class-level shared adapter registry.

Issue #49 (P0-1): All VLLMClient instances must share the same adapter
registry so that a Red-triggered restart does not wipe Blue's adapter
(and vice versa). Also verifies the pruning logic that keeps only the
latest version of each agent series.
"""

from pathlib import Path

import pytest

from src.llm.vllm_client import VLLMClient


@pytest.fixture(autouse=True)
def clear_shared_registry():
    """Reset the class-level registry before and after each test.

    Without this, tests pollute each other's state because
    VLLMClient._shared_adapters is a class variable.
    """
    VLLMClient._shared_adapters.clear()
    yield
    VLLMClient._shared_adapters.clear()


def test_adapter_registry_is_shared_across_instances():
    """Two VLLMClient instances must see the same adapter registry."""
    red_client = VLLMClient(base_url="http://localhost:8001", model="red")
    blue_client = VLLMClient(base_url="http://localhost:8001", model="blue")

    # Red registers an adapter directly (we bypass the actual server
    # restart by writing the shared dict directly).
    VLLMClient._shared_adapters["red-v1"] = "/tmp/red-v1"

    # Blue instance sees it via the property accessor.
    assert "red-v1" in blue_client.get_registered_adapters()
    assert blue_client.get_registered_adapters()["red-v1"] == "/tmp/red-v1"

    # Blue registers its own — Red sees it too.
    VLLMClient._shared_adapters["blue-v1"] = "/tmp/blue-v1"
    assert "blue-v1" in red_client.get_registered_adapters()
    assert "red-v1" in red_client.get_registered_adapters()


def test_property_access_mutates_shared_registry():
    """Writing through self._adapters must persist on the class dict."""
    client = VLLMClient(base_url="http://localhost:8001")

    # Mutate through the property (as register_adapter does)
    client._adapters["foo-v1"] = "/tmp/foo-v1"

    # Shows up in the class-level dict
    assert "foo-v1" in VLLMClient._shared_adapters
    assert VLLMClient._shared_adapters["foo-v1"] == "/tmp/foo-v1"

    # And in a fresh instance
    new_client = VLLMClient(base_url="http://localhost:8001")
    assert "foo-v1" in new_client.get_registered_adapters()


def test_prune_old_adapters_keeps_latest_version_per_series():
    """_prune_old_adapters keeps only the highest -vN per base name."""
    VLLMClient._shared_adapters.update(
        {
            "red-agent-evolved-v1": "/tmp/red-v1",
            "red-agent-evolved-v2": "/tmp/red-v2",
            "red-agent-evolved-v3": "/tmp/red-v3",
            "blue-agent-evolved-v1": "/tmp/blue-v1",
            "blue-agent-evolved-v2": "/tmp/blue-v2",
        }
    )

    VLLMClient._prune_old_adapters()

    remaining = VLLMClient._shared_adapters
    assert "red-agent-evolved-v3" in remaining
    assert "blue-agent-evolved-v2" in remaining
    # Older versions dropped
    assert "red-agent-evolved-v1" not in remaining
    assert "red-agent-evolved-v2" not in remaining
    assert "blue-agent-evolved-v1" not in remaining
    # Exactly 2 entries (one per series)
    assert len(remaining) == 2


def test_prune_old_adapters_preserves_unversioned_entries():
    """Entries without a -vN suffix are left alone."""
    VLLMClient._shared_adapters.update(
        {
            "plain-adapter": "/tmp/plain",
            "red-agent-evolved-v1": "/tmp/red-v1",
            "red-agent-evolved-v2": "/tmp/red-v2",
        }
    )

    VLLMClient._prune_old_adapters()

    assert "plain-adapter" in VLLMClient._shared_adapters
    assert "red-agent-evolved-v2" in VLLMClient._shared_adapters
    assert "red-agent-evolved-v1" not in VLLMClient._shared_adapters


def test_prune_old_adapters_noop_on_single_version():
    """Single-version series stay intact."""
    VLLMClient._shared_adapters.update(
        {
            "red-agent-evolved-v1": "/tmp/red-v1",
            "blue-agent-evolved-v1": "/tmp/blue-v1",
        }
    )

    VLLMClient._prune_old_adapters()

    assert len(VLLMClient._shared_adapters) == 2
    assert "red-agent-evolved-v1" in VLLMClient._shared_adapters
    assert "blue-agent-evolved-v1" in VLLMClient._shared_adapters


def test_prune_missing_paths_removes_nonexistent(tmp_path: Path):
    """Adapter entries whose path is gone from disk are dropped."""
    real_dir = tmp_path / "real_adapter"
    real_dir.mkdir()

    VLLMClient._shared_adapters.update(
        {
            "real-v1": str(real_dir),
            "ghost-v1": "/nonexistent/path/that/should/not/exist",
        }
    )

    VLLMClient._prune_missing_paths()

    assert "real-v1" in VLLMClient._shared_adapters
    assert "ghost-v1" not in VLLMClient._shared_adapters


def test_prune_old_adapters_independent_from_path_check():
    """_prune_old_adapters must not care about filesystem existence.

    Splitting _prune_old_adapters and _prune_missing_paths lets tests
    exercise the version logic without mocking the filesystem.
    """
    VLLMClient._shared_adapters.update(
        {
            "red-agent-evolved-v1": "/definitely/not/there/v1",
            "red-agent-evolved-v2": "/definitely/not/there/v2",
        }
    )

    # Should not raise and should not consult the filesystem
    VLLMClient._prune_old_adapters()

    # v2 wins on version number regardless of path existence
    assert "red-agent-evolved-v2" in VLLMClient._shared_adapters
    assert "red-agent-evolved-v1" not in VLLMClient._shared_adapters
