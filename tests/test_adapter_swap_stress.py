"""Unit tests for AdapterSwapManager (v15 Phase 0).

All tests use mock BlueInferenceServer + mock GPU queries — no real server, no
nvidia-smi subprocess, no GPU required. The 100-iteration *real* stress test
lives separately in `experiments/run_adapter_swap_stress.py`.

Coverage targets (per master-spec §5.4 and prompt):
    1. Happy-path swap
    2. Cold-start swap (no prior server)
    3. health_check before any swap returns False
    4. Shutdown-timeout → manager disowns + continues
    5. GPU-release timeout raises → swap fails
    6. Startup factory raises → swap fails
    7. Startup health-never-succeeds → swap fails with timeout error
    8. Fallback path used after first attempt fails
    9. health_check after swap returns True
   10. Retry succeeds on second attempt
   11. Retry exhausted → swap fails, error captured
   12. VRAM peak tracked across swap window
   13. get_current_adapter_path before/after swap
   14. Invalid empty new_adapter_path raises
   15. Unknown timeout key raises in __init__
"""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, patch

import pytest

from src.training.adapter_swap_manager import (
    DEFAULT_TIMEOUTS,
    AdapterSwapManager,
    _VramTracker,
)

# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------


class FakeServer:
    """Minimal BlueInferenceServer stand-in.

    Public surface the manager touches:
        - .url   (str)
        - .start() (no-args, may raise)
        - .stop(timeout=...) (may hang via slow_stop_sec)
    """

    _next_port = 50001  # bumped per instance so urls are unique

    def __init__(
        self,
        adapter_path: str,
        *,
        start_raises: Optional[Exception] = None,
        stop_raises: Optional[Exception] = None,
        slow_stop_sec: float = 0.0,
    ) -> None:
        self.adapter_path = adapter_path
        port = FakeServer._next_port
        FakeServer._next_port += 1
        self.url = f"http://127.0.0.1:{port}"
        self.started = False
        self.stopped = False
        self._start_raises = start_raises
        self._stop_raises = stop_raises
        self._slow_stop_sec = slow_stop_sec
        self.stop_called_at: Optional[float] = None

    def start(self) -> None:
        if self._start_raises is not None:
            raise self._start_raises
        self.started = True

    def stop(self, timeout: float = 5.0) -> None:
        self.stop_called_at = time.monotonic()
        if self._slow_stop_sec > 0:
            # Sleep past whatever outer wait the manager is using
            time.sleep(self._slow_stop_sec)
        if self._stop_raises is not None:
            raise self._stop_raises
        self.stopped = True


class FactoryRecorder:
    """Callable that records construction calls + returns supplied servers."""

    def __init__(
        self,
        servers: Optional[List[Any]] = None,
        raises_on_call: Optional[List[Optional[Exception]]] = None,
    ) -> None:
        self.calls: List[Dict[str, Any]] = []
        self._servers: List[Any] = list(servers) if servers is not None else []
        self._raises = list(raises_on_call) if raises_on_call is not None else []

    def __call__(self, *, adapter_path: str) -> Any:
        idx = len(self.calls)
        self.calls.append({"adapter_path": adapter_path})
        if idx < len(self._raises) and self._raises[idx] is not None:
            raise self._raises[idx]  # type: ignore[misc]
        if idx < len(self._servers):
            return self._servers[idx]
        # Default: fabricate a healthy FakeServer
        return FakeServer(adapter_path=adapter_path)


@pytest.fixture
def healthy_health_probe(monkeypatch):
    """Patch the manager's _probe_health to always return True."""
    monkeypatch.setattr(
        AdapterSwapManager,
        "_probe_health",
        lambda self, url, timeout_sec: True,
    )


@pytest.fixture
def flat_gpu_query(monkeypatch):
    """Patch _query_gpu_used_gb to return a constant 5.0 GB everywhere."""
    monkeypatch.setattr(
        "src.training.adapter_swap_manager._query_gpu_used_gb",
        lambda gpu_index: 5.0,
    )


@pytest.fixture
def zero_gpu_query(monkeypatch):
    """Patch _query_gpu_used_gb to return 0.0 GB (cold-start scenario)."""
    monkeypatch.setattr(
        "src.training.adapter_swap_manager._query_gpu_used_gb",
        lambda gpu_index: 0.0,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestInitialisation:
    """Constructor parameter validation."""

    def test_default_timeouts_applied(self):
        manager = AdapterSwapManager(server_factory=lambda *, adapter_path: None)
        assert manager._timeouts == DEFAULT_TIMEOUTS

    def test_partial_timeouts_overlay_defaults(self):
        manager = AdapterSwapManager(
            server_factory=lambda *, adapter_path: None,
            timeouts={"shutdown": 10.0},
        )
        assert manager._timeouts["shutdown"] == 10.0
        # The other three keys must still be present
        assert manager._timeouts["gpu_release"] == DEFAULT_TIMEOUTS["gpu_release"]
        assert manager._timeouts["startup"] == DEFAULT_TIMEOUTS["startup"]
        assert manager._timeouts["health"] == DEFAULT_TIMEOUTS["health"]

    def test_unknown_timeout_key_raises(self):
        with pytest.raises(ValueError, match="Unknown timeout key"):
            AdapterSwapManager(
                server_factory=lambda *, adapter_path: None,
                timeouts={"bogus": 1.0},
            )

    def test_max_retries_clamped_to_at_least_one(self):
        manager = AdapterSwapManager(
            server_factory=lambda *, adapter_path: None,
            max_retries=0,
        )
        assert manager._max_retries == 1


class TestHealthCheckBeforeSwap:
    """health_check() and get_current_adapter_path() before any swap."""

    def test_no_server_health_check_false(self):
        manager = AdapterSwapManager(server_factory=lambda *, adapter_path: None)
        assert manager.health_check() is False

    def test_no_server_current_adapter_none(self):
        manager = AdapterSwapManager(server_factory=lambda *, adapter_path: None)
        assert manager.get_current_adapter_path() is None


class TestHappyPath:
    """Single-attempt happy-path swap."""

    def test_cold_start_swap_succeeds(self, healthy_health_probe, zero_gpu_query):
        factory = FactoryRecorder()
        manager = AdapterSwapManager(server_factory=factory)
        result = manager.swap_adapter("/path/to/adapter_v1")

        assert result["success"] is True
        assert result["error"] is None
        assert result["active_adapter_path"] == "/path/to/adapter_v1"
        assert result["elapsed_sec"] >= 0.0
        assert len(factory.calls) == 1
        assert factory.calls[0]["adapter_path"] == "/path/to/adapter_v1"
        assert manager.get_current_adapter_path() == "/path/to/adapter_v1"

    def test_health_check_after_swap(self, healthy_health_probe, zero_gpu_query):
        factory = FactoryRecorder()
        manager = AdapterSwapManager(server_factory=factory)
        manager.swap_adapter("/path/to/adapter_v1")
        assert manager.health_check() is True

    def test_second_swap_stops_prior_server(self, healthy_health_probe, monkeypatch):
        # Vary GPU readings so wait-for-release path is exercised:
        # initial baseline ~5GB, after stop drops to 1GB.
        readings = iter([5.0, 5.0, 1.0, 1.0, 1.0])

        def _q(gpu_index):
            try:
                return next(readings)
            except StopIteration:
                return 1.0

        monkeypatch.setattr("src.training.adapter_swap_manager._query_gpu_used_gb", _q)

        server_a = FakeServer(adapter_path="/a")
        server_b = FakeServer(adapter_path="/b")
        factory = FactoryRecorder(servers=[server_a, server_b])
        manager = AdapterSwapManager(server_factory=factory)

        r1 = manager.swap_adapter("/a")
        assert r1["success"] is True

        r2 = manager.swap_adapter("/b")
        assert r2["success"] is True
        assert server_a.stopped is True
        assert manager.get_current_adapter_path() == "/b"


class TestShutdownTimeout:
    """Stage 1: graceful stop hangs past shutdown timeout."""

    def test_stop_hang_disowned_and_swap_continues(
        self, healthy_health_probe, zero_gpu_query
    ):
        # First server's .stop() sleeps 3 seconds; our shutdown timeout is 0.5s.
        slow = FakeServer(adapter_path="/v1", slow_stop_sec=3.0)
        fresh = FakeServer(adapter_path="/v2")
        factory = FactoryRecorder(servers=[slow, fresh])

        manager = AdapterSwapManager(
            server_factory=factory,
            timeouts={
                "shutdown": 0.5,
                "gpu_release": 1.0,
                "startup": 5.0,
                "health": 1.0,
            },
        )

        # First swap brings up `slow`
        r1 = manager.swap_adapter("/v1")
        assert r1["success"] is True

        # Second swap: stop() of `slow` will block 3s, but manager should
        # disown after 0.5s and continue to bring up `fresh`.
        t0 = time.monotonic()
        r2 = manager.swap_adapter("/v2")
        elapsed = time.monotonic() - t0
        assert r2["success"] is True
        assert manager.get_current_adapter_path() == "/v2"
        # The manager must not have blocked the full 3 seconds.
        assert elapsed < 2.5, f"swap blocked too long ({elapsed:.2f}s)"


class TestGpuReleaseTimeout:
    """Stage 2: GPU never drops below baseline+headroom."""

    def test_gpu_release_timeout_fails_swap(self, healthy_health_probe, monkeypatch):
        # Constant 20 GB reading — never releases.
        monkeypatch.setattr(
            "src.training.adapter_swap_manager._query_gpu_used_gb",
            lambda gpu_index: 20.0,
        )
        server_a = FakeServer(adapter_path="/v1")
        server_b = FakeServer(adapter_path="/v2")
        factory = FactoryRecorder(servers=[server_a, server_b])

        # max_retries=1 so we don't hide the failure behind a retry
        manager = AdapterSwapManager(
            server_factory=factory,
            max_retries=1,
            timeouts={
                "shutdown": 1.0,
                "gpu_release": 0.5,
                "startup": 5.0,
                "health": 1.0,
            },
        )

        # First swap succeeds (cold start, no stop or GPU wait needed)
        r1 = manager.swap_adapter("/v1")
        assert r1["success"] is True

        # Second swap should hit GPU release timeout
        r2 = manager.swap_adapter("/v2")
        assert r2["success"] is False
        assert r2["error"] is not None
        assert "GPU" in r2["error"] or "memory" in r2["error"].lower()


class TestStartupTimeout:
    """Stage 4: server.start() succeeds but /health never returns 200."""

    def test_health_never_succeeds_fails_swap(self, zero_gpu_query, monkeypatch):
        # Patch _probe_health to always fail
        monkeypatch.setattr(
            AdapterSwapManager,
            "_probe_health",
            lambda self, url, timeout_sec: False,
        )
        factory = FactoryRecorder()
        manager = AdapterSwapManager(
            server_factory=factory,
            max_retries=1,
            timeouts={
                "shutdown": 1.0,
                "gpu_release": 1.0,
                "startup": 0.5,
                "health": 0.2,
            },
        )
        r = manager.swap_adapter("/v1")
        assert r["success"] is False
        assert r["error"] is not None
        assert "Health check" in r["error"] or "health" in r["error"].lower()


class TestFactoryRaises:
    """Stage 3: server_factory raises."""

    def test_factory_exception_fails_swap(self, healthy_health_probe, zero_gpu_query):
        factory = FactoryRecorder(
            raises_on_call=[RuntimeError("synthetic factory failure")]
        )
        manager = AdapterSwapManager(server_factory=factory, max_retries=1)
        r = manager.swap_adapter("/v1")
        assert r["success"] is False
        assert "synthetic factory failure" in (r["error"] or "")


class TestFallbackAndRetry:
    """max_retries + fallback_path behaviour."""

    def test_fallback_used_on_second_attempt(
        self, healthy_health_probe, zero_gpu_query
    ):
        # First factory call raises; second returns a healthy server.
        good_server = FakeServer(adapter_path="/fallback")
        factory = FactoryRecorder(
            servers=[None, good_server],  # first slot won't be reached due to raise
            raises_on_call=[RuntimeError("first attempt fails"), None],
        )
        manager = AdapterSwapManager(server_factory=factory, max_retries=2)
        r = manager.swap_adapter("/primary", fallback_path="/fallback")

        assert r["success"] is True
        assert r["active_adapter_path"] == "/fallback"
        assert len(factory.calls) == 2
        assert factory.calls[0]["adapter_path"] == "/primary"
        assert factory.calls[1]["adapter_path"] == "/fallback"

    def test_retry_without_fallback_reuses_primary(
        self, healthy_health_probe, zero_gpu_query
    ):
        good_server = FakeServer(adapter_path="/primary")
        factory = FactoryRecorder(
            servers=[None, good_server],
            raises_on_call=[RuntimeError("first attempt fails"), None],
        )
        manager = AdapterSwapManager(server_factory=factory, max_retries=2)
        # No fallback_path → second attempt reuses /primary.
        r = manager.swap_adapter("/primary")

        assert r["success"] is True
        assert r["active_adapter_path"] == "/primary"
        assert factory.calls[1]["adapter_path"] == "/primary"

    def test_retry_exhausted_returns_failure(
        self, healthy_health_probe, zero_gpu_query
    ):
        factory = FactoryRecorder(
            raises_on_call=[
                RuntimeError("err1"),
                RuntimeError("err2"),
            ],
        )
        manager = AdapterSwapManager(server_factory=factory, max_retries=2)
        r = manager.swap_adapter("/primary", fallback_path="/fallback")
        assert r["success"] is False
        # Error message reflects the LAST attempt's failure
        assert "err2" in (r["error"] or "")


class TestInputValidation:
    """swap_adapter argument validation."""

    def test_empty_new_adapter_path_raises(self):
        manager = AdapterSwapManager(server_factory=lambda *, adapter_path: None)
        with pytest.raises(ValueError, match="non-empty"):
            manager.swap_adapter("")


class TestVramTracking:
    """VRAM peak is captured across the swap window."""

    def test_vram_peak_reflects_gpu_samples(self, healthy_health_probe, monkeypatch):
        # Yield an increasing then decreasing curve so peak is in the middle.
        readings = iter([2.0, 5.0, 8.0, 12.5, 9.0, 4.0, 4.0, 4.0])

        def _q(gpu_index):
            try:
                return next(readings)
            except StopIteration:
                return 4.0

        monkeypatch.setattr("src.training.adapter_swap_manager._query_gpu_used_gb", _q)
        # Speed up the VRAM sampler so it gets multiple reads in the short swap.
        monkeypatch.setattr(
            "src.training.adapter_swap_manager.VRAM_SAMPLE_INTERVAL_SEC", 0.02
        )

        factory = FactoryRecorder()
        manager = AdapterSwapManager(server_factory=factory)
        # Insert a small sleep into the factory so the sampler runs a few times.
        original_call = factory.__call__

        def _slow_call(**kw):
            time.sleep(0.15)
            return original_call(**kw)

        factory.__call__ = _slow_call  # type: ignore[method-assign]
        # Re-wrap the manager's factory since we modified after construction
        manager._server_factory = _slow_call

        r = manager.swap_adapter("/v1")
        assert r["success"] is True
        # Peak should reflect one of the larger readings (>= 5 GB at least)
        assert r["vram_peak_during_swap_gb"] >= 5.0


class TestVramTrackerStandalone:
    """Direct unit test of the _VramTracker helper."""

    def test_tracker_records_peak(self, monkeypatch):
        readings = iter([1.0, 3.0, 10.0, 7.0, 2.0])

        def _q(gpu_index):
            try:
                return next(readings)
            except StopIteration:
                return 2.0

        monkeypatch.setattr("src.training.adapter_swap_manager._query_gpu_used_gb", _q)

        with _VramTracker(gpu_index=0, interval_sec=0.01) as t:
            time.sleep(0.1)  # allow sampler to read several values
        assert t.peak_gb >= 3.0  # at minimum it saw something >= the seed


class TestHealthCheckProbe:
    """health_check() reflects the underlying probe outcome."""

    def test_health_check_true_when_probe_ok(
        self, healthy_health_probe, zero_gpu_query
    ):
        factory = FactoryRecorder()
        manager = AdapterSwapManager(server_factory=factory)
        manager.swap_adapter("/v1")
        assert manager.health_check() is True

    def test_health_check_false_when_probe_fails_post_swap(
        self, zero_gpu_query, monkeypatch
    ):
        # During swap, probe succeeds. After swap, probe fails.
        toggle = {"count": 0}

        def _probe(self_, url, timeout_sec):
            toggle["count"] += 1
            # First call during startup wait → True; subsequent calls → False
            return toggle["count"] == 1

        monkeypatch.setattr(AdapterSwapManager, "_probe_health", _probe)
        factory = FactoryRecorder()
        manager = AdapterSwapManager(server_factory=factory)
        r = manager.swap_adapter("/v1")
        assert r["success"] is True
        # Now manual health check — second probe call returns False
        assert manager.health_check() is False
