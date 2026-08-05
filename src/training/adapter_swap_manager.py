"""AdapterSwapManager — robust BlueInferenceServer adapter hot-swap (v15 Phase 0).

This module owns the BlueServer lifecycle during Sequential dual-GRPO training,
where after every Red epoch we must:

    1. Stop the currently-running BlueInferenceServer
    2. Wait for its GPU memory to actually free
    3. Start a new BlueServer with the freshly-trained Blue LoRA adapter
    4. Verify the new server passes /health before returning control

v14 Bug E proved that doing this naively can 4-min hang the trainer. v15 Phase 0
exists precisely to make this path bullet-proof: hard timeouts at every stage,
single retry with optional fallback adapter, VRAM peak tracking for capacity
planning, and a strict contract with the supplied `server_factory`.

Public API (per v15 master-spec section 5.2):

    manager = AdapterSwapManager(
        server_factory=lambda *, adapter_path: BlueInferenceServer(
            blue_agent=_build_blue_agent(adapter_path)
        ),
        max_retries=2,
        timeouts={"shutdown": 60, "gpu_release": 30, "startup": 120, "health": 30},
    )

    result = manager.swap_adapter(
        new_adapter_path="outputs/.../blue_grpo_v_5/lora_adapter",
        fallback_path="outputs/.../blue_grpo_v_4/lora_adapter",
    )
    # result = {"success": True, "elapsed_sec": 47.3, "vram_peak_during_swap_gb": 22.8,
    #           "active_adapter_path": "...blue_grpo_v_5/lora_adapter", "error": None}

Notes on the underlying server model:

    BlueInferenceServer runs an HTTPServer in a daemon thread inside the trainer
    process. Python threads cannot be SIGKILLed. The "SIGTERM → SIGKILL" pattern
    in the spec maps here to "graceful stop(timeout) → log+disown if hung". The
    factory pattern is what actually swaps adapters: each call to
    server_factory(adapter_path=...) is expected to build a *fresh* BlueAgent
    with the requested LoRA adapter loaded, then wrap it in a new
    BlueInferenceServer. The factory owns model-loading cost.
"""

from __future__ import annotations

import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional

from loguru import logger

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

DEFAULT_TIMEOUTS: Dict[str, float] = {
    "shutdown": 60.0,  # BlueServer.stop() grace window before we disown the thread
    "gpu_release": 30.0,  # how long we wait for VRAM to drop below baseline+1 GB
    "startup": 120.0,  # server_factory(...) + start() ceiling
    "health": 30.0,  # /health endpoint reachability ceiling
}

# GPU device index where BlueServer lives (v15: GPU 0 per master spec 3.3).
# Exposed as an init kwarg to keep the class testable on machines without GPU 0.
DEFAULT_GPU_INDEX: int = 0

# VRAM headroom (GB) above baseline we accept as "GPU released".
GPU_RELEASE_HEADROOM_GB: float = 1.0

# How frequently the VRAM sampler thread polls (seconds).
VRAM_SAMPLE_INTERVAL_SEC: float = 0.5


# ---------------------------------------------------------------------------
# GPU memory accessor (mockable for unit tests)
# ---------------------------------------------------------------------------


def _query_gpu_used_gb(gpu_index: int) -> float:
    """Return current GPU memory used (in GiB) for the given device index.

    Implementation uses `nvidia-smi --query-gpu=memory.used` to match the
    pattern already in `src/training/lora_finetuner.py`. Returns 0.0 if the
    subprocess fails — caller treats that as "unknown" rather than aborting.

    Unit tests patch this function (not the subprocess call) so they never
    need to invoke nvidia-smi.
    """
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
                "-i",
                str(gpu_index),
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        used_mib = int(proc.stdout.strip().splitlines()[0])
        return used_mib / 1024.0
    except (subprocess.SubprocessError, ValueError, IndexError, OSError) as exc:
        logger.debug(f"[AdapterSwap] nvidia-smi probe failed: {exc!r}")
        return 0.0


# ---------------------------------------------------------------------------
# VRAM peak sampler
# ---------------------------------------------------------------------------


@dataclass
class _VramTracker:
    """Background sampler that records peak GPU memory across a swap window.

    Used as a context manager:

        with _VramTracker(gpu_index=0) as t:
            ...do swap...
        peak = t.peak_gb

    Sampler is a daemon thread polling `_query_gpu_used_gb` every
    VRAM_SAMPLE_INTERVAL_SEC seconds. Peak starts at the initial sample (so a
    swap that never spikes still reports a sensible non-zero baseline).
    """

    gpu_index: int
    interval_sec: float = VRAM_SAMPLE_INTERVAL_SEC

    # Internal state — not part of dataclass init contract
    _stop_event: threading.Event = field(
        default_factory=threading.Event, init=False, repr=False
    )
    _thread: Optional[threading.Thread] = field(default=None, init=False, repr=False)
    _peak_gb: float = field(default=0.0, init=False, repr=False)
    _lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )

    def __enter__(self) -> "_VramTracker":
        # Seed peak with current usage so result is never 0.0 on a perfectly-flat swap.
        baseline = _query_gpu_used_gb(self.gpu_index)
        with self._lock:
            self._peak_gb = baseline
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._sample_loop,
            name=f"vram-tracker-gpu{self.gpu_index}",
            daemon=True,
        )
        self._thread.start()
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        self._thread = None

    def _sample_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                used = _query_gpu_used_gb(self.gpu_index)
                with self._lock:
                    if used > self._peak_gb:
                        self._peak_gb = used
            except Exception as exc:  # pragma: no cover — defensive
                logger.debug(f"[AdapterSwap] VRAM sampler error: {exc!r}")
            self._stop_event.wait(self.interval_sec)

    @property
    def peak_gb(self) -> float:
        with self._lock:
            return self._peak_gb


# ---------------------------------------------------------------------------
# AdapterSwapManager
# ---------------------------------------------------------------------------


class AdapterSwapManager:
    """Manages BlueInferenceServer adapter hot-swap lifecycle.

    The class is deliberately stateless w.r.t. the BlueAgent / LoRA loading
    cost: a `server_factory` callable supplied at construction time is the
    single point that knows how to build a BlueInferenceServer with a given
    adapter path. The manager only orchestrates lifecycle (stop, wait for GPU,
    start, health-check, retry).

    Handles:
        - Graceful server shutdown (BlueServer.stop(timeout) → disown on hang)
        - GPU memory release verification (poll nvidia-smi)
        - New adapter loading (via server_factory)
        - Server startup wait + /health check
        - Timeout + retry + fallback-to-prior-adapter on failure
        - VRAM peak tracking across entire swap window

    Args:
        server_factory: callable `(adapter_path: str) -> BlueInferenceServer`.
            MUST construct a fresh server with the requested adapter loaded.
            The factory does NOT need to call .start() — the manager does that.
        max_retries: total number of swap attempts (initial + retries).
            With max_retries=2, on first failure we try once more (total 2
            attempts) using fallback_path if provided, else new_adapter_path.
        timeouts: dict with keys "shutdown" / "gpu_release" / "startup" /
            "health". Missing keys fall back to DEFAULT_TIMEOUTS.
        gpu_index: which GPU device to monitor (default 0, BlueServer's home
            per master spec 3.3).
    """

    def __init__(
        self,
        server_factory: Callable[..., Any],
        max_retries: int = 2,
        timeouts: Optional[Dict[str, float]] = None,
        gpu_index: int = DEFAULT_GPU_INDEX,
    ) -> None:
        self._server_factory = server_factory
        self._max_retries = max(1, int(max_retries))
        # Merge user-supplied timeouts over defaults (preserve all default keys).
        merged: Dict[str, float] = dict(DEFAULT_TIMEOUTS)
        if timeouts is not None:
            for key, value in timeouts.items():
                if key not in DEFAULT_TIMEOUTS:
                    raise ValueError(
                        f"Unknown timeout key {key!r}; "
                        f"expected one of {sorted(DEFAULT_TIMEOUTS)}"
                    )
                merged[key] = float(value)
        self._timeouts = merged
        self._gpu_index = int(gpu_index)

        # Current server state — direct attribute access; AttributeError surfaces
        # any mis-use (per v14 allowlist-drop philosophy: trust internal code,
        # let bugs fire loud).
        self._current_server: Optional[Any] = None
        self._current_adapter_path: Optional[str] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_current_adapter_path(self) -> Optional[str]:
        """Adapter path of the currently-running BlueServer, or None if none."""
        return self._current_adapter_path

    def get_current_server_url(self) -> Optional[str]:
        """Base URL of the currently-running BlueServer, or None if no server.

        Needed by the dual-GRPO loop so the Red worker can POST /critique
        to the active Blue (or head) backend. Returns ``None`` when no
        server is up; caller is expected to fall back to the keyword
        heuristic in that case (consistent with the worker's behaviour
        when ``blue_server_url`` is absent from its params).
        """
        server = self._current_server
        if server is None:
            return None
        try:
            return str(server.url)
        except AttributeError:
            logger.error("[AdapterSwap] server object missing .url property")
            return None

    def health_check(self) -> bool:
        """Return True if the current BlueServer responds to GET /health.

        Returns False if no server is running, the URL is unreachable, or the
        response is non-200. Uses self._timeouts["health"] as the request
        timeout.
        """
        server = self._current_server
        if server is None:
            return False
        try:
            url = server.url + "/health"
        except AttributeError:
            # server_factory contract violated — surface loudly
            logger.error("[AdapterSwap] server object missing .url property")
            return False
        return self._probe_health(url, timeout_sec=self._timeouts["health"])

    def stop_server(self) -> Dict[str, Any]:
        """Stop the currently-running BlueServer (if any).

        v15 Phase 3 dual-GRPO epoch flow needs to free GPU 0 BlueServer
        memory BEFORE Blue training runs, then bring it back AFTER Blue
        adapter is saved.  ``swap_adapter`` couples stop+start into one
        call which is the wrong granularity for that sequence — Phase 3
        wants the two halves separately.

        Returns dict with keys:
            success: bool — True if no server was running OR shutdown
                completed without raising. ``stop_server`` never raises
                so the dual-GRPO outer loop can call it inside a
                ``try/finally`` without nested exception handling.
            elapsed_sec: float — wall time of the stop call (small).
            vram_peak_during_stop_gb: float — peak GPU memory observed.
            error: Optional[str] — last error message if anything went
                sideways during teardown (never propagated as exception).
        """
        start_time = time.monotonic()
        error_msg: Optional[str] = None
        with _VramTracker(gpu_index=self._gpu_index) as tracker:
            if self._current_server is None:
                # Nothing to do — keep returning success so callers can
                # treat stop_server as idempotent.
                pass
            else:
                try:
                    self._stop_current(timeout_sec=self._timeouts["shutdown"])
                except Exception as exc:  # pragma: no cover — defensive
                    error_msg = f"stop_server: {exc!r}"
                    logger.warning(f"[AdapterSwap] {error_msg}")
                    # _stop_current already drops the handle on exit, but
                    # make doubly sure so a partial-teardown server doesn't
                    # linger across the dual-GRPO epoch boundary.
                    self._force_teardown_current()
            elapsed = time.monotonic() - start_time
            peak = tracker.peak_gb

        return {
            "success": error_msg is None,
            "elapsed_sec": elapsed,
            "vram_peak_during_stop_gb": peak,
            "error": error_msg,
        }

    def start_server(
        self,
        adapter_path: str,
        fallback_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Start a fresh BlueServer with ``adapter_path`` loaded.

        v15 Phase 3 counterpart of :meth:`stop_server`.  After Blue
        training saves a new adapter, the trainer calls ``start_server``
        with the new path to bring BlueServer back online for the next
        Red epoch.

        Honours the same retry / fallback semantics as
        :meth:`swap_adapter` (without the leading stop+gpu-release
        stages):

          * Attempt #1 uses ``adapter_path``.
          * On failure, subsequent attempts use ``fallback_path`` if
            provided, else ``adapter_path`` again.
          * Total attempts = ``self._max_retries``.

        Returns dict with keys mirroring :meth:`swap_adapter`:
            success, elapsed_sec, vram_peak_during_start_gb,
            active_adapter_path, error.

        Note: when ``self._current_server is not None`` (someone forgot
        to call ``stop_server`` first) we tear it down before starting,
        because the factory has to be called against a clean GPU state.
        """
        if not adapter_path:
            raise ValueError("adapter_path must be a non-empty string")

        start_time = time.monotonic()
        last_error: Optional[str] = None
        success = False

        with _VramTracker(gpu_index=self._gpu_index) as tracker:
            # Defensive: if a prior server is still up, tear it down.
            if self._current_server is not None:
                logger.warning(
                    "[AdapterSwap] start_server called while a server was "
                    "still running; tearing down stale server first"
                )
                self._force_teardown_current()

            for attempt in range(self._max_retries):
                target_path = (
                    adapter_path
                    if attempt == 0 or fallback_path is None
                    else fallback_path
                )
                logger.info(
                    f"[AdapterSwap] start_server attempt "
                    f"{attempt + 1}/{self._max_retries} target={target_path!r}"
                )
                try:
                    self._start_only(target_path)
                    success = True
                    last_error = None
                    break
                except Exception as exc:  # broad: orchestration must never raise
                    last_error = f"attempt {attempt + 1}: {exc!r}"
                    logger.warning(f"[AdapterSwap] {last_error}")
                    self._force_teardown_current()

            elapsed = time.monotonic() - start_time
            peak = tracker.peak_gb

        result: Dict[str, Any] = {
            "success": success,
            "elapsed_sec": elapsed,
            "vram_peak_during_start_gb": peak,
            "active_adapter_path": self._current_adapter_path,
            "error": last_error,
        }
        logger.info(f"[AdapterSwap] start_server result: {result}")
        return result

    def swap_adapter(
        self,
        new_adapter_path: str,
        fallback_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Atomically swap BlueServer to use `new_adapter_path`.

        Returns a dict with keys:
            success: bool — final outcome (True if any attempt succeeded)
            elapsed_sec: float — total wall time across all attempts
            vram_peak_during_swap_gb: float — peak GPU memory observed
            active_adapter_path: Optional[str] — adapter actually running
                after the call (may be fallback_path on partial failure;
                may be the prior adapter if everything failed)
            error: Optional[str] — None on success, last error message otherwise
        """
        if not new_adapter_path:
            raise ValueError("new_adapter_path must be a non-empty string")

        start_time = time.monotonic()
        last_error: Optional[str] = None
        success = False

        with _VramTracker(gpu_index=self._gpu_index) as tracker:
            # Attempt sequence: first attempt uses new_adapter_path. On failure,
            # each retry uses fallback_path (if provided) or new_adapter_path
            # again. max_retries counts total attempts including the first.
            for attempt in range(self._max_retries):
                target_path = (
                    new_adapter_path
                    if attempt == 0 or fallback_path is None
                    else fallback_path
                )
                logger.info(
                    f"[AdapterSwap] attempt {attempt + 1}/{self._max_retries} "
                    f"target={target_path!r}"
                )
                try:
                    self._do_single_swap(target_path)
                    success = True
                    last_error = None
                    break
                except Exception as exc:  # broad: orchestration must never raise
                    last_error = f"attempt {attempt + 1}: {exc!r}"
                    logger.warning(f"[AdapterSwap] {last_error}")
                    # On failure we may have a half-started server; tear it down
                    # so the next attempt starts clean.
                    self._force_teardown_current()

            elapsed = time.monotonic() - start_time
            peak = tracker.peak_gb

        result: Dict[str, Any] = {
            "success": success,
            "elapsed_sec": elapsed,
            "vram_peak_during_swap_gb": peak,
            "active_adapter_path": self._current_adapter_path,
            "error": last_error,
        }
        logger.info(f"[AdapterSwap] swap_adapter result: {result}")
        return result

    # ------------------------------------------------------------------
    # Single-attempt swap (graceful stop → wait GPU → start → health)
    # ------------------------------------------------------------------

    def _do_single_swap(self, target_adapter_path: str) -> None:
        """One end-to-end swap attempt. Raises on any failure."""
        baseline_gb = _query_gpu_used_gb(self._gpu_index)
        logger.debug(
            f"[AdapterSwap] baseline GPU{self._gpu_index} = {baseline_gb:.2f} GB"
        )

        had_prior_server = self._current_server is not None

        # === Stage 1: stop current server (if any) ===
        if had_prior_server:
            self._stop_current(timeout_sec=self._timeouts["shutdown"])

        # === Stage 2: wait for GPU memory to drop below baseline+headroom ===
        # Only meaningful if we just stopped a server. Cold-start has nothing
        # to release (any existing usage is from other processes, not ours).
        if had_prior_server and baseline_gb > GPU_RELEASE_HEADROOM_GB:
            target_used_gb = max(0.0, baseline_gb - GPU_RELEASE_HEADROOM_GB)
            self._wait_for_gpu_release(
                target_used_gb=target_used_gb,
                timeout_sec=self._timeouts["gpu_release"],
            )

        # === Stages 3-4: build + start new server via factory ===
        # Extracted into _start_only so start_server() can reuse the same
        # build-and-health-check sequence without the leading stop / GPU
        # release stages.
        self._start_only(target_adapter_path)

    def _start_only(self, target_adapter_path: str) -> None:
        """Build a fresh BlueServer via the factory, call .start(), wait /health.

        Used by both :meth:`_do_single_swap` (Stage 3-4) and :meth:`start_server`
        (Phase 3 explicit start-after-Blue-train).  Raises on any failure
        (factory error, start() error, health-check timeout).

        On a failed health check the constructed server is left in
        ``self._current_server`` so the caller's retry logic (or
        ``_force_teardown_current``) can tear it down cleanly.
        """
        try:
            new_server = self._server_factory(adapter_path=target_adapter_path)
        except Exception as exc:
            raise RuntimeError(f"server_factory failed: {exc!r}") from exc
        if new_server is None:
            raise RuntimeError("server_factory returned None")

        startup_deadline = time.monotonic() + self._timeouts["startup"]
        try:
            new_server.start()
        except Exception as exc:
            raise RuntimeError(f"new_server.start() failed: {exc!r}") from exc

        # Stash before health-check so a failed health-check still leaves us
        # with a known server to tear down on retry.
        self._current_server = new_server
        self._current_adapter_path = target_adapter_path

        url = new_server.url + "/health"
        while time.monotonic() < startup_deadline:
            if self._probe_health(url, timeout_sec=self._timeouts["health"]):
                logger.info(
                    f"[AdapterSwap] new server healthy at {new_server.url} "
                    f"(adapter={target_adapter_path!r})"
                )
                return
            time.sleep(0.5)

        raise RuntimeError(
            f"Health check did not succeed within "
            f"{self._timeouts['startup']:.1f}s for {url}"
        )

    # ------------------------------------------------------------------
    # Lifecycle helpers
    # ------------------------------------------------------------------

    def _stop_current(self, timeout_sec: float) -> None:
        """Gracefully stop the current server. If stop() hangs past timeout,
        log and disown (we cannot SIGKILL a Python thread)."""
        server = self._current_server
        if server is None:
            return

        # Use a worker thread so we can enforce a hard wall-clock timeout
        # even if BlueServer.stop() itself ignores its timeout kwarg.
        done_event = threading.Event()
        error_holder: Dict[str, Any] = {}

        def _runner() -> None:
            try:
                # BlueInferenceServer.stop has its own timeout kwarg (default 5s);
                # we pass a slightly shorter one so our outer timeout is the
                # authoritative bound.
                inner_timeout = max(1.0, timeout_sec - 1.0)
                server.stop(timeout=inner_timeout)
            except TypeError:
                # Some server implementations may not accept timeout — try no-arg.
                try:
                    server.stop()
                except Exception as exc:
                    error_holder["error"] = exc
            except Exception as exc:
                error_holder["error"] = exc
            finally:
                done_event.set()

        stop_thread = threading.Thread(
            target=_runner, name="adapter-swap-stop", daemon=True
        )
        stop_thread.start()
        finished = done_event.wait(timeout=timeout_sec)

        if not finished:
            # Thread-based server: we cannot kill it. Best-effort: disown,
            # log loudly, hope the daemon thread dies with the process.
            logger.error(
                f"[AdapterSwap] server.stop() exceeded {timeout_sec:.1f}s — "
                f"disowning (Python threads cannot be force-killed)"
            )
        elif "error" in error_holder:
            logger.warning(
                f"[AdapterSwap] server.stop() raised: {error_holder['error']!r}"
            )

        # Whether stop succeeded or we disowned, drop our handle so the next
        # stage builds a fresh server.
        self._current_server = None
        self._current_adapter_path = None

    def _force_teardown_current(self) -> None:
        """Best-effort cleanup after a failed attempt. Never raises."""
        if self._current_server is None:
            return
        try:
            self._current_server.stop(timeout=5.0)
        except TypeError:
            try:
                self._current_server.stop()
            except Exception as exc:  # pragma: no cover — defensive
                logger.debug(f"[AdapterSwap] force teardown stop() error: {exc!r}")
        except Exception as exc:  # pragma: no cover — defensive
            logger.debug(f"[AdapterSwap] force teardown stop() error: {exc!r}")
        self._current_server = None
        self._current_adapter_path = None

    def _wait_for_gpu_release(
        self,
        target_used_gb: float,
        timeout_sec: float,
    ) -> None:
        """Poll nvidia-smi until used GPU memory drops to target or timeout."""
        deadline = time.monotonic() + timeout_sec
        last_used: Optional[float] = None
        while time.monotonic() < deadline:
            used = _query_gpu_used_gb(self._gpu_index)
            last_used = used
            if used <= target_used_gb:
                logger.debug(
                    f"[AdapterSwap] GPU released: used={used:.2f} GB "
                    f"<= target={target_used_gb:.2f} GB"
                )
                return
            time.sleep(1.0)

        raise RuntimeError(
            f"GPU{self._gpu_index} memory did not drop to "
            f"{target_used_gb:.2f} GB within {timeout_sec:.1f}s "
            f"(last reading {last_used:.2f} GB)"
            if last_used is not None
            else f"GPU{self._gpu_index} memory release wait timed out"
        )

    def _probe_health(self, url: str, timeout_sec: float) -> bool:
        """Single GET /health request. Returns True on HTTP 200, else False."""
        try:
            with urllib.request.urlopen(  # nosec B310 - localhost health check
                url, timeout=timeout_sec
            ) as resp:
                return resp.status == 200
        except (urllib.error.URLError, urllib.error.HTTPError, OSError) as exc:
            logger.debug(f"[AdapterSwap] /health probe failed for {url}: {exc!r}")
            return False
