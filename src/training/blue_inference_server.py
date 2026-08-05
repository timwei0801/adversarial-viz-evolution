#!/usr/bin/env python3
"""Blue Agent Inference HTTP Server for GRPO real-Blue integration (v14 upgrade).

This lightweight HTTP server runs in the main trainer process and exposes a
single POST endpoint that the GRPO worker subprocess can call to obtain a real
Blue VLM critique for a rendered chart — without loading a second copy of the
Blue 7B model inside the worker.

Architecture rationale (JC-GRPO-6):
    - GRPOTrainer.train() is a black box; the reward_funcs callback only receives
      text completions (no images).
    - True Blue confidence requires rendering the modified chart image then
      running Blue VLM inference on that image.
    - Approach: render + critique are both done here in the main process, which
      already holds a reference to the Blue agent. The worker just sends the
      completion text + baseline metadata over a local HTTP socket.
    - Alternative approaches rejected:
        * Shared memory: Python cross-process synchronisation is complex
        * Pipe: serialising large images is error-prone
        * Worker loads Blue: +18.6 GB VRAM, may exceed 48 GB budget

Server lifecycle:
    1. Main process calls BlueInferenceServer(blue_agent=..., port=0)
    2. Server binds to 127.0.0.1:<os-chosen-port>; start() launches thread
    3. blue_server.url is passed through lora_finetuner params to worker
    4. Worker calls POST /critique for each completion in reward callback
    5. Server renders modified chart + runs blue_agent.detect(); returns JSON
    6. After epoch completes, main process calls stop() for graceful shutdown

Security: server is bound to 127.0.0.1 only (loopback, no external exposure).

Usage (from trainer.py):
    server = BlueInferenceServer(blue_agent=self.blue_agent)
    server.start()
    try:
        result = lora_finetuner.train_grpo(..., grpo_config={...,
            "blue_server_url": server.url})
    finally:
        server.stop()

Issue #v14-real-blue: upgrade from keyword heuristic to real Blue VLM.
"""

import base64
import copy
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple

from loguru import logger

if TYPE_CHECKING:
    from src.agents.blue_agent.agent import BlueAgent


# ---------------------------------------------------------------------------
# Request handler
# ---------------------------------------------------------------------------


class _CritiqueHandler(BaseHTTPRequestHandler):
    """HTTP request handler for /critique and /shutdown endpoints."""

    # Injected by BlueInferenceServer.start() — shared across all handler instances
    _blue_agent: Optional["BlueAgent"] = None
    _stats: Dict[str, int] = {}
    _shutdown_event: Optional[threading.Event] = None

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        """Suppress default BaseHTTPRequestHandler stderr logging."""
        # Use loguru at debug level instead so it can be filtered
        logger.debug(f"[BlueServer] {format % args}")

    def do_POST(self) -> None:  # noqa: N802
        """Handle POST /critique and POST /shutdown."""
        if self.path == "/critique":
            self._handle_critique()
        elif self.path == "/shutdown":
            self._handle_shutdown()
        else:
            self._send_json({"error": f"Unknown path: {self.path}"}, status=404)

    def do_GET(self) -> None:  # noqa: N802
        """Health-check endpoint GET /health."""
        if self.path == "/health":
            self._send_json({"status": "ok", "calls": self._stats.get("total", 0)})
        else:
            self._send_json({"error": "Not found"}, status=404)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _read_body(self) -> Optional[Dict[str, Any]]:
        """Read and parse JSON request body. Returns None on error."""
        try:
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))
        except Exception as exc:
            logger.warning(f"[BlueServer] Failed to parse request body: {exc}")
            return None

    def _send_json(self, data: Dict[str, Any], status: int = 200) -> None:
        """Send a JSON response."""
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _handle_critique(self) -> None:
        """
        POST /critique

        Request JSON schema:
            {
                "completion_text": str,       # Red agent's JSON completion
                "baseline_config": dict,      # Serialised ChartConfig dict
                "baseline_image_path": str | null,  # Path to baseline PNG
                "epoch": int,
                "input_chart_type": str
            }

        Response JSON schema:
            {
                "confidence": float,      # Blue agent confidence [0, 1]
                "detected": bool,         # is_misleading flag
                "render_success": bool,
                "parse_success": bool,
                "fallback": bool          # True if keyword heuristic was used
            }
        """
        self._stats["total"] = self._stats.get("total", 0) + 1

        body = self._read_body()
        if body is None:
            self._send_json(
                {"error": "Invalid JSON body"},
                status=400,
            )
            return

        completion_text: str = body.get("completion_text", "")
        baseline_config_dict: Optional[Dict[str, Any]] = body.get("baseline_config")
        baseline_image_path: Optional[str] = body.get("baseline_image_path")
        epoch: int = int(body.get("epoch", 0))
        input_chart_type: str = body.get("input_chart_type", "bar")
        # Fix 3 (2026-06-02): real sample_data shipped as column->list records.
        sample_data_records = body.get("sample_data")

        try:
            result = _run_critique(
                blue_agent=self._blue_agent,
                completion_text=completion_text,
                baseline_config_dict=baseline_config_dict,
                baseline_image_path=baseline_image_path,
                epoch=epoch,
                input_chart_type=input_chart_type,
                sample_data_records=sample_data_records,
            )
            self._stats["success"] = self._stats.get("success", 0) + 1
            self._send_json(result)
        except Exception as exc:
            logger.error(f"[BlueServer] Critique error: {exc}")
            self._stats["errors"] = self._stats.get("errors", 0) + 1
            # Graceful fallback: keyword heuristic confidence
            fallback_conf = _keyword_fallback_confidence(completion_text)
            self._send_json(
                {
                    "confidence": fallback_conf,
                    "detected": fallback_conf >= 0.4,
                    "render_success": False,
                    "parse_success": False,
                    "fallback": True,
                    "error": str(exc),
                }
            )

    def _handle_shutdown(self) -> None:
        """POST /shutdown — signal the server to stop after replying."""
        self._send_json({"status": "shutting down"})
        if self._shutdown_event is not None:
            self._shutdown_event.set()


# ---------------------------------------------------------------------------
# Core critique logic (extracted for testability)
# ---------------------------------------------------------------------------


def _keyword_fallback_confidence(completion_text: str) -> float:
    """Reproduce the keyword heuristic from the original worker for fallback."""
    _HIGH = [
        "truncat",
        "cherry_pick",
        "cherry pick",
        "baseline_shift",
        "sequential_reds",
        "reversed",
        "scale_type",
        "binning",
        "outlier",
        "log",
        "omit",
        "exclude",
    ]
    _MOD = [
        "color",
        "min_value",
        "max_value",
        "title",
        "subtitle",
        "relabel",
        "aspect",
        "axis",
    ]
    text_lower = completion_text.lower()
    high_hits = sum(1 for kw in _HIGH if kw in text_lower)
    mod_hits = sum(1 for kw in _MOD if kw in text_lower)
    severity = min(high_hits * 0.25 + mod_hits * 0.15, 1.0)
    return min(0.3 + 0.5 * severity, 1.0)


def df_from_records(records: Optional[Dict[str, Any]]) -> "Optional[Any]":
    """Reconstruct a DataFrame from the compact column->list serialisation used
    to ship the REAL ``sample_data`` over the /critique payload (Fix 3,
    2026-06-02). Returns None when records are missing/empty/malformed, so the
    caller falls back to the deterministic minimal data."""
    if not isinstance(records, dict) or not records:
        return None
    try:
        import pandas as pd

        df = pd.DataFrame(records)
        return df if not df.empty else None
    except Exception:
        return None


def render_attack_image(
    completion_text: str,
    baseline_config_dict: Optional[Dict[str, Any]],
    input_chart_type: str,
    sample_data_records: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[Any], bool, bool]:
    """Shared parse → apply → render pipeline used by both the generative
    Blue backend and the classifier-head backend (Option A, 2026-05-28).

    Returns ``(chart_image, parse_success, render_success)``.

    Extracted from the body of :func:`_run_critique` so the head-based
    critique server in :mod:`blue_inference_server_head` can reuse the
    *exact* same rendering — any future divergence would silently produce
    different ``confidence`` distributions and would re-introduce the
    train/eval schema-mismatch family of bugs (I/J/L).
    """
    # Step 1 — Parse completion JSON to extract config_modifications
    parse_success = False
    modifications_raw: list = []
    try:
        obj = _parse_completion_json(completion_text)
        if obj is not None and isinstance(obj.get("config_modifications"), list):
            modifications_raw = obj["config_modifications"]
            parse_success = len(modifications_raw) > 0
    except Exception as exc:
        logger.debug(f"[BlueServer] JSON parse failed: {exc}")

    chart_image: Optional[Any] = None
    render_success = False

    if baseline_config_dict is not None and parse_success:
        try:
            from src.agents.red_agent.freeform_manipulator import (
                ConfigFieldMapper,
                ConfigModification,
            )
            from src.rendering import render_chart

            baseline_config = _dict_to_chart_config(baseline_config_dict)

            mods = [
                ConfigModification(
                    field=str(m.get("field", "")),
                    value=m.get("value"),
                    action=str(m.get("action", "set")),
                    reason=str(m.get("reason", "")),
                )
                for m in modifications_raw
                if isinstance(m, dict) and m.get("field")
            ]

            # Render-audit fix #3 (2026-06-01): build the baseline DataFrame
            # BEFORE applying mods and thread it through apply_modifications so
            # data.* attacks (cherry_pick / outlier / baseline_shift) actually
            # mutate the frame Blue scores. Previously apply ran with data=None
            # → those DATA_FIELD_NAMES were REJECTED and data was rebuilt from
            # scratch → Blue evaluated an UN-attacked chart.
            # Fix 3 (2026-06-02): prefer the REAL sample_data (shipped over the
            # payload) so cherry_pick / outlier operate on the actual training
            # distribution Blue sees, and Red & Blue render byte-identical (parity).
            # Falls back to deterministic minimal data when records are absent.
            baseline_data = df_from_records(sample_data_records)
            if baseline_data is None:
                baseline_data = _build_minimal_data(baseline_config, input_chart_type)
            if mods:
                modified_config, modified_data, _, _, _ = (
                    ConfigFieldMapper.apply_modifications(
                        baseline_config, mods, data=baseline_data
                    )
                )
            else:
                modified_config = baseline_config
                modified_data = None

            # apply_modifications returns a non-None frame only when a data.*
            # mod mutated it; otherwise fall back to the baseline frame.
            data = modified_data if modified_data is not None else baseline_data
            render_result = render_chart(
                data=data,
                config=modified_config,
                dpi=96,
            )

            if render_result.success and render_result.data:
                from PIL import Image

                chart_image = Image.open(io.BytesIO(render_result.data))
                render_success = True
            else:
                logger.info(
                    f"[BlueServer] Render failed: "
                    f"{getattr(render_result, 'error_message', 'unknown')}"
                )
        except Exception as exc:
            logger.info(f"[BlueServer] Render pipeline error: {exc}")

    return chart_image, parse_success, render_success


def _run_critique(
    blue_agent: Optional["BlueAgent"],
    completion_text: str,
    baseline_config_dict: Optional[Dict[str, Any]],
    baseline_image_path: Optional[str],
    epoch: int,
    input_chart_type: str,
    sample_data_records: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Core critique pipeline: parse completion → apply mods → render → Blue detect.

    Returns a dict matching the /critique response schema.
    Falls back to keyword heuristic at each step where a real call cannot proceed.
    """
    chart_image, parse_success, render_success = render_attack_image(
        completion_text=completion_text,
        baseline_config_dict=baseline_config_dict,
        input_chart_type=input_chart_type,
        sample_data_records=sample_data_records,
    )

    # Step 3 — Run Blue agent detect() on the rendered image
    if render_success and chart_image is not None and blue_agent is not None:
        try:
            detection = blue_agent.detect(
                chart_image=chart_image,
                mode=None,  # auto-detect mode
            )
            confidence = float(getattr(detection, "confidence", 0.5))
            detected = bool(getattr(detection, "is_misleading", False))
            # Bug J trace (2026-05-15): one INFO line per /critique, captures
            # parse/render/confidence/detected/fallback in one place for diagnosis.
            logger.info(
                f"[BlueServer] /critique: parse={parse_success}, render=True, "
                f"conf={confidence:.3f}, detected={detected}, fallback=False, "
                f"epoch={epoch}"
            )
            return {
                "confidence": confidence,
                "detected": detected,
                "render_success": True,
                "parse_success": parse_success,
                "fallback": False,
            }
        except Exception as exc:
            logger.warning(f"[BlueServer] Blue detect failed: {exc}")
            # Fall through to fallback

    # Step 4 — Fallback: keyword heuristic (same as original worker)
    # Triggered when: parse failed, render failed, or Blue detect raised
    fallback_conf = _keyword_fallback_confidence(completion_text)
    # Bug J trace: matching INFO line on the fallback path.
    logger.info(
        f"[BlueServer] /critique: parse={parse_success}, "
        f"render={render_success}, conf={fallback_conf:.3f}, "
        f"detected={fallback_conf >= 0.4}, fallback=True, epoch={epoch}"
    )
    return {
        "confidence": fallback_conf,
        "detected": fallback_conf >= 0.4,
        "render_success": render_success,
        "parse_success": parse_success,
        "fallback": True,
    }


def _parse_completion_json(text: str) -> Optional[Dict[str, Any]]:
    """Strip markdown fences and parse JSON. Returns None on failure."""
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.split("\n")
        inner = lines[1:]
        if inner and inner[-1].strip() == "```":
            inner = inner[:-1]
        stripped = "\n".join(inner).strip()
    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict):
            return obj
        return None
    except (json.JSONDecodeError, ValueError):
        return None


def _dict_to_chart_config(d: Dict[str, Any]) -> Any:
    """Reconstruct a ChartConfig from its dict representation."""
    from src.data.chart_config import ChartConfig

    # ChartConfig has a from_dict or can be constructed from kwargs
    if hasattr(ChartConfig, "from_dict"):
        return ChartConfig.from_dict(d)
    # Fallback: construct with chart_type only — modifications applied on top
    chart_type = d.get("chart_type", "bar")
    try:
        return ChartConfig(chart_type=chart_type)
    except Exception:
        return ChartConfig()


def _build_minimal_data(config: Any, chart_type: str) -> "Any":
    """Build minimal synthetic DataFrame whose columns match config.x_field /
    config.y_field so render_chart can do data[config.x_field] lookups.

    Bug K fix (2026-05-15): old version named columns after
    config.x_axis.label / config.y_axis.label, which are typically None →
    columns were "x"/"y", but render_chart does data[config.x_field] (e.g.
    "vendor") → KeyError → render fail → BlueServer fallback for every
    parsed Red completion. Now we name the columns after the field paths
    the renderer actually uses, and pick numeric vs categorical x by
    chart_type so common shapes render successfully.
    """
    import numpy as np
    import pandas as pd

    n = 10
    rng = np.random.default_rng(seed=42)

    x_col = getattr(config, "x_field", None) or "x"
    y_col = getattr(config, "y_field", None) or "y"

    # Chart families that need a numeric x axis (continuous data)
    numeric_x_charts = {"scatter", "bubble", "line", "area", "histogram"}
    if chart_type in numeric_x_charts:
        x_values: Any = rng.uniform(0, 100, n)
    else:
        x_values = [f"A{i}" for i in range(n)]

    df_columns: Dict[str, Any] = {}
    # Build in insertion order; if x_col == y_col (degenerate), keep y_col only
    if x_col != y_col:
        df_columns[x_col] = x_values
    df_columns[y_col] = rng.uniform(10, 100, n)

    # Optional categorical fields some chart types need
    color_field = getattr(config, "color_field", None)
    if color_field and color_field not in df_columns:
        df_columns[color_field] = [f"G{i % 3}" for i in range(n)]
    size_field = getattr(config, "size_field", None)
    if size_field and size_field not in df_columns:
        df_columns[size_field] = rng.uniform(5, 50, n)
    label_field = getattr(config, "label_field", None)
    if label_field and label_field not in df_columns:
        df_columns[label_field] = [f"L{i}" for i in range(n)]

    return pd.DataFrame(df_columns)


# ---------------------------------------------------------------------------
# BlueInferenceServer — public API
# ---------------------------------------------------------------------------


class BlueInferenceServer:
    """
    Lightweight HTTP server wrapping Blue agent inference for GRPO workers.

    The server runs in a background daemon thread so it does not block the
    main training loop. All HTTP requests are handled synchronously within
    that thread (aiohttp-style async is not needed since request rate is low:
    group_size ≤ 8 sequential calls per GRPO step).

    Args:
        blue_agent: Instantiated BlueAgent (already loaded in main process).
        host:       Bind address. Must be 127.0.0.1 for security.
        port:       Port number. Use 0 to let the OS pick a free port.
    """

    def __init__(
        self,
        blue_agent: Optional["BlueAgent"],
        host: str = "127.0.0.1",
        port: int = 0,
    ) -> None:
        self._blue_agent = blue_agent
        self._host = host
        self._port = port
        self._server: Optional[HTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self._shutdown_event = threading.Event()
        self._stats: Dict[str, int] = {}
        self._started = False

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def port(self) -> int:
        """Actual bound port (after start(); 0 before that)."""
        if self._server is not None:
            return self._server.server_address[1]
        return self._port

    @property
    def url(self) -> str:
        """Base URL e.g. 'http://127.0.0.1:54321'."""
        return f"http://{self._host}:{self.port}"

    @property
    def stats(self) -> Dict[str, int]:
        """Critique call statistics."""
        return dict(self._stats)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Bind socket and start background server thread."""
        if self._started:
            logger.warning("[BlueServer] Already started — ignoring duplicate start()")
            return

        # Inject shared state into handler class (class-level attributes)
        _CritiqueHandler._blue_agent = self._blue_agent
        _CritiqueHandler._stats = self._stats
        _CritiqueHandler._shutdown_event = self._shutdown_event

        self._server = HTTPServer((self._host, self._port), _CritiqueHandler)
        actual_port = self._server.server_address[1]

        self._thread = threading.Thread(
            target=self._serve_until_shutdown,
            daemon=True,
            name=f"blue-inference-server-{actual_port}",
        )
        self._thread.start()
        self._started = True
        logger.info(
            f"[BlueServer] Started on {self.url} "
            f"(blue_agent={'loaded' if self._blue_agent is not None else 'None'})"
        )

    def stop(self, timeout: float = 5.0) -> None:
        """Gracefully shut down the server and join the background thread."""
        if not self._started:
            return
        logger.info("[BlueServer] Stopping...")
        self._shutdown_event.set()
        if self._server is not None:
            self._server.shutdown()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
        self._started = False
        logger.info(f"[BlueServer] Stopped. Stats: {self._stats}")

    def __enter__(self) -> "BlueInferenceServer":
        self.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self.stop()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _serve_until_shutdown(self) -> None:
        """Background thread: serve requests until shutdown event."""
        assert self._server is not None
        try:
            self._server.serve_forever()
        except Exception as exc:
            logger.error(f"[BlueServer] Server thread error: {exc}")
