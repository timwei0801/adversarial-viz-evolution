#!/usr/bin/env python3
"""Critic image-scoring HTTP API for the showcase site.

Exposes ONE thing the showcase needs that the training-time
:class:`HeadInferenceServer` doesn't: score an *arbitrary uploaded PNG*
(not a chart config) and return P(mis).

Endpoints (all CORS-enabled so the file:// / localhost showcase can call them):
    GET  /health         -> {"status":"ok","mode":"real|fake","calls":N}
    POST /predict-image  -> multipart form field "file" (PNG/JPG)
                            returns {p_mis, detected, top_type, per_type, top_k, mode}
    OPTIONS *            -> CORS preflight

Two modes, same wire format:
  * real (default, needs a CUDA GPU): loads the frozen Qwen2.5-VL encoder +
    the 28-way classifier head and runs the exact scoring recipe used in
    src/training/blue_inference_server_head.py (encoder hidden_states[-1] mean-
    pooled -> head -> sigmoid -> max = P(mis)).
  * fake (--fake, no GPU): returns a deterministic pseudo-score derived from
    the image bytes, so the API contract / CORS / upload flow / front-end wiring
    can be validated on a machine without a GPU. NOT a real prediction.

Stdlib only (http.server) — no FastAPI/uvicorn dependency, matching the existing
HeadInferenceServer. Run on the GPU server:

    CUDA_VISIBLE_DEVICES=0 \
    /path/to/python scripts/critic_api.py \
        --head outputs/exp25grpo_step2_pilot/head_checkpoints/head_ep9.pt \
        --host 0.0.0.0 --port 8077

Local API smoke test (no GPU):

    python scripts/critic_api.py --fake --port 8077
"""
from __future__ import annotations

import argparse
import cgi
import hashlib
import io
import json
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# 28 misleader type names, stable order (mirrors MisleaderType / the head).
# Hard-coded so fake mode needs no torch import; verified against the head at
# startup in real mode.
TYPE_NAMES: List[str] = [
    "truncated_axis",
    "inverted_axis",
    "dual_axis_manipulation",
    "non_linear_scale",
    "inconsistent_intervals",
    "missing_axis_labels",
    "aspect_ratio_distortion",
    "3d_distortion",
    "area_size_manipulation",
    "perspective_distortion",
    "bubble_size_scaling",
    "cherry_picking",
    "binning_manipulation",
    "aggregation_deception",
    "outlier_hiding",
    "baseline_manipulation",
    "color_manipulation",
    "misleading_annotation",
    "chart_type_mismatch",
    "legend_manipulation",
    "correlation_causation",
    "context_omission",
    "framing_bias",
    "comparison_distortion",
    "misrepresentation",
    "concealed_uncertainty",
    "missing_normalization",
    "cumulative_misuse",
]


# --------------------------------------------------------------------------- #
# Scorer backends
# --------------------------------------------------------------------------- #
class Scorer:
    """Common interface: score(png_bytes) -> evidence dict."""

    mode = "base"

    def score(self, png_bytes: bytes) -> Dict[str, Any]:  # pragma: no cover
        raise NotImplementedError


class FakeScorer(Scorer):
    """Deterministic pseudo-scores from image bytes — for API testing only."""

    mode = "fake"

    def score(self, png_bytes: bytes) -> Dict[str, Any]:
        # deterministic per-image: hash -> 28 pseudo-probs
        h = hashlib.sha256(png_bytes).digest()
        probs = [(h[i % len(h)] / 255.0) ** 1.5 for i in range(len(TYPE_NAMES))]
        return _build_evidence(probs, threshold=0.232, mode=self.mode)


class RealScorer(Scorer):
    """Frozen Qwen2.5-VL encoder + 28-way head. Requires a CUDA GPU."""

    mode = "real"

    def __init__(
        self,
        head_path: str,
        encoder_id: str,
        adapter_path: Optional[str],
        threshold: float,
    ) -> None:
        self.threshold = threshold
        import torch
        from unsloth import FastVisionModel
        from src.agents.blue_agent.classifier_head import MisleaderClassifierHead

        self._torch = torch
        src = adapter_path or encoder_id
        print(f"[critic_api] loading encoder {src!r} (4-bit)...", flush=True)
        model, processor = FastVisionModel.from_pretrained(
            src,
            load_in_4bit=True,
            use_gradient_checkpointing="unsloth",
        )
        if adapter_path:
            try:
                FastVisionModel.for_inference(model)
            except Exception as exc:  # pragma: no cover
                print(
                    f"[critic_api] for_inference failed (continuing): {exc!r}",
                    flush=True,
                )
        model.eval()
        self._model = model
        self._processor = processor
        self._device = model.device
        self._use_autocast = adapter_path is not None
        self._chat_template = processor.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": "Describe this chart."},
                    ],
                }
            ],
            add_generation_prompt=True,
        )
        print(f"[critic_api] loading head {head_path!r}...", flush=True)
        blob = torch.load(head_path, weights_only=False, map_location="cpu")
        head = MisleaderClassifierHead(
            hidden_dim=blob["hidden_dim"],
            mlp_dim=blob["mlp_dim"],
            p_dropout=blob.get("p_dropout", 0.1),
        )
        head.load_state_dict(blob["head_state_dict"])
        head.eval()
        head.to(self._device)
        self._head = head
        # sanity: the head's type order must match our wire order
        if list(head.type_names) != TYPE_NAMES:
            print(
                "[critic_api] WARNING: head type order differs from wire order; "
                "using head order for per_type keys.",
                flush=True,
            )
        self._type_names = list(head.type_names)
        print(f"[critic_api] ready on {self._device}", flush=True)

    def score(self, png_bytes: bytes) -> Dict[str, Any]:
        from PIL import Image

        torch = self._torch
        image = Image.open(io.BytesIO(png_bytes)).convert("RGB")
        inputs = self._processor(
            text=[self._chat_template],
            images=[image],
            return_tensors="pt",
            padding=True,
        ).to(self._device)
        ctx = (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if self._use_autocast
            else _nullcontext()
        )
        with torch.no_grad(), ctx:
            out = self._model(**inputs, output_hidden_states=True, return_dict=True)
            pooled = out.hidden_states[-1].mean(dim=1).float()
            probs = self._head.forward(pooled).squeeze(0).cpu().tolist()
        return _build_evidence(
            probs, threshold=self.threshold, mode=self.mode, type_names=self._type_names
        )


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


def _build_evidence(
    probs: List[float],
    *,
    threshold: float,
    mode: str,
    type_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    names = type_names or TYPE_NAMES
    pairs: List[Tuple[str, float]] = sorted(
        zip(names, (float(p) for p in probs)),
        key=lambda kv: kv[1],
        reverse=True,
    )
    p_mis = pairs[0][1] if pairs else 0.0
    return {
        "p_mis": round(p_mis, 4),
        "detected": bool(p_mis >= threshold),
        "threshold": threshold,
        "top_type": pairs[0][0] if pairs else None,
        "top_k": [[n, round(p, 4)] for n, p in pairs[:5]],
        "per_type": {n: round(p, 4) for n, p in zip(names, probs)},
        "mode": mode,
    }


# --------------------------------------------------------------------------- #
# HTTP layer
# --------------------------------------------------------------------------- #
SCORER: Optional[Scorer] = None
STATS = {"calls": 0}
MAX_BYTES = 12 * 1024 * 1024  # 12 MB upload cap

# Per-IP sliding-window rate limit for POST /predict-image (public deployment).
# Generous enough for interactive demo use; blocks bulk abuse of the GPU.
RATE_LIMIT_MAX = 30  # requests
RATE_LIMIT_WINDOW = 60.0  # seconds
_RATE: Dict[str, deque] = {}
_RATE_LOCK = threading.Lock()


def _rate_limited(ip: str) -> bool:
    """True if `ip` exceeded RATE_LIMIT_MAX POSTs in the last window."""
    now = time.monotonic()
    with _RATE_LOCK:
        dq = _RATE.setdefault(ip, deque())
        while dq and now - dq[0] > RATE_LIMIT_WINDOW:
            dq.popleft()
        if len(dq) >= RATE_LIMIT_MAX:
            return True
        dq.append(now)
        # opportunistic cleanup so the map cannot grow unboundedly
        if len(_RATE) > 4096:
            for k in [k for k, v in _RATE.items() if not v][:2048]:
                _RATE.pop(k, None)
        return False


class Handler(BaseHTTPRequestHandler):
    def _cors(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def _json(self, obj: Dict[str, Any], status: int = 200) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self._cors()
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        if self.path.split("?")[0] == "/health":
            self._json(
                {
                    "status": "ok",
                    "mode": SCORER.mode if SCORER else "none",
                    "calls": STATS["calls"],
                }
            )
        else:
            self._json({"error": "not found"}, 404)

    def _client_ip(self) -> str:
        """Real client IP — honours X-Forwarded-For set by the reverse proxy."""
        fwd = self.headers.get("X-Forwarded-For", "")
        if fwd:
            return fwd.split(",")[0].strip()
        return self.client_address[0]

    def do_POST(self) -> None:  # noqa: N802
        if self.path.split("?")[0] != "/predict-image":
            self._json({"error": "not found"}, 404)
            return
        if _rate_limited(self._client_ip()):
            self._json({"error": "rate limited — try again in a minute"}, 429)
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            if length <= 0 or length > MAX_BYTES:
                self._json({"error": f"bad content length ({length})"}, 400)
                return
            ctype = self.headers.get("Content-Type", "")
            png = self._read_file_bytes(ctype, length)
            if not png:
                self._json({"error": "no image in request"}, 400)
                return
            result = SCORER.score(png)
            STATS["calls"] += 1
            self._json(result)
        except Exception as exc:  # pragma: no cover - defensive
            self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)

    def _read_file_bytes(self, ctype: str, length: int) -> Optional[bytes]:
        """Pull raw image bytes from either multipart/form-data or a raw body."""
        if ctype.startswith("multipart/form-data"):
            env = {
                "REQUEST_METHOD": "POST",
                "CONTENT_TYPE": ctype,
                "CONTENT_LENGTH": str(length),
            }
            form = cgi.FieldStorage(
                fp=self.rfile, headers=self.headers, environ=env, keep_blank_values=True
            )
            for key in ("file", "image", "upload"):
                if key in form:
                    item = form[key]
                    return item.file.read() if item.file else (item.value or None)
            return None
        # raw body (e.g. fetch with body: blob)
        return self.rfile.read(length) or None

    def log_message(self, *args) -> None:  # quieter logs
        return


def main() -> int:
    ap = argparse.ArgumentParser(description="Critic image-scoring API")
    ap.add_argument(
        "--head",
        default="outputs/exp25grpo_step2_pilot/head_checkpoints/head_ep9.pt",
        help="path to the head checkpoint (real mode)",
    )
    ap.add_argument(
        "--encoder", default="unsloth/Qwen2.5-VL-7B-Instruct-unsloth-bnb-4bit"
    )
    ap.add_argument("--adapter", default=None, help="optional vision-LoRA adapter dir")
    ap.add_argument(
        "--threshold",
        type=float,
        default=0.232,
        help="P(mis) detection threshold (Misviz best-Youden B)",
    )
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8077)
    ap.add_argument(
        "--fake",
        action="store_true",
        help="no-GPU fake scorer for API/CORS/front-end testing",
    )
    args = ap.parse_args()

    global SCORER
    if args.fake:
        print(
            "[critic_api] FAKE mode — pseudo-scores, NOT real predictions.", flush=True
        )
        SCORER = FakeScorer()
    else:
        head = Path(args.head)
        if not head.exists():
            print(
                f"[critic_api] head checkpoint not found: {head}\n"
                f"            (use --fake for a no-GPU API test)",
                file=sys.stderr,
            )
            return 2
        SCORER = RealScorer(str(head), args.encoder, args.adapter, args.threshold)

    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    print(
        f"[critic_api] listening on http://{args.host}:{args.port} (mode={SCORER.mode})",
        flush=True,
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[critic_api] shutting down.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
