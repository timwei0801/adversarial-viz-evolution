#!/usr/bin/env python3
"""Head-based critique server (Option A, 2026-05-29).

Sibling of :mod:`blue_inference_server` that scores Red completions using
the v25cls classifier head instead of the generative Blue LoRA. The HTTP
schema (``/critique``, ``/health``, ``/shutdown``) is identical so Red's
worker (``lora_subprocess_worker_grpo_red.py::_request_real_blue_critique``)
needs no changes.

Pipeline per ``/critique`` POST:
  1. Reuse :func:`blue_inference_server.render_attack_image` to parse the
     Red completion, apply ``ConfigModification``\\s and render an image.
  2. Run the frozen Qwen2.5-VL-7B vision encoder (4-bit, unsloth) on the
     rendered image to produce a (3584,) mean-pooled feature vector — same
     recipe as ``experiments/v25cls_extract_features.py``.
  3. Forward through :class:`MisleaderClassifierHead` to obtain a 28-dim
     sigmoid probability vector.
  4. Return ``{confidence = max(s), detected = confidence >= threshold,
     render_success, parse_success, fallback}``.

On render or encoder failure the server returns the same keyword-fallback
response as the generative path so Red workers never block.

See ``docs/analysis/2026-05-28-option-a-step0-design.md`` for the full
design memo.
"""

from __future__ import annotations

import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from loguru import logger

# Reuse all of the parse / apply / render plumbing from the generative
# server so the two backends produce byte-identical images on the same
# Red completion (avoids Bug I/J/L-class divergences).
from .blue_inference_server import (
    _keyword_fallback_confidence,
    render_attack_image,
)


# ---------------------------------------------------------------------------
# HTTP handler — mirrors blue_inference_server._CritiqueHandler structure
# ---------------------------------------------------------------------------

class _HeadCritiqueHandler(BaseHTTPRequestHandler):
    """HTTP handler that routes /critique to a head-scorer callable."""

    # Injected by HeadInferenceServer.start() — class-level (mirrors the
    # generative server's pattern).
    _scorer: Optional[Callable[..., Dict[str, Any]]] = None
    _stats: Dict[str, int] = {}
    _shutdown_event: Optional[threading.Event] = None

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        logger.debug(f"[HeadServer] {format % args}")

    def do_POST(self) -> None:  # noqa: N802
        if self.path == "/critique":
            self._handle_critique()
        elif self.path == "/shutdown":
            self._send_json({"status": "shutting down"})
            if self._shutdown_event is not None:
                self._shutdown_event.set()
        else:
            self._send_json({"error": f"Unknown path: {self.path}"}, status=404)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self._send_json(
                {"status": "ok", "calls": self._stats.get("total", 0)}
            )
        else:
            self._send_json({"error": "Not found"}, status=404)

    def _send_json(self, data: Dict[str, Any], status: int = 200) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_body(self) -> Optional[Dict[str, Any]]:
        try:
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))
        except Exception as exc:
            logger.warning(f"[HeadServer] Failed to parse request body: {exc}")
            return None

    def _handle_critique(self) -> None:
        self._stats["total"] = self._stats.get("total", 0) + 1

        body = self._read_body()
        if body is None:
            self._send_json({"error": "Invalid JSON body"}, status=400)
            return

        completion_text: str = body.get("completion_text", "")
        baseline_config_dict: Optional[Dict[str, Any]] = body.get("baseline_config")
        epoch: int = int(body.get("epoch", 0))
        input_chart_type: str = body.get("input_chart_type", "bar")

        # Access via the class (NOT self.) to avoid Python's descriptor
        # protocol auto-binding the callable as a method (which would
        # silently inject the handler instance as a positional self arg
        # and break the keyword-only signature of the scorer closure).
        scorer = type(self)._scorer
        if scorer is None:
            logger.error("[HeadServer] _scorer not injected — fallback")
            self._stats["errors"] = self._stats.get("errors", 0) + 1
            fb = _keyword_fallback_confidence(completion_text)
            self._send_json({
                "confidence": fb,
                "detected": fb >= 0.4,
                "render_success": False,
                "parse_success": False,
                "fallback": True,
                "error": "scorer_missing",
            })
            return

        try:
            result = scorer(
                completion_text=completion_text,
                baseline_config_dict=baseline_config_dict,
                input_chart_type=input_chart_type,
                epoch=epoch,
            )
            self._stats["success"] = self._stats.get("success", 0) + 1
            self._send_json(result)
        except Exception as exc:
            logger.error(f"[HeadServer] Scorer error: {exc!r}")
            self._stats["errors"] = self._stats.get("errors", 0) + 1
            fb = _keyword_fallback_confidence(completion_text)
            self._send_json({
                "confidence": fb,
                "detected": fb >= 0.4,
                "render_success": False,
                "parse_success": False,
                "fallback": True,
                "error": str(exc),
            })


# ---------------------------------------------------------------------------
# HeadInferenceServer
# ---------------------------------------------------------------------------

class HeadInferenceServer:
    """HTTP server that scores Red attacks via the v25cls classifier head.

    Loads the frozen Qwen2.5-VL-7B vision encoder (4-bit, unsloth) and the
    :class:`MisleaderClassifierHead` checkpoint at construction. The model
    objects stay resident in GPU memory for the lifetime of the server;
    ``stop()`` releases them.

    Args:
        head_checkpoint_path: Path to a .pt file containing ``head_state_dict``
            + ``hidden_dim`` + ``mlp_dim`` keys (matches the schema used by
            ``experiments/v25cls_train_head.py``).
        encoder_model_id: HF / unsloth identifier for the frozen vision
            backbone. Defaults to the same 4-bit checkpoint v25cls trained on.
        detection_threshold: Cutoff applied to ``confidence = max(s)`` to
            populate the ``detected`` boolean in the response (matches Red
            worker default ``0.4``).
        host / port: HTTP bind address. ``port=0`` lets the OS choose.
        gpu_id: CUDA device index to load the encoder + head on. ``None``
            uses ``CUDA_VISIBLE_DEVICES`` default. When set, this method
            mutates ``CUDA_VISIBLE_DEVICES`` IF AND ONLY IF unsloth has
            not yet been imported in this process; otherwise it logs a
            warning. (We rely on the trainer launcher to pre-set the env.)
    """

    def __init__(
        self,
        head_checkpoint_path: str,
        encoder_model_id: str = "unsloth/Qwen2.5-VL-7B-Instruct-unsloth-bnb-4bit",
        encoder_adapter_path: Optional[str] = None,
        detection_threshold: float = 0.4,
        host: str = "127.0.0.1",
        port: int = 0,
        gpu_id: Optional[int] = None,
    ) -> None:
        self._head_checkpoint_path = str(Path(head_checkpoint_path).resolve())
        if not Path(self._head_checkpoint_path).exists():
            raise FileNotFoundError(
                f"head_checkpoint_path does not exist: {self._head_checkpoint_path}"
            )
        self._encoder_model_id = encoder_model_id
        # Option A Step 3 (做法1): optional vision-tower LoRA adapter on the
        # encoder. When set, the encoder is loaded from the adapter dir
        # (Unsloth loads base + applies the saved LoRA) and the forward runs
        # under bf16 autocast (the fp32 LoRA path otherwise collides with the
        # bf16 base merger weights). When None the behaviour is byte-identical
        # to Step 1/2 (frozen base, no autocast).
        self._encoder_adapter_path = (
            str(Path(encoder_adapter_path).resolve()) if encoder_adapter_path else None
        )
        if self._encoder_adapter_path and not Path(self._encoder_adapter_path).exists():
            raise FileNotFoundError(
                f"encoder_adapter_path does not exist: {self._encoder_adapter_path}"
            )
        self._use_autocast = self._encoder_adapter_path is not None
        self._detection_threshold = float(detection_threshold)
        self._host = host
        self._port = port
        self._gpu_id = gpu_id

        # Loaded by start()
        self._encoder: Any = None
        self._processor: Any = None
        self._chat_template: Optional[str] = None
        self._head: Any = None
        self._device: Any = None

        self._server: Optional[HTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self._shutdown_event = threading.Event()
        self._stats: Dict[str, int] = {}
        self._started = False

    @property
    def port(self) -> int:
        if self._server is not None:
            return self._server.server_address[1]
        return self._port

    @property
    def url(self) -> str:
        return f"http://{self._host}:{self.port}"

    @property
    def stats(self) -> Dict[str, int]:
        return dict(self._stats)

    @property
    def detection_threshold(self) -> float:
        return self._detection_threshold

    @property
    def device(self) -> Any:
        """Torch device the head + encoder live on (None before start())."""
        return self._device

    @property
    def head(self) -> Any:
        """Underlying ``MisleaderClassifierHead`` (None before start())."""
        return self._head

    def _autocast_ctx(self):
        """bf16 autocast context when a vision LoRA is attached.

        With a LoRA the adapter path is fp32 and would collide with the bf16
        base merger weights; autocast resolves it (and matches the Step 3
        training recipe). When no adapter is set this is a no-op, so the Step
        1/2 frozen-base forward stays byte-identical.
        """
        import contextlib
        import torch
        if self._use_autocast:
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    # ------------------------------------------------------------------
    # Step 2 (online BCE training): in-process gradient updates
    # ------------------------------------------------------------------

    def extract_features_from_images(
        self,
        image_paths: list,
    ) -> Any:
        """Run the frozen encoder on a list of image paths; return (N, hidden_dim)
        mean-pooled feature tensor on the head's device.

        Mirrors ``experiments/v25cls_extract_features.py`` exactly so the
        online-extracted Red features are distributionally consistent with
        the cached Misviz features the head was SFT'd on.
        """
        if self._encoder is None or self._processor is None:
            raise RuntimeError("HeadInferenceServer not started — call .start() first")

        import torch
        from PIL import Image

        feats = []
        for p in image_paths:
            image = Image.open(p).convert("RGB")
            inputs = self._processor(
                text=[self._chat_template],
                images=[image],
                return_tensors="pt",
                padding=True,
            ).to(self._device)
            with torch.no_grad(), self._autocast_ctx():
                out = self._encoder(
                    **inputs,
                    output_hidden_states=True,
                    return_dict=True,
                )
                pooled = out.hidden_states[-1].mean(dim=1).float()  # (1, hidden_dim)
            feats.append(pooled.squeeze(0))
        return torch.stack(feats, dim=0)

    def train_step(
        self,
        features: Any,
        targets: Any,
        lr: float = 1e-4,
        weight_decay: float = 1e-4,
        pos_weight: Any = None,
    ) -> dict:
        """Single BCEWithLogitsLoss gradient step on the head.

        Args:
            features: ``(N, hidden_dim)`` tensor.
            targets:  ``(N, N_TYPES)`` tensor of {0, 1}.
            lr: learning rate for the one-step AdamW update.
            weight_decay: AdamW weight decay.
            pos_weight: optional per-class positive weight (passed to
                ``nn.BCEWithLogitsLoss``). When None, uniform BCE is used.

        Returns:
            Dict with ``loss``, ``n_samples``, ``grad_norm``.

        Notes:
            - This builds a *fresh* AdamW each call. That mirrors GRPO's
              one-step-per-epoch contract and keeps the optimizer state
              from drifting across very different batches (Red attacks
              vs Misviz mix). If we later want EMA / persistent state,
              wire it through ``self._optimizer``.
            - Single-threaded: callers must not interleave /critique
              requests with this method (the dual-GRPO loop runs them
              strictly sequentially).
        """
        if self._head is None:
            raise RuntimeError("HeadInferenceServer not started — call .start() first")

        import torch
        from torch import nn

        head = self._head
        device = self._device

        features = features.to(device)
        targets = targets.to(device)

        head.train()
        if pos_weight is not None:
            loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))
        else:
            loss_fn = nn.BCEWithLogitsLoss()

        optimizer = torch.optim.AdamW(
            head.parameters(), lr=lr, weight_decay=weight_decay
        )
        optimizer.zero_grad()
        logits = head.forward_logits(features)
        loss = loss_fn(logits, targets)
        loss.backward()
        grad_norm = float(
            sum(
                p.grad.detach().pow(2).sum().item()
                for p in head.parameters()
                if p.grad is not None
            )
            ** 0.5
        )
        optimizer.step()
        head.eval()

        return {
            "loss": float(loss.detach().item()),
            "n_samples": int(features.shape[0]),
            "grad_norm": grad_norm,
        }

    def save_head(self, path: str) -> None:
        """Save the current head state dict + meta to ``path``.

        Same schema as ``v25cls_train_head.py`` writes — re-loadable by
        the existing eval scripts (``v25cls_eval.py``) and by
        ``HeadInferenceServer`` itself if needed for a process restart.
        """
        if self._head is None:
            raise RuntimeError("HeadInferenceServer not started — call .start() first")

        import torch

        out = {
            "head_state_dict": self._head.state_dict(),
            "hidden_dim": self._head.hidden_dim,
            "mlp_dim": self._head.mlp_dim,
            "p_dropout": getattr(self._head.dropout, "p", 0.1),
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(out, path)
        logger.info(f"[HeadServer] Saved head checkpoint → {path}")

    def eval_on_cached_features(
        self,
        features: Any,
        actuals: Any,
        threshold: float = 0.5,
    ) -> dict:
        """Run head forward on a (N, hidden_dim) feature tensor and compute
        binary balanced accuracy / Youden J / per-class score distribution.

        Used for the per-epoch quick-eval hook. Mirrors
        ``v25cls_train_head.evaluate_head`` (kept duplicated here so the
        server is self-contained and doesn't import from experiments/).
        """
        if self._head is None:
            raise RuntimeError("HeadInferenceServer not started — call .start() first")

        import torch
        import numpy as np

        head = self._head
        head.eval()
        with torch.no_grad():
            probs = head.forward(features.to(self._device)).cpu()
        max_scores = probs.max(dim=1).values
        pred_bin = (max_scores >= threshold).to(torch.int64)
        actual_bin = actuals.to(torch.int64).cpu()
        tp = int(((pred_bin == 1) & (actual_bin == 1)).sum())
        fp = int(((pred_bin == 1) & (actual_bin == 0)).sum())
        tn = int(((pred_bin == 0) & (actual_bin == 0)).sum())
        fn = int(((pred_bin == 0) & (actual_bin == 1)).sum())
        n_pos = tp + fn
        n_neg = tn + fp
        recall = tp / n_pos if n_pos > 0 else 0.0
        fpr = fp / n_neg if n_neg > 0 else 0.0
        balacc = (recall + 1 - fpr) / 2
        ys = recall - fpr
        max_np = max_scores.numpy()
        middle_frac = float(((max_np >= 0.2) & (max_np < 0.7)).sum() / max(1, len(max_np)))
        return {
            "balacc": balacc,
            "youden_j": ys,
            "recall": recall,
            "fpr": fpr,
            "precision": tp / (tp + fp) if (tp + fp) > 0 else 0.0,
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "max_score_mean": float(max_scores.mean()),
            "max_score_std": float(max_scores.std()),
            "max_score_middle_frac": middle_frac,
            "n_samples": int(features.shape[0]),
            "threshold": float(threshold),
        }

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _load_models(self) -> None:
        """Load the frozen vision encoder + classifier head onto GPU."""
        if self._gpu_id is not None:
            os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(self._gpu_id))

        import torch
        from unsloth import FastVisionModel

        from src.agents.blue_agent.classifier_head import (
            MisleaderClassifierHead,
        )

        src = self._encoder_adapter_path or self._encoder_model_id
        logger.info(
            f"[HeadServer] Loading encoder {src!r} "
            f"(4-bit, gpu_id={self._gpu_id}, "
            f"vision_lora={'yes' if self._encoder_adapter_path else 'no'})..."
        )
        model, processor = FastVisionModel.from_pretrained(
            src,
            load_in_4bit=True,
            use_gradient_checkpointing="unsloth",
        )
        if self._encoder_adapter_path:
            n_lora = sum(
                p.numel() for n, p in model.named_parameters() if "lora" in n.lower()
            )
            if n_lora == 0:
                raise RuntimeError(
                    "encoder_adapter_path set but NO LoRA params attached: "
                    f"{self._encoder_adapter_path}"
                )
            logger.info(f"[HeadServer] vision LoRA attached: {n_lora:,} params")
            try:
                FastVisionModel.for_inference(model)
            except Exception as exc:  # pragma: no cover - best effort
                logger.warning(f"[HeadServer] for_inference failed (continuing): {exc!r}")
        model.eval()
        self._encoder = model
        self._processor = processor
        self._device = model.device

        user_msg = [
            {"role": "user", "content": [
                {"type": "image"},
                {"type": "text", "text": "Describe this chart."},
            ]}
        ]
        self._chat_template = processor.apply_chat_template(
            user_msg, add_generation_prompt=True
        )

        logger.info(
            f"[HeadServer] Loading head checkpoint {self._head_checkpoint_path!r}..."
        )
        blob = torch.load(
            self._head_checkpoint_path, weights_only=False, map_location="cpu"
        )
        head = MisleaderClassifierHead(
            hidden_dim=blob["hidden_dim"],
            mlp_dim=blob["mlp_dim"],
            p_dropout=blob.get("p_dropout", 0.1),
        )
        head.load_state_dict(blob["head_state_dict"])
        head.eval()
        head.to(self._device)
        self._head = head

        logger.info(
            f"[HeadServer] Models ready on {self._device}: "
            f"encoder={type(model).__name__} "
            f"head(hidden_dim={blob['hidden_dim']}, mlp_dim={blob['mlp_dim']}, "
            f"n_types={head.N_TYPES})"
        )

    def _score_callable(self) -> Callable[..., Dict[str, Any]]:
        """Build the scorer closure handed to the HTTP handler.

        Heavy refs (encoder, processor, head) live on ``self``; the closure
        captures ``self`` only.
        """
        threshold = self._detection_threshold

        def _scorer(
            *,
            completion_text: str,
            baseline_config_dict: Optional[Dict[str, Any]],
            input_chart_type: str,
            epoch: int,
        ) -> Dict[str, Any]:
            chart_image, parse_success, render_success = render_attack_image(
                completion_text=completion_text,
                baseline_config_dict=baseline_config_dict,
                input_chart_type=input_chart_type,
            )

            if not render_success or chart_image is None:
                fb = _keyword_fallback_confidence(completion_text)
                logger.info(
                    f"[HeadServer] /critique: parse={parse_success}, "
                    f"render={render_success}, conf={fb:.3f}, "
                    f"detected={fb >= threshold}, fallback=True, "
                    f"epoch={epoch} (no image to score)"
                )
                return {
                    "confidence": fb,
                    "detected": fb >= threshold,
                    "render_success": render_success,
                    "parse_success": parse_success,
                    "fallback": True,
                }

            import torch
            try:
                inputs = self._processor(
                    text=[self._chat_template],
                    images=[chart_image],
                    return_tensors="pt",
                    padding=True,
                ).to(self._device)
                with torch.no_grad(), self._autocast_ctx():
                    out = self._encoder(
                        **inputs,
                        output_hidden_states=True,
                        return_dict=True,
                    )
                    pooled = out.hidden_states[-1].mean(dim=1).float()
                    probs = self._head.forward(pooled).squeeze(0).cpu()
                max_idx = int(probs.argmax().item())
                confidence = float(probs[max_idx].item())
                top_type = self._head.type_names[max_idx]
                logger.info(
                    f"[HeadServer] /critique: parse={parse_success}, "
                    f"render=True, conf={confidence:.3f}, "
                    f"top_type={top_type}, detected={confidence >= threshold}, "
                    f"fallback=False, epoch={epoch}"
                )
                return {
                    "confidence": confidence,
                    "detected": confidence >= threshold,
                    "render_success": True,
                    "parse_success": parse_success,
                    "fallback": False,
                    "top_type": top_type,
                }
            except Exception as exc:
                logger.warning(f"[HeadServer] head scoring failed: {exc!r}")
                fb = _keyword_fallback_confidence(completion_text)
                return {
                    "confidence": fb,
                    "detected": fb >= threshold,
                    "render_success": render_success,
                    "parse_success": parse_success,
                    "fallback": True,
                    "error": str(exc),
                }

        return _scorer

    def start(self) -> None:
        if self._started:
            logger.warning("[HeadServer] Already started — ignoring duplicate start()")
            return

        if self._encoder is None or self._head is None:
            self._load_models()

        _HeadCritiqueHandler._scorer = self._score_callable()
        _HeadCritiqueHandler._stats = self._stats
        _HeadCritiqueHandler._shutdown_event = self._shutdown_event

        self._server = HTTPServer((self._host, self._port), _HeadCritiqueHandler)
        actual_port = self._server.server_address[1]

        self._thread = threading.Thread(
            target=self._serve_until_shutdown,
            daemon=True,
            name=f"head-inference-server-{actual_port}",
        )
        self._thread.start()
        self._started = True
        logger.info(
            f"[HeadServer] Started on {self.url} "
            f"head={Path(self._head_checkpoint_path).name} "
            f"threshold={self._detection_threshold}"
        )

    def stop(self, timeout: float = 5.0) -> None:
        if not self._started:
            return
        logger.info("[HeadServer] Stopping...")
        self._shutdown_event.set()
        if self._server is not None:
            self._server.shutdown()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
        self._started = False
        # Free GPU memory (encoder + head). Best-effort; if torch isn't
        # imported here we silently let the GC handle it later.
        try:
            import torch
            self._encoder = None
            self._head = None
            self._processor = None
            torch.cuda.empty_cache()
        except Exception:
            pass
        logger.info(f"[HeadServer] Stopped. Stats: {self._stats}")

    def __enter__(self) -> "HeadInferenceServer":
        self.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self.stop()

    def _serve_until_shutdown(self) -> None:
        assert self._server is not None
        try:
            self._server.serve_forever()
        except Exception as exc:
            logger.error(f"[HeadServer] Server thread error: {exc}")


__all__ = ["HeadInferenceServer"]
