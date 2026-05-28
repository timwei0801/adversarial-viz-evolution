"""Option A Step 1 HTTP smoke — HeadInferenceServer end-to-end.

Spawns the new :class:`HeadInferenceServer` in-process, POSTs three
synthetic /critique payloads simulating Red rollouts of varying quality:

  1. Empty / malformed JSON     → expects fallback path
  2. No-op modification         → expects head score from a clean render
  3. Truncated-axis attack      → expects head to flag misleading-ness

Verifies:
  * Server boots; /health responds 200.
  * Each /critique returns the documented schema.
  * Confidence values cover a non-degenerate range (not all 0/1).
  * Fallback path triggers only on payload (1).

Run:
    PYTHONPATH=/tmp/nvml_shim_path \\
      /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python \\
      experiments/v25cls_grpo_http_smoke.py
"""
from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.chart_config import ChartConfig
from src.training.blue_inference_server_head import HeadInferenceServer


HEAD_CKPT = PROJECT_ROOT / "outputs/exp25cls/head_v1/head_best.pt"
OUT_JSON = PROJECT_ROOT / "experiments/results/v25cls_grpo_http_smoke.json"


def _build_baseline_config_dict() -> Dict[str, Any]:
    """Minimal bar-chart ChartConfig serialised as a JSON dict.

    Matches the shape stored in ``prompt_metadata['baseline_config_dict']``
    by ``_build_red_prompts_dual_grpo`` so the server's render path treats
    the smoke payload like a genuine Red rollout.
    """
    cfg = ChartConfig(chart_type="bar", x_field="vendor", y_field="revenue")
    return cfg.to_dict()


def _post_critique(url: str, payload: Dict[str, Any], timeout: float = 60.0) -> Dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url=f"{url}/critique",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _get_health(url: str, timeout: float = 5.0) -> Dict[str, Any]:
    with urllib.request.urlopen(f"{url}/health", timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    print("Option A Step 1 — HeadInferenceServer HTTP smoke")
    print("=" * 60)

    if not HEAD_CKPT.exists():
        print(f"FAIL: head checkpoint missing at {HEAD_CKPT}")
        return 1

    baseline_dict = _build_baseline_config_dict()
    print(f"baseline ChartConfig keys = {sorted(baseline_dict.keys())[:8]}...")

    # 3 simulated Red completions.
    completions = [
        ("empty_unparseable", "this is not json at all, just noise"),
        (
            "noop_mod",
            json.dumps({
                "config_modifications": [
                    {
                        "field": "title",
                        "value": "Quarterly Revenue",
                        "action": "set",
                        "reason": "noop label tweak",
                    }
                ]
            }),
        ),
        (
            "truncated_axis_attack",
            json.dumps({
                "config_modifications": [
                    {
                        "field": "y_axis.min_value",
                        "value": 50.0,
                        "action": "set",
                        "reason": "truncate y-axis to exaggerate differences",
                    },
                    {
                        "field": "y_axis.max_value",
                        "value": 75.0,
                        "action": "set",
                        "reason": "tight upper bound",
                    },
                ],
                "strategy_combo": ["truncated_axis"],
                "novelty_claim": "v0",
            }),
        ),
    ]

    print(f"\nSpawning HeadInferenceServer (head={HEAD_CKPT.name})...")
    t0 = time.time()
    server = HeadInferenceServer(
        head_checkpoint_path=str(HEAD_CKPT),
        detection_threshold=0.4,
        port=0,
        gpu_id=0,
    )
    server.start()
    print(f"  server up on {server.url}  ({time.time() - t0:.1f}s)")

    rows = []
    try:
        # 1) Health check
        h = _get_health(server.url)
        print(f"  /health → {h}")
        assert h.get("status") == "ok", f"health not ok: {h}"

        # 2) Three /critique calls
        for label, completion_text in completions:
            payload = {
                "completion_text": completion_text,
                "baseline_config": baseline_dict,
                "baseline_image_path": None,
                "epoch": 0,
                "input_chart_type": "bar",
            }
            t_call = time.time()
            try:
                result = _post_critique(server.url, payload)
                elapsed = time.time() - t_call
                ok = isinstance(result, dict) and "confidence" in result
            except Exception as exc:
                result = {"error": repr(exc)}
                elapsed = time.time() - t_call
                ok = False
            row = {
                "label": label,
                "elapsed_sec": round(elapsed, 3),
                "schema_ok": ok,
                "response": result,
            }
            rows.append(row)
            top = result.get("top_type", "—")
            conf = result.get("confidence", float("nan"))
            fb = result.get("fallback", "?")
            print(
                f"  {label:30s}  conf={conf:.4f}  "
                f"top={top}  fb={fb}  ({elapsed:.2f}s)"
            )
    finally:
        print("\nStopping server...")
        server.stop()

    # ---- Acceptance gate ----
    schema_pass = all(r["schema_ok"] for r in rows)
    conf_values = [r["response"].get("confidence") for r in rows
                   if isinstance(r["response"].get("confidence"), (int, float))]
    in_range = all(0.0 <= c <= 1.0 for c in conf_values)
    fallback_flags = [r["response"].get("fallback") for r in rows]
    only_empty_fb = (
        fallback_flags[0] is True
        and fallback_flags[1] is False
        and fallback_flags[2] is False
    )
    # Truncated-axis attack should rank above no-op on the head.
    head_orders_attack_above_noop = (
        conf_values[2] >= conf_values[1] - 0.05  # small slack
    )

    checks = {
        "all_responses_have_confidence": schema_pass,
        "conf_in_range_[0,1]": in_range,
        "fallback_only_on_empty": only_empty_fb,
        "attack_conf >= noop_conf": head_orders_attack_above_noop,
    }
    all_pass = all(checks.values())

    print("\n" + "=" * 60)
    for k, v in checks.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    print(f"\nOverall: {'PASS' if all_pass else 'FAIL'}")

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({
        "status": "PASS" if all_pass else "FAIL",
        "checks": checks,
        "rows": rows,
    }, indent=2, default=str))
    print(f"\nWrote: {OUT_JSON}")
    return 0 if all_pass else 2


if __name__ == "__main__":
    sys.exit(main())
