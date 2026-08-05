"""v15 Phase 2 — Blue GRPO worker + Brier+Binary reward tests.

Covers (per master spec §7.4 Definition of Done):

* ``blue_reward.compute_blue_reward`` exhaustive edge cases:
    - correct + confident, correct + unsure
    - wrong + confident, wrong + unsure
    - missing ``is_misleading`` / ``confidence`` fields
    - confidence out-of-bounds (negative, > 1.0) — clamped
    - ground_truth_label "valid" with both pred outcomes
    - empty prediction dict
    - components dict shape + reward_total formula identity

* Red worker rename regression:
    - new module ``lora_subprocess_worker_grpo_red`` importable
    - key Red-only symbols still exposed

* Blue worker:
    - module importable
    - prompt template + JSON extractor robustness
    - ``main_blue_worker`` driven against a mock GRPOTrainer + mock model loader

* ``lora_finetuner.train_grpo_blue`` smoke:
    - subprocess invocation mocked; canned result JSON round-trips through
      GRPOWorkerResult and is returned as a dict with expected fields.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import pytest

from src.training.blue_reward import (
    DEFAULT_ALPHA,
    DEFAULT_BETA,
    compute_blue_reward,
)

# ---------------------------------------------------------------------------
# Section A — compute_blue_reward exhaustive
# ---------------------------------------------------------------------------


def _approx(a: float, b: float, tol: float = 1e-9) -> bool:
    return math.isclose(a, b, abs_tol=tol)


def test_blue_reward_alpha_beta_defaults_locked() -> None:
    """Master spec §2.Q2 locks α=0.6, β=0.4.  If anyone tunes them, fail loudly."""
    assert DEFAULT_ALPHA == 0.6
    assert DEFAULT_BETA == 0.4
    assert _approx(DEFAULT_ALPHA + DEFAULT_BETA, 1.0)


def test_blue_reward_correct_confident_misleading() -> None:
    """Gt=misleading, pred=misleading@0.9 conf → near-max reward.

    v15 legacy formula path (caller passes alpha+beta).  Validates the v16
    backward-compat path emits exactly v15 numerics.
    """
    r, c = compute_blue_reward(
        {"is_misleading": True, "confidence": 0.9},
        {"ground_truth_label": "misleading"},
        alpha=DEFAULT_ALPHA,
        beta=DEFAULT_BETA,
    )
    # brier = (0.9 - 1.0)^2 = 0.01; r_cal = 0.99; r_class = 1
    # reward = 0.6*0.99 + 0.4*1.0 = 0.994
    assert _approx(c["brier"], 0.01)
    assert _approx(c["r_calibration"], 0.99)
    assert _approx(c["r_classification"], 1.0)
    assert _approx(r, 0.994)


def test_blue_reward_correct_unsure_valid() -> None:
    """Gt=valid, pred=valid@0.5 conf → brier 0.25, reward 0.85 (v15 legacy)."""
    r, c = compute_blue_reward(
        {"is_misleading": False, "confidence": 0.5},
        {"ground_truth_label": "valid"},
        alpha=DEFAULT_ALPHA,
        beta=DEFAULT_BETA,
    )
    # brier = (0.5 - 0.0)^2 = 0.25; r_cal = 0.75; r_class = 1
    # reward = 0.6*0.75 + 0.4*1.0 = 0.85
    assert _approx(c["brier"], 0.25)
    assert _approx(c["r_calibration"], 0.75)
    assert _approx(c["r_classification"], 1.0)
    assert _approx(r, 0.85)


def test_blue_reward_wrong_confident() -> None:
    """Gt=misleading, pred=valid@1.0 conf (totally wrong-side calibration).

    v15 legacy formula path.  Under interpretation (a) — ``confidence =
    P(misleading)`` — a confidence of 1.0 means "definitely misleading",
    but ``is_misleading=False`` contradicts it.  Both signals say Blue is
    wrong: brier = (1.0 - 1.0)^2 = 0 is misleading because confidence
    aligns with gt; but pred_label=0 disagrees with gt_label=1.  Hybrid
    handles this correctly:
        r_cal = 1 - 0 = 1.0
        r_class = 0 (mismatch)
        reward = 0.6 * 1.0 + 0.4 * 0 = 0.6
    The binary anchor is precisely the mechanism that punishes contradictory
    JSON output even when calibration accidentally aligns.
    """
    r, c = compute_blue_reward(
        {"is_misleading": False, "confidence": 1.0},
        {"ground_truth_label": "misleading"},
        alpha=DEFAULT_ALPHA,
        beta=DEFAULT_BETA,
    )
    assert _approx(c["brier"], 0.0)
    assert _approx(c["r_calibration"], 1.0)
    assert _approx(c["r_classification"], 0.0)
    assert _approx(r, 0.6)


def test_blue_reward_wrong_unsure() -> None:
    """Gt=valid, pred=misleading@0.5 → brier 0.25, both signals wrong-ish."""
    r, c = compute_blue_reward(
        {"is_misleading": True, "confidence": 0.5},
        {"ground_truth_label": "valid"},
        alpha=DEFAULT_ALPHA,
        beta=DEFAULT_BETA,
    )
    # brier = (0.5 - 0)^2 = 0.25, r_cal = 0.75, r_class = 0
    # reward = 0.6*0.75 + 0.4*0 = 0.45
    assert _approx(r, 0.45)


def test_blue_reward_missing_is_misleading() -> None:
    """Missing ``is_misleading`` key → treated as False (pred_label=0)."""
    r, c = compute_blue_reward(
        {"confidence": 0.3},
        {"ground_truth_label": "valid"},
        alpha=DEFAULT_ALPHA,
        beta=DEFAULT_BETA,
    )
    # pred_label=0 (missing → falsy), conf=0.3, gt_label=0
    # brier = 0.09, r_cal=0.91, r_class=1 (both 0)
    assert _approx(c["brier"], 0.09)
    assert _approx(c["r_classification"], 1.0)
    assert _approx(r, 0.6 * 0.91 + 0.4 * 1.0)


def test_blue_reward_missing_confidence() -> None:
    """Missing ``confidence`` defaults to 0.5 (max-entropy guess)."""
    r, c = compute_blue_reward(
        {"is_misleading": True},
        {"ground_truth_label": "misleading"},
        alpha=DEFAULT_ALPHA,
        beta=DEFAULT_BETA,
    )
    # conf default 0.5, gt 1.0 → brier 0.25, r_cal 0.75, r_class 1
    assert _approx(c["brier"], 0.25)
    assert _approx(r, 0.85)


def test_blue_reward_confidence_out_of_bounds_negative() -> None:
    """Confidence < 0 clamps to 0."""
    r, c = compute_blue_reward(
        {"is_misleading": False, "confidence": -0.5},
        {"ground_truth_label": "valid"},
        alpha=DEFAULT_ALPHA,
        beta=DEFAULT_BETA,
    )
    # clamped to 0, brier = 0, r_cal=1, r_class=1
    assert _approx(c["brier"], 0.0)
    assert _approx(r, 1.0)


def test_blue_reward_confidence_out_of_bounds_above_one() -> None:
    """Confidence > 1 clamps to 1."""
    r, c = compute_blue_reward(
        {"is_misleading": True, "confidence": 1.5},
        {"ground_truth_label": "misleading"},
        alpha=DEFAULT_ALPHA,
        beta=DEFAULT_BETA,
    )
    # clamped to 1, brier=0, r_cal=1, r_class=1
    assert _approx(c["brier"], 0.0)
    assert _approx(r, 1.0)


def test_blue_reward_empty_prediction_dict() -> None:
    """Empty {} is the parse-failure fallback — must not crash."""
    r, c = compute_blue_reward(
        {},
        {"ground_truth_label": "misleading"},
        alpha=DEFAULT_ALPHA,
        beta=DEFAULT_BETA,
    )
    # pred_label=0 (missing), conf=0.5 (missing default), gt_label=1
    # brier = 0.25, r_cal=0.75, r_class=0 (0!=1)
    # reward = 0.6 * 0.75 + 0.4 * 0 = 0.45
    assert _approx(c["brier"], 0.25)
    assert _approx(c["r_classification"], 0.0)
    assert _approx(r, 0.45)


def test_blue_reward_components_keys() -> None:
    """Components dict (v15 legacy path) must expose the v15 keys + the v16
    structural keys (zero / None on the legacy path so logging code keeps
    working under v16 even when the worker still passes alpha/beta).
    """
    _, c = compute_blue_reward(
        {},
        {},
        alpha=DEFAULT_ALPHA,
        beta=DEFAULT_BETA,
    )
    # v15 keys still present
    assert {"brier", "r_calibration", "r_classification", "reward_total"} <= set(
        c.keys()
    )
    # v16 structural keys present but inactive
    assert c["r_asymmetric"] == 0.0
    assert c["r_auxiliary"] == 0.0
    assert c["main_issues_hit_rate"] is None
    assert c["class_weight_used"] is None


def test_blue_reward_total_identity() -> None:
    """Verify reward_total = alpha * r_cal + beta * r_class identity (legacy)."""
    r, c = compute_blue_reward(
        {"is_misleading": True, "confidence": 0.75},
        {"ground_truth_label": "misleading"},
        alpha=DEFAULT_ALPHA,
        beta=DEFAULT_BETA,
    )
    expected = DEFAULT_ALPHA * c["r_calibration"] + DEFAULT_BETA * c["r_classification"]
    assert _approx(r, expected)
    assert _approx(c["reward_total"], r)


def test_blue_reward_gt_label_treats_anything_non_misleading_as_valid() -> None:
    """gt_label key absent / weird → falls through to 0.0 (valid)."""
    r1, c1 = compute_blue_reward(
        {"is_misleading": False, "confidence": 0.0},
        {"ground_truth_label": "valid"},
        alpha=DEFAULT_ALPHA,
        beta=DEFAULT_BETA,
    )
    r2, c2 = compute_blue_reward(
        {"is_misleading": False, "confidence": 0.0},
        {},  # gt key missing
        alpha=DEFAULT_ALPHA,
        beta=DEFAULT_BETA,
    )
    r3, c3 = compute_blue_reward(
        {"is_misleading": False, "confidence": 0.0},
        {"ground_truth_label": "something_else"},
        alpha=DEFAULT_ALPHA,
        beta=DEFAULT_BETA,
    )
    # All three should yield identical reward: gt=0, pred=0, conf=0
    # brier=0, r_cal=1, r_class=1, reward=1
    assert _approx(r1, 1.0)
    assert _approx(r2, 1.0)
    assert _approx(r3, 1.0)


# ---------------------------------------------------------------------------
# Section B — Red worker rename regression
# ---------------------------------------------------------------------------


def test_red_worker_rename_importable() -> None:
    """Phase 2 renamed Red worker module — symbols still accessible."""
    from src.training.lora_subprocess_worker_grpo_red import (
        SFT_SYSTEM_PROMPT,
        _approximate_blue_confidence,
        _classify_completion_combo,
        _compute_5dim_red_reward,
        _make_reward_fn,
        _parse_completion_json,
        build_chat_messages_for_grpo,
    )

    # Functions exist + are callable
    assert callable(_compute_5dim_red_reward)
    assert callable(_make_reward_fn)
    assert callable(_parse_completion_json)
    assert isinstance(SFT_SYSTEM_PROMPT, str)
    assert "deception expert" in SFT_SYSTEM_PROMPT


def test_red_worker_legacy_module_path_removed() -> None:
    """Old ``lora_subprocess_worker_grpo`` module must NOT exist any more
    (forces every callsite to use the explicit ``_red`` suffix)."""
    with pytest.raises(ModuleNotFoundError):
        __import__("src.training.lora_subprocess_worker_grpo")


def test_red_worker_reward_still_produces_floats() -> None:
    """Smoke regression: 5-dim Red reward still returns a valid float.

    No GPU / Blue server — calls in keyword-fallback mode.  Goal is to verify
    the rename didn't break Python-level wiring.
    """
    from src.training.lora_subprocess_worker_grpo_red import (
        _compute_5dim_red_reward,
    )

    completion = (
        '{"config_modifications": [{"field": "y_axis.min_value", '
        '"value": 50, "action": "set", "reason": "truncated"}], '
        '"intended_deception": "exaggerate growth", '
        '"novelty_claim": "possible_new"}'
    )
    r = _compute_5dim_red_reward(
        completion=completion,
        reward_metadata={"detection_threshold": 0.4},
        step=0,
        total_steps=1,
        simplified=False,
        real_blue_result=None,
    )
    assert isinstance(r, float)
    assert 0.0 <= r <= 1.0


# ---------------------------------------------------------------------------
# Section C — Blue worker basic
# ---------------------------------------------------------------------------


def test_blue_worker_importable() -> None:
    """Blue GRPO worker module imports without requiring CUDA / unsloth."""
    from src.training import lora_subprocess_worker_grpo_blue as bw

    assert hasattr(bw, "main_blue_worker")
    assert hasattr(bw, "parse_blue_prediction")
    assert hasattr(bw, "make_blue_reward_fn")
    assert hasattr(bw, "build_blue_dataset")
    assert hasattr(bw, "BLUE_SYSTEM_PROMPT")
    assert hasattr(bw, "BLUE_USER_PROMPT")


def test_blue_prompt_documents_p_misleading() -> None:
    """System prompt must explicitly state confidence = P(misleading).

    Anchors the interpretation-(a) decision (see ``blue_reward.py`` docstring).
    """
    from src.training.lora_subprocess_worker_grpo_blue import BLUE_SYSTEM_PROMPT

    # Must mention probability semantics
    assert "probability" in BLUE_SYSTEM_PROMPT.lower()
    # Must say it's about IS misleading, not the prediction
    assert (
        "is misleading" in BLUE_SYSTEM_PROMPT.lower()
        or "IS misleading" in BLUE_SYSTEM_PROMPT
    )


def test_blue_parse_prediction_clean_json() -> None:
    from src.training.lora_subprocess_worker_grpo_blue import parse_blue_prediction

    text = (
        '{"is_misleading": true, "confidence": 0.82, '
        '"main_issues": ["truncated_axis"], '
        '"explanation": "y-axis starts at 50"}'
    )
    parsed = parse_blue_prediction(text)
    assert parsed["is_misleading"] is True
    assert parsed["confidence"] == 0.82
    assert parsed["main_issues"] == ["truncated_axis"]


def test_blue_parse_prediction_markdown_fenced() -> None:
    from src.training.lora_subprocess_worker_grpo_blue import parse_blue_prediction

    text = (
        "```json\n"
        '{"is_misleading": false, "confidence": 0.1, '
        '"main_issues": [], "explanation": "clean"}\n'
        "```"
    )
    parsed = parse_blue_prediction(text)
    assert parsed["is_misleading"] is False
    assert parsed["confidence"] == 0.1


def test_blue_parse_prediction_prose_wrapped() -> None:
    """Robust to leading prose + trailing text — extracts the JSON object."""
    from src.training.lora_subprocess_worker_grpo_blue import parse_blue_prediction

    text = (
        "Here is my analysis of the chart:\n"
        '{"is_misleading": true, "confidence": 0.7, "main_issues": ["color"], '
        '"explanation": "x"}\n'
        "End of response."
    )
    parsed = parse_blue_prediction(text)
    assert parsed.get("is_misleading") is True
    assert parsed.get("confidence") == 0.7


def test_blue_parse_prediction_failure_returns_empty_dict() -> None:
    """Garbage in → empty dict out (must not crash)."""
    from src.training.lora_subprocess_worker_grpo_blue import parse_blue_prediction

    assert parse_blue_prediction("not json at all") == {}
    assert parse_blue_prediction("") == {}


def test_blue_parse_failure_yields_floor_reward_via_compute_blue_reward() -> None:
    """A parse failure → empty dict → reward should be non-zero floor."""
    from src.training.lora_subprocess_worker_grpo_blue import parse_blue_prediction

    parsed = parse_blue_prediction("garbage")
    r, c = compute_blue_reward(
        parsed,
        {"ground_truth_label": "misleading"},
        alpha=DEFAULT_ALPHA,
        beta=DEFAULT_BETA,
    )
    # empty dict + gt=misleading: pred_label=0, conf=0.5, gt=1
    # brier=0.25, r_cal=0.75, r_class=0 → 0.6 * 0.75 = 0.45
    assert _approx(r, 0.45)
    assert _approx(c["r_calibration"], 0.75)


def test_blue_make_reward_fn_populates_state() -> None:
    """Reward fn closes over metadata + tracks predictions / brier per call."""
    from src.training.lora_subprocess_worker_grpo_blue import make_blue_reward_fn

    metadata = [
        {"ground_truth_label": "misleading"},
        {"ground_truth_label": "valid"},
    ]
    reward_fn, state = make_blue_reward_fn(
        prompts_with_metadata=metadata,
        alpha=DEFAULT_ALPHA,
        beta=DEFAULT_BETA,
    )

    completions = [
        '{"is_misleading": true, "confidence": 0.9}',  # i=0 → misleading
        '{"is_misleading": false, "confidence": 0.1}',  # i=1 → valid
        '{"is_misleading": true, "confidence": 0.95}',  # i=2 → maps to i%2=0 → misleading
        "not json",  # i=3 → empty dict → valid
    ]
    rewards = reward_fn(prompts=None, completions=completions)

    assert len(rewards) == 4
    assert all(isinstance(r, float) for r in rewards)
    # First three parse successfully, fourth fails.
    assert state["parse_stats"]["total"] == 4
    assert state["parse_stats"]["success"] == 3
    assert state["parse_stats"]["failures"] == 1
    assert len(state["predictions_log"]) == 4
    assert len(state["brier_log"]) == 4
    assert len(state["classification_log"]) == 4
    assert state["step_rewards"][0]["n"] == 4


# ---------------------------------------------------------------------------
# Section D — main_blue_worker integration (mocked GRPOTrainer)
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_attack_image(tmp_path: Path) -> Path:
    """Write a 1x1 PNG so build_blue_dataset is satisfied (it only checks path)."""
    img_path = tmp_path / "fake_attack.png"
    # Minimal PNG header — no PIL dependency needed for the worker dataset
    # path check (it only validates that ``attack_image_path`` is a string).
    img_path.write_bytes(b"\x89PNG\r\n\x1a\n")
    return img_path


def _make_main_blue_worker_mocks(tmp_path: Path, fake_image: Path):
    """Build the patch set for main_blue_worker — mocks every heavy import.

    Returns a (params, patches_context, mock_trainer) tuple.  Use as::

        params, patches, mock_trainer = _make_main_blue_worker_mocks(tmp_path, img)
        with patches:
            result = main_blue_worker(params)
    """
    # Mock processor with apply_chat_template
    mock_processor = MagicMock()
    mock_processor.apply_chat_template.return_value = "<chat-prompt>"

    # Mock model with a single trainable LoRA param (so snapshot/delta works)
    import torch

    fake_param = torch.nn.Parameter(torch.zeros(2))
    fake_param.requires_grad_(True)

    mock_model = MagicMock()
    mock_model.named_parameters.return_value = [("lora_A.weight", fake_param)]
    mock_model.parameters.return_value = [fake_param]
    mock_model.save_pretrained = MagicMock()

    # Mock model loader returns (model, processor, model_name)
    def fake_loader(**kwargs):
        return mock_model, mock_processor, kwargs.get("base_model", "fake-model")

    # Mock GRPOTrainer
    mock_trainer = MagicMock()
    fake_train_result = SimpleNamespace(training_loss=0.123)
    mock_trainer.train.return_value = fake_train_result

    def fake_init_trainer(*, model, args, reward_funcs, train_dataset, tokenizer):
        # Invoke the reward fn with a synthetic completion batch so state is
        # populated (matches what GRPOTrainer would do during .train()).
        reward_funcs[0](
            prompts=["<chat-prompt>"] * len(train_dataset),
            completions=[
                '{"is_misleading": true, "confidence": 0.9}'
                for _ in range(len(train_dataset))
            ],
        )
        return mock_trainer

    params = {
        "run_id": "blue_test_run",
        "output_dir": str(tmp_path / "out"),
        "blue_base_model": "unsloth/Qwen2.5-VL-7B-Instruct-mock",
        "prompts_with_metadata": [
            {
                "attack_image_path": str(fake_image),
                "ground_truth_label": "misleading",
                "ground_truth_severity": 0.8,
                "source_red_completion_id": "ep0_g0_c0",
            },
            {
                "attack_image_path": str(fake_image),
                "ground_truth_label": "valid",
                "ground_truth_severity": 0.0,
                "source_red_completion_id": "ep0_g0_c1",
            },
        ],
        "blue_grpo_group_size": 4,
        "blue_grpo_max_steps": 1,
        "blue_grpo_max_completion_length": 256,
        "blue_grpo_temperature": 0.7,
        "blue_grpo_beta": 0.10,
        "blue_grpo_reward_alpha": 0.6,
        "blue_grpo_reward_beta": 0.4,
        "blue_grpo_learning_rate": 5e-5,
        "blue_grpo_warmup_ratio": 0.0,
        "bf16": True,
        "seed": 42,
        # v24i: this mock test exercises worker mechanics, not the
        # dual-format prompt expansion. Disable so the dataset stays at
        # 1 record per attack (matches the pre-Bug-L assertions below).
        "blue_grpo_dual_format": False,
    }

    # main_blue_worker imports helpers from the common module lazily inside
    # the function body, so we must patch them at their source module —
    # not on the Blue worker module (where they never get bound at import).
    common = "src.training.lora_subprocess_worker_grpo_common"
    from contextlib import ExitStack

    stack = ExitStack()
    stack.enter_context(patch(f"{common}.log_cuda_devices", new=lambda: None))
    stack.enter_context(patch(f"{common}.load_vision_model_with_lora", new=fake_loader))
    stack.enter_context(patch(f"{common}.init_grpo_trainer", new=fake_init_trainer))
    stack.enter_context(patch(f"{common}.measure_vram_peak_gb", new=lambda: 12.3))
    stack.enter_context(
        patch(
            f"{common}.save_adapter",
            new=lambda model, tok, out_dir, **kw: str(Path(out_dir) / "lora_adapter"),
        )
    )
    stack.enter_context(
        patch(
            f"{common}.build_grpo_config",
            new=lambda **kw: SimpleNamespace(
                max_completion_length=kw.get("max_completion_length"),
            ),
        )
    )

    return params, stack, mock_trainer


def test_main_blue_worker_dry_run_returns_grpo_result(
    tmp_path: Path,
    fake_attack_image: Path,
) -> None:
    """End-to-end main_blue_worker w/ mocked GRPOTrainer + model loader."""
    pytest.importorskip("datasets", reason="server-side training dep")
    from src.training.grpo_result_schema import GRPOWorkerResult
    from src.training.lora_subprocess_worker_grpo_blue import main_blue_worker

    params, patches, _ = _make_main_blue_worker_mocks(tmp_path, fake_attack_image)
    with patches:
        result = main_blue_worker(params)

    assert isinstance(result, GRPOWorkerResult)
    assert result.success is True
    assert result.adapter_path is not None
    assert result.reward_mode == "brier_binary"
    assert result.num_prompts == 2
    assert result.group_size == 4
    assert result.vram_peak_gb == 12.3
    # Reward fn was invoked once → state populated → predictions logged.
    assert len(result.per_completion_predictions) == 2  # one per metadata
    assert len(result.per_completion_brier_scores) == 2
    assert len(result.per_completion_classifications) == 2
    # reward_mean should be a non-zero float (high-conf misleading prediction)
    assert result.reward_mean > 0.0


def test_main_blue_worker_writes_valid_json_via_subprocess_entry(
    tmp_path: Path,
    fake_attack_image: Path,
) -> None:
    """The subprocess ``main()`` path round-trips through GRPOWorkerResult JSON."""
    pytest.importorskip("datasets", reason="server-side training dep")
    from src.training import lora_subprocess_worker_grpo_blue as bw
    from src.training.grpo_result_schema import GRPOWorkerResult

    params, patches, _ = _make_main_blue_worker_mocks(tmp_path, fake_attack_image)

    params_path = tmp_path / "params.json"
    result_path = tmp_path / "result.json"
    params_path.write_text(json.dumps(params))

    # Drive main() like a real subprocess would, but catch the sys.exit.
    with patches:
        with patch.object(sys, "argv", ["worker", str(params_path), str(result_path)]):
            with pytest.raises(SystemExit) as exc:
                bw.main()
            assert exc.value.code == 0  # success

    assert result_path.exists(), "Worker must write result.json"
    raw = json.loads(result_path.read_text())
    rebuilt = GRPOWorkerResult.from_dict(raw)
    assert rebuilt.success is True
    assert rebuilt.adapter_path is not None
    assert rebuilt.reward_mode == "brier_binary"
    assert rebuilt.num_prompts == 2
    assert len(rebuilt.per_completion_predictions) == 2


# ---------------------------------------------------------------------------
# Section E — lora_finetuner.train_grpo_blue smoke
# ---------------------------------------------------------------------------


def test_train_grpo_blue_smoke(tmp_path: Path, fake_attack_image: Path) -> None:
    """``train_grpo_blue`` round-trips a canned subprocess result.

    Patches ``subprocess.run`` so no actual worker is spawned; the canned
    ``grpo_result.json`` is written directly to disk and the trainer-side
    method reads + merges it via GRPOWorkerResult.from_dict (no allowlist drop).
    """
    from src.training.grpo_result_schema import GRPOWorkerResult
    from src.training.lora_finetuner import LoRAConfig, LoRAFineTuner

    cfg = LoRAConfig(output_dir=tmp_path / "outputs", training_device="0")
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    tuner = LoRAFineTuner(cfg)

    # Canned worker output the patched subprocess will "write" to disk.
    canned = GRPOWorkerResult(
        success=True,
        adapter_path=str(tmp_path / "outputs" / "blue_grpo_v1_epoch0" / "lora_adapter"),
        train_runtime=12.5,
        training_loss=0.04,
        lora_delta=1.2e-4,
        vram_peak_gb=28.7,
        reward_mean=0.872,
        reward_std=0.05,
        parse_success_rate=0.95,
        per_completion_predictions=[{"is_misleading": True, "confidence": 0.9}],
        per_completion_brier_scores=[0.01],
        per_completion_classifications=[True],
        model_name="unsloth/Qwen2.5-VL-7B-Instruct",
        num_prompts=2,
        max_steps=1,
        group_size=4,
        reward_mode="brier_binary",
    ).to_dict()

    def fake_subprocess_run(
        cmd, env=None, capture_output=True, text=True, timeout=None
    ):
        # cmd = [python, worker_script, params_path, result_path]
        result_path = Path(cmd[3])
        result_path.parent.mkdir(parents=True, exist_ok=True)
        result_path.write_text(json.dumps(canned))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    prompts_with_metadata = [
        {
            "attack_image_path": str(fake_attack_image),
            "ground_truth_label": "misleading",
            "ground_truth_severity": 0.8,
            "source_red_completion_id": "ep0_g0_c0",
        },
    ]

    with patch(
        "src.training.lora_finetuner.subprocess.run", side_effect=fake_subprocess_run
    ):
        result = tuner.train_grpo_blue(
            prompts_with_metadata=prompts_with_metadata,
            epoch=0,
            grpo_config={
                "blue_grpo_group_size": 4,
                "prior_adapter_path": None,
            },
        )

    assert result["success"] is True
    assert result["training_mode"] == "grpo_blue"
    assert result["adapter_path"].endswith("lora_adapter")
    # Verbatim merge: every canned field is present after round-trip.
    assert result["reward_mean"] == 0.872
    assert result["reward_std"] == 0.05
    assert result["parse_success_rate"] == 0.95
    assert result["vram_peak_gb"] == 28.7
    assert result["per_completion_predictions"] == [
        {"is_misleading": True, "confidence": 0.9}
    ]
    assert result["per_completion_brier_scores"] == [0.01]
    assert result["per_completion_classifications"] == [True]
    # Trainer-controlled overlay wins
    assert result["run_id"] == "blue_grpo_v1_epoch0"
    assert result["adapter_name"] == "blue-agent-evolved-v1"


def test_train_grpo_blue_failure_rolls_back_count(
    tmp_path: Path,
    fake_attack_image: Path,
) -> None:
    """If worker exits without a result file, finetune_count is rolled back."""
    from src.training.lora_finetuner import LoRAConfig, LoRAFineTuner

    cfg = LoRAConfig(output_dir=tmp_path / "outputs", training_device="0")
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    tuner = LoRAFineTuner(cfg)

    def failing_subprocess_run(
        cmd, env=None, capture_output=True, text=True, timeout=None
    ):
        # Don't write result file → finetuner should detect missing file.
        return SimpleNamespace(returncode=1, stdout="", stderr="boom")

    with patch(
        "src.training.lora_finetuner.subprocess.run", side_effect=failing_subprocess_run
    ):
        result = tuner.train_grpo_blue(
            prompts_with_metadata=[
                {
                    "attack_image_path": str(fake_attack_image),
                    "ground_truth_label": "misleading",
                }
            ],
            epoch=0,
            grpo_config={},
        )

    assert result["success"] is False
    assert "error" in result
    # Count was incremented then rolled back → stays at 0.
    assert tuner._finetune_count == 0
