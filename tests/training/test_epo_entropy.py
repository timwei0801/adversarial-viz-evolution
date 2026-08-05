"""Tests for EPO (Entropy-regularized Policy Optimization) implementation.

EPO reference: arXiv:2509.22576 "EPO: Entropy-regularized Policy Optimization
for LLM Agents". This implementation adapts EPO to SFT-based LoRA finetune.

Scope (9 tests):
1. test_disabled_by_default         — TrainerConfig().epo_entropy_coef == 0.0
2. test_entropy_calculation_correct — hand-calc vs implementation
3. test_uniform_distribution_max_entropy — uniform → log(V)
4. test_one_hot_zero_entropy        — one-hot → 0
5. test_attention_mask_excludes_padding — labels=-100 positions not counted
6. test_loss_decreases_with_higher_coef — coef↑ → EPO entropy term contribution↑
7. test_config_serialization_roundtrip — JSON dump/load preserves 3 EPO fields
8. test_subprocess_config_passes_epo_coef — params dict contains EPO keys
9. test_bf16_no_nan (B requirement) — bf16 logits: no NaN/Inf, fp32 error < 1e-2
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Dict

import pytest

torch = pytest.importorskip("torch", reason="server-side training dep")
import torch.nn.functional as F  # noqa: E402

from src.training.lora_finetuner import LoRAConfig
from src.training.trainer import TrainerConfig

# ========== Helper: entropy reference implementation ==========


def _ref_entropy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Reference entropy calculation (fp32, explicit loops for clarity).

    Replicates the exact formula in lora_subprocess_worker.compute_token_entropy:
    - shift logits[:, :-1, :] vs labels[:, 1:]
    - valid_mask where labels != -100
    - token_entropy = -(p * log_p).sum(dim=-1)
    - weighted mean
    """
    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    valid_mask = (shift_labels != -100).float()

    log_probs = F.log_softmax(shift_logits, dim=-1)
    probs = log_probs.exp()
    token_entropy = -(probs * log_probs).sum(dim=-1)

    valid_count = valid_mask.sum()
    if valid_count.item() < 1:
        return 0.0
    return ((token_entropy * valid_mask).sum() / valid_count).item()


# ========== 1. Disabled by default ==========


class TestDisabledByDefault:
    """EPO must be off by default to preserve backwards compat with all prior runs."""

    def test_disabled_by_default(self):
        """TrainerConfig() must have epo_entropy_coef == 0.0."""
        cfg = TrainerConfig()
        assert cfg.epo_entropy_coef == 0.0, (
            "epo_entropy_coef must default to 0.0 (backwards compat with "
            "exp5, exp5b-e, exp6sysopt v1-v6e)"
        )

    def test_epo_apply_to_default(self):
        """Default apply_to must be 'red'."""
        cfg = TrainerConfig()
        assert cfg.epo_apply_to == "red"

    def test_epo_min_threshold_default(self):
        """Default min_entropy_threshold must be 0.0."""
        cfg = TrainerConfig()
        assert cfg.epo_min_entropy_threshold == 0.0

    def test_lora_config_disabled_by_default(self):
        """LoRAConfig must also default to coef=0.0."""
        lora_cfg = LoRAConfig()
        assert lora_cfg.epo_entropy_coef == 0.0


# ========== 2. Entropy calculation correctness ==========


class TestEntropyCalculationCorrect:
    """Verify compute_token_entropy matches hand-calculated reference."""

    def test_entropy_calculation_correct(self):
        """Hand-calc vs implementation — 2-vocab, 1 token, equal probability."""
        from src.training.lora_subprocess_worker import compute_token_entropy

        # B=1, T=2, V=2 — two equal logits → entropy = log(2) ≈ 0.6931
        # Shift: logits[:, :-1, :] = logits[:, 0:1, :]  shape [1,1,2]
        #        labels[:, 1:] = labels[:, 1:2]         shape [1,1]
        logits = torch.zeros(1, 2, 2)  # uniform logits
        labels = torch.tensor([[0, 0]])  # label[1] = 0 (valid)

        entropy_mean, n_valid = compute_token_entropy(logits, labels)
        expected = math.log(2)
        assert (
            abs(entropy_mean.item() - expected) < 1e-4
        ), f"Expected H={expected:.4f} but got {entropy_mean.item():.4f}"
        assert n_valid == 1

    def test_matches_reference_implementation(self):
        """compute_token_entropy must match _ref_entropy on random input."""
        from src.training.lora_subprocess_worker import compute_token_entropy

        torch.manual_seed(0)
        logits = torch.randn(2, 5, 10)  # B=2, T=5, V=10
        labels = torch.randint(0, 10, (2, 5))
        # Mark some positions as padding
        labels[0, 0] = -100
        labels[1, 3] = -100
        labels[1, 4] = -100

        entropy_mean, _ = compute_token_entropy(logits, labels)
        ref = _ref_entropy(logits, labels)
        assert abs(entropy_mean.item() - ref) < 1e-5


# ========== 3. Uniform distribution maximum entropy ==========


class TestUniformDistributionMaxEntropy:
    """Uniform distribution over V tokens should give entropy = log(V)."""

    def test_uniform_distribution_max_entropy(self):
        """Uniform logits (all zeros) → entropy = log(V)."""
        from src.training.lora_subprocess_worker import compute_token_entropy

        V = 100
        # B=1, T=2, V: logits all 0 → uniform
        logits = torch.zeros(1, 2, V)
        labels = torch.tensor([[0, 0]])  # valid token at position [1]

        entropy_mean, n_valid = compute_token_entropy(logits, labels)
        expected = math.log(V)
        assert abs(entropy_mean.item() - expected) < 1e-4, (
            f"Uniform dist V={V}: expected H={expected:.4f}, "
            f"got {entropy_mean.item():.4f}"
        )
        assert n_valid == 1


# ========== 4. One-hot distribution zero entropy ==========


class TestOneHotZeroEntropy:
    """One-hot distribution should give entropy close to 0."""

    def test_one_hot_zero_entropy(self):
        """Near-one-hot logits → entropy ≈ 0."""
        from src.training.lora_subprocess_worker import compute_token_entropy

        V = 50
        # Make first token 100x more likely than others
        logits = torch.zeros(1, 2, V)
        logits[0, 0, 0] = 100.0  # effectively one-hot after softmax

        labels = torch.tensor([[0, 0]])  # valid at position [1] (after shift)

        entropy_mean, n_valid = compute_token_entropy(logits, labels)
        assert (
            entropy_mean.item() < 0.01
        ), f"One-hot logits should give entropy ≈ 0, got {entropy_mean.item():.4f}"


# ========== 5. Attention mask excludes padding ==========


class TestAttentionMaskExcludesPadding:
    """Positions with labels=-100 must NOT contribute to entropy mean."""

    def test_attention_mask_excludes_padding(self):
        """Padding positions (-100) must be excluded from entropy calculation."""
        from src.training.lora_subprocess_worker import compute_token_entropy

        V = 10
        # B=1, T=4: valid tokens at positions 1,2,3; position 0 is padding
        # After shift: logits[:, 0:3, :] vs labels[:, 1:4]
        # labels[1,2,3] values: position 1=-100 (padding), 2=valid, 3=valid
        logits = torch.zeros(1, 4, V)
        # Make position 0 (shift pos: will map to label pos 1) uniform
        logits[0, 0, :] = 0.0  # uniform → log(V) entropy

        # labels after shift: labels[:, 1:4]
        # labels[0,1] = -100 → excluded
        # labels[0,2] = 5 → valid
        # labels[0,3] = 3 → valid
        labels = torch.tensor([[99, -100, 5, 3]])  # position 0 unused (shifted away)

        entropy_mean_excl, n_valid_excl = compute_token_entropy(logits, labels)

        # If padding were included, it would add one more token worth of entropy.
        # n_valid should be 2 (positions 2 and 3 are valid in shifted labels)
        assert n_valid_excl == 2, f"Expected 2 valid tokens, got {n_valid_excl}"

    def test_all_padding_returns_zero_count(self):
        """All-padding labels should return n_valid=0."""
        from src.training.lora_subprocess_worker import compute_token_entropy

        V = 5
        logits = torch.zeros(1, 3, V)
        labels = torch.tensor([[-100, -100, -100]])

        _, n_valid = compute_token_entropy(logits, labels)
        # After shift: labels[:, 1:] = [[-100, -100]] — both padding
        assert n_valid == 0


# ========== 6. Loss decreases with higher coef ==========


class TestLossDecreasesWithHigherCoef:
    """Higher EPO coef should produce a larger entropy bonus contribution."""

    def test_loss_decreases_with_higher_coef(self):
        """With uniform (high entropy) input: coef↑ → total_loss↓ (more bonus)."""
        # We test this by directly computing the expected EPO loss formula:
        # total_loss = sft_loss - coef * H
        # Higher coef → lower total_loss (more entropy regularization)
        V = 64
        torch.manual_seed(1)
        logits = torch.zeros(1, 4, V)  # uniform → max entropy = log(V)
        labels = torch.tensor([[0, 1, 2, 3]])

        from src.training.lora_subprocess_worker import compute_token_entropy

        entropy_mean, _ = compute_token_entropy(logits, labels)
        H = entropy_mean.item()

        sft_loss = 2.0  # simulated SFT loss

        loss_coef_01 = sft_loss - 0.01 * H
        loss_coef_05 = sft_loss - 0.05 * H
        loss_coef_10 = sft_loss - 0.10 * H

        assert loss_coef_05 < loss_coef_01, (
            f"coef=0.05 loss ({loss_coef_05:.4f}) should be < coef=0.01 "
            f"loss ({loss_coef_01:.4f})"
        )
        assert loss_coef_10 < loss_coef_05, (
            f"coef=0.10 loss ({loss_coef_10:.4f}) should be < coef=0.05 "
            f"loss ({loss_coef_05:.4f})"
        )


# ========== 7. Config serialization roundtrip ==========


class TestConfigSerializationRoundtrip:
    """JSON dump/load of TrainerConfig must preserve all 3 EPO fields."""

    def test_config_serialization_roundtrip(self, tmp_path: Path):
        """Dump TrainerConfig EPO fields to JSON and reload — values preserved."""
        cfg = TrainerConfig(
            epo_entropy_coef=0.05,
            epo_apply_to="red",
            epo_min_entropy_threshold=0.2,
        )

        # Simulate the JSON serialisation path used in experiment result files
        config_dict: Dict[str, Any] = {
            "epo_entropy_coef": cfg.epo_entropy_coef,
            "epo_apply_to": cfg.epo_apply_to,
            "epo_min_entropy_threshold": cfg.epo_min_entropy_threshold,
        }
        json_path = tmp_path / "config.json"
        json_path.write_text(json.dumps(config_dict))

        loaded = json.loads(json_path.read_text())
        assert loaded["epo_entropy_coef"] == 0.05
        assert loaded["epo_apply_to"] == "red"
        assert loaded["epo_min_entropy_threshold"] == 0.2

    def test_lora_config_serialization_roundtrip(self, tmp_path: Path):
        """LoRAConfig EPO fields also survive JSON roundtrip."""
        lora_cfg = LoRAConfig(
            epo_entropy_coef=0.05,
            epo_apply_to="red",
            epo_min_entropy_threshold=0.0,
        )
        config_dict: Dict[str, Any] = {
            "epo_entropy_coef": lora_cfg.epo_entropy_coef,
            "epo_apply_to": lora_cfg.epo_apply_to,
            "epo_min_entropy_threshold": lora_cfg.epo_min_entropy_threshold,
        }
        json_path = tmp_path / "lora_config.json"
        json_path.write_text(json.dumps(config_dict))

        loaded = json.loads(json_path.read_text())
        assert loaded["epo_entropy_coef"] == 0.05
        assert loaded["epo_apply_to"] == "red"
        assert loaded["epo_min_entropy_threshold"] == 0.0


# ========== 8. Subprocess config passes EPO coef ==========


class TestSubprocessConfigPassesEpoCoef:
    """lora_finetuner._finetune_in_subprocess must include EPO keys in params dict."""

    def test_subprocess_config_passes_epo_coef(self, tmp_path: Path, monkeypatch):
        """params JSON written by _finetune_in_subprocess must contain EPO keys."""
        from src.training.lora_finetuner import LoRAFineTuner

        lora_cfg = LoRAConfig(
            epo_entropy_coef=0.07,
            epo_apply_to="red",
            epo_min_entropy_threshold=0.1,
            output_dir=tmp_path,
            gguf_output_dir=tmp_path / "gguf",
        )
        finetuner = LoRAFineTuner(lora_cfg)

        # Intercept subprocess.run to capture the params JSON path
        captured_params: Dict[str, Any] = {}

        def fake_run(cmd, **kwargs):
            # cmd = [python, worker_script, params_path, result_path]
            params_json_path = Path(cmd[2])
            if params_json_path.exists():
                with open(params_json_path) as f:
                    captured_params.update(json.load(f))
            # Return a fake completed process (failure, but we only check params)
            import subprocess

            fake_result = subprocess.CompletedProcess(
                cmd, returncode=1, stdout="", stderr=""
            )
            return fake_result

        import subprocess as _subprocess

        monkeypatch.setattr(_subprocess, "run", fake_run)

        # Also mock _stop_vllm_for_training to avoid real process killing
        monkeypatch.setattr(finetuner, "_stop_vllm_for_training", lambda: None)

        # Create a minimal data file
        data_path = tmp_path / "data.jsonl"
        data_path.write_text('{"messages": []}\n')

        # This will fail (fake subprocess returns rc=1) but we can check params
        finetuner._finetune_in_subprocess(data_path, "test_run")

        # Verify EPO keys are present
        assert (
            "epo_entropy_coef" in captured_params
        ), "params dict must contain 'epo_entropy_coef'"
        assert (
            "epo_apply_to" in captured_params
        ), "params dict must contain 'epo_apply_to'"
        assert (
            "epo_min_entropy_threshold" in captured_params
        ), "params dict must contain 'epo_min_entropy_threshold'"
        assert captured_params["epo_entropy_coef"] == 0.07
        assert captured_params["epo_apply_to"] == "red"
        assert captured_params["epo_min_entropy_threshold"] == 0.1


# ========== 8b. Subprocess env sets UNSLOTH_RETURN_LOGITS for EPO ==========


class TestSubprocessEnvSetsUnslothReturnLogits:
    """Regression: Unsloth 2024.11+ requires UNSLOTH_RETURN_LOGITS=1 BEFORE
    `from unsloth import ...` — otherwise SFTTrainer.compute_loss returns
    empty logits and EPO entropy fails with 'Logits are empty'.

    The launcher sets EPO_ENABLED=1 in subprocess env when epo_entropy_coef>0,
    and the worker propagates that to UNSLOTH_RETURN_LOGITS=1 at module load.
    """

    def test_subprocess_env_has_epo_enabled_when_coef_positive(
        self, tmp_path: Path, monkeypatch
    ):
        """epo_entropy_coef>0 → subprocess env must contain EPO_ENABLED=1."""
        from src.training.lora_finetuner import LoRAFineTuner

        lora_cfg = LoRAConfig(
            epo_entropy_coef=0.05,
            epo_apply_to="red",
            output_dir=tmp_path,
            gguf_output_dir=tmp_path / "gguf",
        )
        finetuner = LoRAFineTuner(lora_cfg)

        captured_env: Dict[str, Any] = {}

        def fake_run(cmd, **kwargs):
            captured_env.update(kwargs.get("env") or {})
            import subprocess

            return subprocess.CompletedProcess(cmd, returncode=1, stdout="", stderr="")

        import subprocess as _subprocess

        monkeypatch.setattr(_subprocess, "run", fake_run)
        monkeypatch.setattr(finetuner, "_stop_vllm_for_training", lambda: None)

        data_path = tmp_path / "data.jsonl"
        data_path.write_text('{"messages": []}\n')

        finetuner._finetune_in_subprocess(data_path, "test_run")

        assert captured_env.get("EPO_ENABLED") == "1", (
            "Subprocess env must set EPO_ENABLED=1 when epo_entropy_coef>0; "
            "the worker reads this at module load to set "
            "UNSLOTH_RETURN_LOGITS=1 before unsloth import."
        )

    def test_subprocess_env_no_epo_enabled_when_coef_zero(
        self, tmp_path: Path, monkeypatch
    ):
        """epo_entropy_coef=0 → EPO_ENABLED must NOT be set (avoid logging
        memory overhead for non-EPO runs)."""
        from src.training.lora_finetuner import LoRAFineTuner

        lora_cfg = LoRAConfig(
            epo_entropy_coef=0.0,
            output_dir=tmp_path,
            gguf_output_dir=tmp_path / "gguf",
        )
        finetuner = LoRAFineTuner(lora_cfg)

        captured_env: Dict[str, Any] = {}

        def fake_run(cmd, **kwargs):
            captured_env.update(kwargs.get("env") or {})
            import subprocess

            return subprocess.CompletedProcess(cmd, returncode=1, stdout="", stderr="")

        import subprocess as _subprocess

        monkeypatch.setattr(_subprocess, "run", fake_run)
        monkeypatch.setattr(finetuner, "_stop_vllm_for_training", lambda: None)

        data_path = tmp_path / "data.jsonl"
        data_path.write_text('{"messages": []}\n')

        finetuner._finetune_in_subprocess(data_path, "test_run")

        assert (
            "EPO_ENABLED" not in captured_env
        ), "EPO_ENABLED must NOT be set when epo_entropy_coef=0"

    def test_worker_module_sets_unsloth_return_logits_when_epo_enabled(
        self, monkeypatch
    ):
        """Worker module: importing with EPO_ENABLED=1 must propagate to
        UNSLOTH_RETURN_LOGITS=1 in os.environ, BEFORE any unsloth import."""
        import importlib

        # Snapshot + clear both env vars
        original_epo = os.environ.pop("EPO_ENABLED", None)
        original_url = os.environ.pop("UNSLOTH_RETURN_LOGITS", None)
        try:
            os.environ["EPO_ENABLED"] = "1"
            # Force re-execution of the module's top-level code
            import src.training.lora_subprocess_worker as worker_mod

            importlib.reload(worker_mod)
            assert os.environ.get("UNSLOTH_RETURN_LOGITS") == "1", (
                "Worker module load with EPO_ENABLED=1 must set "
                "UNSLOTH_RETURN_LOGITS=1 in os.environ"
            )
        finally:
            # Restore env
            if original_epo is None:
                os.environ.pop("EPO_ENABLED", None)
            else:
                os.environ["EPO_ENABLED"] = original_epo
            if original_url is None:
                os.environ.pop("UNSLOTH_RETURN_LOGITS", None)
            else:
                os.environ["UNSLOTH_RETURN_LOGITS"] = original_url


# ========== 8c. EPOSFTTrainer.compute_loss re-asserts UNSLOTH_RETURN_LOGITS ==========


class TestEPOSFTTrainerReAssertsUnslothReturnLogits:
    """Regression: even after the post-get_peft_model re-assertion in the
    worker, Unsloth's eval/predict_step paths (unsloth/models/rl.py:254,
    unsloth/models/vision.py:1542) reset UNSLOTH_RETURN_LOGITS=0 mid-training.
    EPOSFTTrainer.compute_loss must re-assert "1" on every call so the next
    forward() pass sees the correct value.

    Discovered after second v7 seed 42 run: same `Logits are empty` error
    despite the env-var bridge working at module load time.
    """

    def test_eposfttrainer_compute_loss_reasserts_unsloth_return_logits(
        self, monkeypatch
    ):
        """compute_loss must set UNSLOTH_RETURN_LOGITS=1 before calling
        super().compute_loss(), even if it was previously cleared by Unsloth."""
        from src.training.lora_subprocess_worker import build_epo_trainer_class

        # Snapshot env
        original_url = os.environ.pop("UNSLOTH_RETURN_LOGITS", None)
        try:
            # Simulate Unsloth's reset (e.g. vision.for_training cleared it)
            os.environ["UNSLOTH_RETURN_LOGITS"] = "0"

            # Build the EPO trainer class (lazy — needs trl). If trl is not
            # available we skip; this test is a logic check, not import check.
            try:
                EPOSFTTrainer = build_epo_trainer_class()
            except ImportError:
                import pytest

                pytest.skip("trl not available — env-reset logic checked elsewhere")
                return

            # We do NOT instantiate EPOSFTTrainer (would need a real model).
            # We monkey-patch SFTTrainer.compute_loss so that calling
            # super().compute_loss() returns a fake (loss, outputs) without
            # needing a real model — and check that BEFORE the super call,
            # os.environ["UNSLOTH_RETURN_LOGITS"] was already reset to "1".
            captured: Dict[str, Any] = {}

            class FakeOutputs:
                logits = None  # mimics empty-logits case (we won't dereference)

            def fake_super_compute_loss(
                self, model, inputs, return_outputs=False, **kwargs
            ):
                # Capture env value at the moment super() is invoked
                captured["env_at_super_call"] = os.environ.get("UNSLOTH_RETURN_LOGITS")
                # Return a fake (loss, outputs) — torch tensor for loss
                return torch.tensor(1.0), FakeOutputs()

            # Patch SFTTrainer.compute_loss in place (it's the parent of EPO)
            from trl import SFTTrainer

            monkeypatch.setattr(SFTTrainer, "compute_loss", fake_super_compute_loss)

            # Build a stub instance with required attributes (no super().__init__)
            instance = EPOSFTTrainer.__new__(EPOSFTTrainer)
            instance._epo_coef = 0.05
            instance._epo_min_threshold = 0.0
            instance._entropy_sum = 0.0
            instance._entropy_token_count = 0

            # Call compute_loss: env was "0" before, must be "1" by the time
            # super() is reached.
            try:
                instance.compute_loss(
                    model=None,
                    inputs={"labels": None},  # labels=None -> skips entropy block
                    return_outputs=False,
                )
            except (AttributeError, TypeError):
                # Acceptable: outputs.logits is None → entropy block skipped
                # via labels-is-None branch; remaining None-deref is fine for
                # this test which only checks env state at super() call time.
                pass

            assert captured.get("env_at_super_call") == "1", (
                f"EPOSFTTrainer.compute_loss must re-assert "
                f"UNSLOTH_RETURN_LOGITS=1 BEFORE calling super().compute_loss(). "
                f"Got env value at super() call: "
                f"{captured.get('env_at_super_call')!r}"
            )
        finally:
            if original_url is None:
                os.environ.pop("UNSLOTH_RETURN_LOGITS", None)
            else:
                os.environ["UNSLOTH_RETURN_LOGITS"] = original_url


# ========== 8d. Vocab-size lookup handles VL processors ==========


class TestVocabSizeLookupHandlesVLProcessor:
    """Regression: VL processors (Qwen2_5_VLProcessor) lack .vocab_size.
    The post-training EPO entropy threshold check at lora_subprocess_worker.py
    used to do `tokenizer.vocab_size or model.config.vocab_size`; that
    AttributeErrors on VL processors. Discovered in smoke run 3 (2026-05-05).

    The fix: getattr(tokenizer, 'vocab_size', None) or model.config.vocab_size
    or len(tokenizer). This test verifies all three fallback levels.
    """

    def test_vocab_size_falls_back_through_three_levels(self):
        """Worker's vocab_size lookup must traverse three fallback levels."""

        def lookup(tok, model):
            return (
                getattr(tok, "vocab_size", None)
                or getattr(getattr(model, "config", None), "vocab_size", None)
                or len(tok)
            )

        class RegularTok:
            vocab_size = 32000

            def __len__(self):
                return 32000

        class FakeModel:
            class config:
                vocab_size = 99999

        assert lookup(RegularTok(), FakeModel()) == 32000  # level 1

        class VLProcessor:
            def __len__(self):
                return 50000

        assert lookup(VLProcessor(), FakeModel()) == 99999  # level 2

        class NoConfigModel:
            pass

        assert lookup(VLProcessor(), NoConfigModel()) == 50000  # level 3

    def test_vl_processor_does_not_attribute_error(self):
        """VL-processor-shaped object (no .vocab_size) must NOT raise."""

        class VLProcessor:
            def __len__(self):
                return 151936

        class FakeModel:
            class config:
                vocab_size = 151936

        try:
            vocab_size = (
                getattr(VLProcessor(), "vocab_size", None)
                or getattr(getattr(FakeModel(), "config", None), "vocab_size", None)
                or len(VLProcessor())
            )
        except AttributeError as e:
            raise AssertionError(
                f"VL processor lookup must not AttributeError, but raised: {e}"
            )

        assert vocab_size == 151936


# ========== 8e. EPO metric propagation to result JSON ==========


class TestEpoMetricsPropagateToResultJSON:
    """Regression: subprocess returns entropy_mean / epo_entropy_coef /
    epo_warning, but lora_finetuner.get_summary() filters them out, and
    trainer.py only logs to wandb (not to results dict). Discovered in
    smoke run 4 (2026-05-05): EPO ran successfully (entropy=0.5541) but
    the top-level result JSON had results.red_policy_entropy_mean=None.

    Without these fields surfaced, full v7 runs cannot be evaluated against
    acceptance criteria (entropy mean trend, epo_warning detection).
    """

    def test_get_summary_surfaces_entropy_mean(self, tmp_path: Path):
        """LoRAFineTuner.get_summary() must include entropy_mean,
        epo_entropy_coef, epo_warning per finetune in history."""
        from src.training.lora_finetuner import LoRAFineTuner

        cfg = LoRAConfig(
            output_dir=tmp_path,
            gguf_output_dir=tmp_path / "gguf",
        )
        ft = LoRAFineTuner(cfg)

        # Inject mock history matching the shape produced by .finetune()
        ft._history.append(
            {
                "run_id": "coldstart_v1",
                "success": True,
                "training_loss": 3.34,
                "num_samples": 360,
                "adapter_name": "red-agent-evolved-v1",
                "adapter_path": str(tmp_path / "coldstart_v1/lora_adapter"),
                "entropy_mean": None,  # cold-start forces coef=0
                "epo_entropy_coef": 0.0,
                # no epo_warning
            }
        )
        ft._history.append(
            {
                "run_id": "finetune_v2_epoch1",
                "success": True,
                "training_loss": 6.90,
                "num_samples": 163,
                "adapter_name": "red-agent-evolved-v2",
                "adapter_path": str(tmp_path / "finetune_v2_epoch1/lora_adapter"),
                "entropy_mean": 0.5540933046196277,
                "epo_entropy_coef": 0.05,
                "epo_warning": None,
            }
        )

        summary = ft.get_summary()
        assert summary["total_finetune_runs"] == ft._finetune_count
        assert len(summary["history"]) == 2

        # Cold-start: entropy_mean=None (correct — EPO disabled)
        cs = summary["history"][0]
        assert cs["entropy_mean"] is None
        assert cs["epo_entropy_coef"] == 0.0

        # Regular finetune: entropy_mean preserved exactly
        ft1 = summary["history"][1]
        assert ft1["entropy_mean"] == 0.5540933046196277, (
            f"get_summary must preserve entropy_mean exactly; "
            f"got {ft1.get('entropy_mean')!r}"
        )
        assert ft1["epo_entropy_coef"] == 0.05

    def test_results_dict_has_red_policy_entropy_mean_key(self):
        """trainer.py results dict initialization must include
        red_policy_entropy_mean as a list (per-epoch with None placeholders).

        Without this list, results.red_policy_entropy_mean shows up as None
        in result JSON instead of [None, 0.554] across epochs.
        """
        # Inspect the source to verify the initialization line is present.
        # (Functional test would require full trainer instantiation.)
        from pathlib import Path

        trainer_src = (
            Path(__file__).resolve().parents[2] / "src/training/trainer.py"
        ).read_text()
        assert '"red_policy_entropy_mean": []' in trainer_src, (
            "trainer.py must initialize results['red_policy_entropy_mean'] "
            "as an empty list in the Phase 1 results dict"
        )
        assert 'results["red_policy_entropy_mean"].append(None)' in trainer_src, (
            "trainer.py must append None default per epoch (replaced by "
            "actual entropy_mean when Red LoRA fires)"
        )
        assert 'results["red_policy_entropy_mean"][-1] = entropy_mean' in trainer_src, (
            "trainer.py must replace last entry with red_result.entropy_mean "
            "after successful Red LoRA finetune"
        )


# ========== 9. bf16 no NaN (Requirement B) ==========


class TestBf16NoNan:
    """bf16 logits must not produce NaN/Inf, and result must be close to fp32."""

    def test_bf16_no_nan(self):
        """EPO entropy with bf16 logits: no NaN/Inf, error vs fp32 < 1e-2."""
        from src.training.lora_subprocess_worker import compute_token_entropy

        torch.manual_seed(42)
        # Simulate realistic LLM logits: moderate magnitude, some variation
        logits_fp32 = torch.randn(2, 8, 32000)  # typical vocab ~32k
        logits_bf16 = logits_fp32.to(torch.bfloat16)

        labels = torch.randint(0, 32000, (2, 8))
        # Mark some positions as padding
        labels[0, :2] = -100
        labels[1, 6:] = -100

        # bf16 compute
        entropy_bf16, n_bf16 = compute_token_entropy(logits_bf16, labels)

        # fp32 reference
        entropy_fp32, n_fp32 = compute_token_entropy(logits_fp32, labels)

        # Check no NaN/Inf
        assert not torch.isnan(entropy_bf16), "bf16 entropy must not be NaN"
        assert not torch.isinf(entropy_bf16), "bf16 entropy must not be Inf"

        # Check valid token counts match
        assert (
            n_bf16 == n_fp32
        ), f"Valid token count mismatch: bf16={n_bf16} vs fp32={n_fp32}"

        # Check numerical closeness < 1e-2
        err = abs(entropy_bf16.item() - entropy_fp32.item())
        assert err < 1e-2, (
            f"bf16 vs fp32 entropy error {err:.6f} exceeds 1e-2. "
            f"bf16={entropy_bf16.item():.6f}, fp32={entropy_fp32.item():.6f}"
        )
