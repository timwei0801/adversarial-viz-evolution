"""Callsite wiring assert for exp28 (Step E2 online vision-LoRA).

This project has silently dropped yaml->dataclass wiring TWICE. Before burning
GPU, load exp28 through the REAL launcher path (load_config -> create_trainer_config)
and assert every load-bearing value actually reaches the TrainerConfig dataclass.
Prints actual values; raises AssertionError on any mismatch. No GPU, no training.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.exp7_vl7b_adversarial import load_config, create_trainer_config

CFG = ROOT / "experiments/configs/exp28_redcombo_vlora_online.yaml"


def approx(a: float, b: float, tol: float = 1e-12) -> bool:
    return abs(float(a) - float(b)) <= tol


def main() -> int:
    cfg = load_config(CFG)
    tc = create_trainer_config(cfg, seed=42, dry_run=False)

    checks: list[tuple[str, object, object, bool]] = []

    def chk(name: str, actual, expected, ok=None):
        if ok is None:
            ok = (actual == expected)
        checks.append((name, actual, expected, bool(ok)))

    # --- THE single new variable: eyes move ---
    chk("blue_head_train_vision_lora_online",
        getattr(tc, "blue_head_train_vision_lora_online", None), True)
    chk("blue_head_vision_lora_lr",
        getattr(tc, "blue_head_vision_lora_lr", None), 1e-5,
        approx(getattr(tc, "blue_head_vision_lora_lr", -1), 1e-5))
    chk("blue_head_encoder_adapter_path (set + exists)",
        getattr(tc, "blue_head_encoder_adapter_path", None),
        "outputs/exp28_fresh_vision_lora/lora_adapter",
        bool(getattr(tc, "blue_head_encoder_adapter_path", None))
        and Path(ROOT / "outputs/exp28_fresh_vision_lora/lora_adapter"
                 / "adapter_config.json").exists())

    # --- Step E carried over (must be IDENTICAL) ---
    chk("blue_head_train_online", getattr(tc, "blue_head_train_online", None), True)
    chk("blue_head_lr", getattr(tc, "blue_head_lr", None), 1e-4,
        approx(getattr(tc, "blue_head_lr", -1), 1e-4))
    chk("blue_head_misviz_mix_ratio (>=1.0 anchor, HARD)",
        getattr(tc, "blue_head_misviz_mix_ratio", None), 1.0,
        approx(getattr(tc, "blue_head_misviz_mix_ratio", -1), 1.0))
    chk("blue_critique_backend",
        str(getattr(tc, "blue_critique_backend", "")).lower(), "classifier_head")
    chk("blue_head_checkpoint_path (base head)",
        getattr(tc, "blue_head_checkpoint_path", None),
        "outputs/exp25cls/head_v1/head_best.pt",
        str(getattr(tc, "blue_head_checkpoint_path", "")).endswith(
            "outputs/exp25cls/head_v1/head_best.pt"))
    chk("blue_skip_training", getattr(tc, "blue_skip_training", None), True)

    # --- live image splits (forced by the eyes moving) ---
    chk("blue_head_misviz_image_split",
        getattr(tc, "blue_head_misviz_image_split", None), "train_small")
    chk("blue_head_eval_image_split",
        getattr(tc, "blue_head_eval_image_split", None), "test")
    chk("blue_head_eval_image_n",
        getattr(tc, "blue_head_eval_image_n", None), 256)

    # --- guards ---
    chk("blue_head_mid_frac_abort (Guard 2 HARD 0.15)",
        getattr(tc, "blue_head_mid_frac_abort", None), 0.15,
        approx(getattr(tc, "blue_head_mid_frac_abort", -1), 0.15))
    chk("blue_head_auc_regress_patience (neutralised 99)",
        getattr(tc, "blue_head_auc_regress_patience", None), 99)
    chk("blue_head_earlystop_patience (neutralised 99)",
        getattr(tc, "blue_head_earlystop_patience", None), 99)
    chk("blue_head_auc_baseline_dynamic",
        getattr(tc, "blue_head_auc_baseline_dynamic", None), True)

    # --- combo Red / oracle / data pool (must stay ON; variable isolation) ---
    chk("red_action_space (combo)",
        getattr(tc, "red_action_space", None), "combo")
    chk("red_data_source (misviz_pool)",
        getattr(tc, "red_data_source", None), "misviz_pool")
    chk("red_vuln_oracle_enabled",
        getattr(tc, "red_vuln_oracle_enabled", None), True)
    chk("training_mode (dual_grpo)",
        getattr(tc, "training_mode", None), "dual_grpo")
    chk("red_coldstart_sft_path (combo SFT)",
        getattr(tc, "red_coldstart_sft_path", None),
        "data/red_combo_coldstart_sft.jsonl",
        str(getattr(tc, "red_coldstart_sft_path", "")).endswith(
            "red_combo_coldstart_sft.jsonl"))
    chk("red_freeze (must be FALSE — Red co-evolves)",
        bool(getattr(tc, "red_freeze", False)), False)

    # --- run shape ---
    chk("phase1_epochs (full=10)", getattr(tc, "phase1_epochs", None), 10)
    chk("phase1_episodes_per_epoch", getattr(tc, "phase1_episodes_per_epoch", None), 8)
    chk("blue_head_save_dir (exp28)",
        getattr(tc, "blue_head_save_dir", None),
        "outputs/exp28_redcombo_vlora_online/head_ckpts",
        str(getattr(tc, "blue_head_save_dir", "")).endswith(
            "exp28_redcombo_vlora_online/head_ckpts"))

    # --- report ---
    width = max(len(n) for n, *_ in checks)
    all_ok = True
    print("=" * (width + 40))
    print("exp28 wiring assert (load_config -> create_trainer_config)")
    print("=" * (width + 40))
    for name, actual, expected, ok in checks:
        flag = "OK " if ok else "FAIL"
        if not ok:
            all_ok = False
        print(f"[{flag}] {name:<{width}} = {actual!r}"
              + ("" if ok else f"   (expected {expected!r})"))
    print("=" * (width + 40))
    if not all_ok:
        print("WIRING ASSERT FAILED — do NOT run.")
        return 1
    print("ALL WIRING CHECKS PASS — safe to run exp28.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
