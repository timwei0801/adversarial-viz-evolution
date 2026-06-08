#!/usr/bin/env python3
"""Generate the per-seed configs for exp32 (EXP-2 FRESH-from-scratch 3-seed).

想法2 — prove the adversarial online critic climbs to the supervised 0.80 band
WITHOUT warm-start (existence proof; rebuts "you only HELD someone else's 0.80").

Recipe = exp31 (EXP-2-stabilized) but with the ONE deliberate difference vs exp31:
the eyes+head START FRESH (delta-0 vision-LoRA + base offline head, IDENTICAL to
exp28-fresh / exp30) instead of warm-started from the offline Step-3 0.80 critic.
exp30 already ran this for seed 42 (audit EXP-2: fresh delta-0 CLIMBS to ~0.80);
this turns "single seed touches 0.80 from scratch" into ">=2 seeds climb to 0.80".

  base = exp30_redcombo_vlora_volmatched.yaml (fresh delta-0 + volume-matched online BCE)
  CHANGE ONLY (vs the exp30 base):
    1. per-seed blue_head_save_dir + experiment/output names so seeds don't clobber.
  KEEP the exp30 fresh start (the WHOLE POINT — do NOT warm-start):
    blue_head_checkpoint_path        = outputs/exp25cls/head_v1/head_best.pt   (base head)
    blue_head_encoder_adapter_path   = outputs/exp28_fresh_vision_lora/lora_adapter (delta-0)
  KEEP guards ON (this is NOT the record-only exp31 audit):
    blue_head_mid_frac_abort         = 0.15   (HARD over-flagger/bimodal-relapse abort)
  KEEP the climb-recording knobs (deploy = best-Youden peak, post-hoc full-test):
    blue_head_auc_regress_patience   = 99     (record full climb, select peak post-hoc)
    blue_head_earlystop_patience     = 99
  KEEP load-bearing "iron rules":
    blue_head_misviz_mix_ratio = 1.0     (1:1 Misviz anchor; cutting it = forgetting)
    blue_head_lr               = 1e-4    (low; 5x = Step2-B disaster)
    blue_head_vision_lora_lr   = 1e-5    (low)
    blue_head_online_anchor_n  = 1024    (EXP-2 volume)
    blue_head_online_minibatch = 8       (~129 opt-steps/epoch)
    phase1_epochs              = 20
    grpo_prompts_per_step      = 5       (~8 red imgs/epoch; NOT scaling red here)
    vllm.gpu_memory_utilization = 0.45   (robustness vs NVML cudaMalloc-retry)
"""
import copy
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
BASE = HERE / "exp30_redcombo_vlora_volmatched.yaml"
SEEDS = [42, 123, 456]
EXP = "exp32_exp2fresh_3seed"

# The FRESH start (NOT warm-start) — identical to exp28-fresh / exp30. Asserted, not set.
FRESH_HEAD = "outputs/exp25cls/head_v1/head_best.pt"
FRESH_ADAPTER = "outputs/exp28_fresh_vision_lora/lora_adapter"


def main() -> None:
    with open(BASE) as f:
        base_cfg = yaml.safe_load(f)

    for seed in SEEDS:
        cfg = copy.deepcopy(base_cfg)

        # --- experiment identity ---
        cfg["experiment"]["name"] = EXP
        cfg["experiment"]["description"] = (
            "EXP-2 FRESH-from-scratch: EXP-2 volume-matched online BCE (anchor 1024 + "
            "minibatch 8 ~129 opt-steps/epoch x 20 ep), FRESH delta-0 vision-LoRA + base "
            "offline head (identical start to exp28-fresh / exp30 — NOT warm-started). "
            "Existence proof that the adversarial online critic CLIMBS from delta-0 to "
            "the supervised ~0.80 band without being handed the offline 0.80 critic. "
            "Guards ON (mid_frac<0.15 HARD abort); deploy = best-Youden peak ckpt "
            "(post-hoc, full-test n=2343). 3 seeds [42,123,456] to turn 'single seed "
            "touches 0.80 from scratch' (exp30) into '>=2 seeds climb to 0.80'."
        )
        cfg["reproducibility"]["seeds"] = [seed]  # decoy field (script reads --seed); set for clarity

        tr = cfg["training"]
        # --- THE WHOLE POINT: keep the FRESH delta-0 start (do NOT warm-start) ---
        assert tr["blue_head_checkpoint_path"] == FRESH_HEAD, tr["blue_head_checkpoint_path"]
        assert tr["blue_head_encoder_adapter_path"] == FRESH_ADAPTER, tr["blue_head_encoder_adapter_path"]
        # --- guards ON (this is NOT the exp31 record-only audit) ---
        assert tr["blue_head_mid_frac_abort"] == 0.15, tr["blue_head_mid_frac_abort"]
        # climb-recording: full run, post-hoc best-Youden selection
        assert tr["blue_head_auc_regress_patience"] == 99
        assert tr["blue_head_earlystop_patience"] == 99
        # --- per-seed head_ckpts dir (literal path -> must be seed-distinct) ---
        tr["blue_head_save_dir"] = f"outputs/{EXP}_seed{seed}/head_ckpts"

        # --- iron-rule assertions (fail loud if base drifted) ---
        assert tr["blue_head_misviz_mix_ratio"] == 1.0, tr["blue_head_misviz_mix_ratio"]
        assert tr["blue_head_lr"] == 1.0e-4, tr["blue_head_lr"]
        assert tr["blue_head_vision_lora_lr"] == 1.0e-5, tr["blue_head_vision_lora_lr"]
        assert tr["blue_head_online_anchor_n"] == 1024
        assert tr["blue_head_online_minibatch"] == 8
        assert tr["phase1_epochs"] == 20
        assert cfg["reward"]["grpo_prompts_per_step"] == 5
        assert cfg["vllm"]["gpu_memory_utilization"] == 0.45

        # --- output / log identity (auto seed-suffixed by entry script, but stamp the base name) ---
        cfg["output"]["base_dir"] = f"outputs/{EXP}"
        cfg["output"]["checkpoint_dir"] = f"checkpoints/{EXP}"
        cfg["output"]["log_dir"] = f"logs/{EXP}"
        cfg["logging"]["wandb_run_name"] = EXP

        out_path = HERE / f"{EXP}_seed{seed}.yaml"
        with open(out_path, "w") as f:
            f.write(
                "# AUTO-GENERATED by experiments/configs/gen_exp32_configs.py\n"
                "# EXP-2 FRESH-from-scratch 3-seed (delta-0 + volume-matched + best-Youden deploy).\n"
                f"# seed={seed}. Do not hand-edit; edit the generator + re-run.\n"
            )
            yaml.safe_dump(cfg, f, sort_keys=False, default_flow_style=False, width=120)
        print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
