"""
Adversarial Trainer Implementation

Implements the two-phase training framework:
- Phase 1: Red vs Blue adversarial training
- Phase 2: Generator self-evolution with evolved Critic

Issue #12: 實作對抗訓練迴圈
"""

import io
import json
import math
import os
import random
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from loguru import logger
from PIL import Image

from ..agents.blue_agent import BlueAgent
from ..agents.generator import GeneratorAgent
from ..agents.red_agent import RedAgent, Severity
from ..data.chart_config import AxisConfig, ChartConfig
from ..rendering import render_chart
from .attack_reference_pool import AttackReferencePool
from .curriculum import (
    AdaptiveCurriculumScheduler,
    CurriculumConfig,
    CurriculumScheduler,
    FixedMixCurriculum,
    LevelTransition,
)
from .episode_collector import EpisodeCollector, EpisodeCollectorConfig
from .lora_finetuner import LoRAConfig, LoRAFineTuner
from .red_episode_collector import RedEpisodeCollector, RedEpisodeCollectorConfig
from .reward import RewardCalculator, RewardConfig

if TYPE_CHECKING:
    from ..agents.blue_agent.agent import DetectionMode

# ========== Configuration ==========


def _serialise_sample_data(
    sample_data: Any, max_rows: int = 200
) -> Optional[Dict[str, Any]]:
    """Fix 3 (2026-06-02): serialise a DataFrame to a JSON-safe column->list dict
    so the REAL sample_data can ride the /critique payload and the reward
    metadata. Datetime columns -> ISO strings; numpy scalars -> native via
    Series.tolist(); capped at ``max_rows`` (synthetic charts are tiny). Returns
    None on any failure so the renderers fall back to deterministic minimal data."""
    try:
        df = sample_data
        if df is None or getattr(df, "empty", True):
            return None
        if len(df) > max_rows:
            df = df.iloc[:max_rows]
        out: Dict[str, Any] = {}
        for c in df.columns:
            col = df[c]
            if str(col.dtype).startswith("datetime"):
                out[str(c)] = [None if v is None else str(v) for v in col.tolist()]
            else:
                out[str(c)] = col.tolist()
        return out
    except Exception:
        return None


@dataclass
class TrainerConfig:
    """Configuration for adversarial training."""

    # Phase 1 settings
    phase1_epochs: int = 100
    phase1_episodes_per_epoch: int = 100  # Issue #41: 50→100 to reduce variance

    # Phase 2 settings
    phase2_epochs: int = 50
    phase2_episodes_per_epoch: int = 100

    # General settings
    batch_size: int = 32
    checkpoint_frequency: int = 10
    eval_frequency: int = 5

    # Paths
    output_dir: Path = field(default_factory=lambda: Path("outputs"))
    checkpoint_dir: Path = field(default_factory=lambda: Path("checkpoints"))
    log_dir: Path = field(default_factory=lambda: Path("logs/training"))

    # Logging
    use_wandb: bool = True
    wandb_project: str = "adversarial-viz-evolution"
    wandb_entity: Optional[str] = None
    wandb_run_name: Optional[str] = None

    # Curriculum
    use_curriculum: bool = True
    use_adaptive_curriculum: bool = True  # Use AdaptiveCurriculumScheduler
    curriculum_config: CurriculumConfig = field(default_factory=CurriculumConfig)

    # Reward
    reward_config: RewardConfig = field(default_factory=RewardConfig)

    # Early stopping
    patience: int = 10
    min_delta: float = 0.001

    # Red Agent reward settings
    red_diversity_bonus: float = 0.1  # Bonus for using diverse strategies
    red_subtlety_bonus: float = 0.15  # Bonus for subtle deception

    # exp5d: explicit combo-repetition penalty in Red freeform reward.
    # Motivation: 4/4 exp5b+5c runs converge to the same attractor combo
    # (baseline+color+truncated). Reward-magnitude tuning alone (exp5c)
    # failed to break this attractor. exp5d adds a direct penalty that
    # decays when the same combo is repeated within a rolling window.
    # r_combo_penalty = (1 - recent_same_combo_count / window_size) ** power.
    # weight=0 preserves exp5 / exp5b / exp5c behaviour (no penalty).
    red_combo_penalty_weight: float = 0.0
    red_combo_penalty_window: int = 50

    # exp5e: penalty curve shape. power=1 is the linear exp5d formula;
    # power>1 (e.g. 2.0) makes the penalty superlinear so high
    # repetition rates pay disproportionately more. Tested motivation:
    # exp5d2 showed weight=0.10 with linear shape produced only ~5pp
    # top-1 reduction per curriculum level, leaving the attractor at
    # 45% even at L5. Superlinear shape targets the high-repetition
    # region (n/window > 0.5) more aggressively while leaving the
    # low-repetition region (n/window < 0.2) close to the linear case.
    red_combo_penalty_power: float = 1.0

    # exp6sysopt: monotonic learnability reward (modular flag, default off).
    # v1 (default) keeps the exp5/5b/5c/5d/5d2/5e behaviour: peak at 0.5.
    # v2 rewards true deception success (undetected = max) and treats
    # detected attacks linearly by distance from threshold. Designed to
    # break the threshold(0.5)/learnability(peak 0.5) deadlock observed
    # 7/7 across exp5*. The detection_threshold should match the Blue
    # config's confidence_threshold (e.g. 0.4 for exp6sysopt).
    red_learnability_v2: bool = False
    red_learnability_detection_threshold: float = 0.5

    # exp6sysopt-followup B: empirical-success-aware reward (R_empirical_success).
    # Motivation: audit shows attacker history contains combos with 33% success rate
    # (cherry+color) that Red ignores in favour of the 5.3%-success attractor
    # (baseline+color+truncated). This reward signals the observed per-combo
    # success rate from recent episode history, guiding Red to prefer combos
    # that actually evade Blue. weight=0 disables entirely — backwards
    # compatible with all prior runs (exp5, 5b, 5c, 5d, 5d2, 5e, exp6sysopt v1-v5).
    # Ref: OpenAI "Diverse and Effective Red Teaming" (arXiv:2412.18693).
    red_empirical_success_weight: float = 0.0
    red_empirical_success_window: int = 100  # rolling history window per combo
    red_empirical_success_cold_start: int = 5  # min obs before using actual rate

    # exp9a (Input-Aware Reward, 2026-05-09):
    # Direct mitigation of input-agnostic reward signal identified by §4.5
    # diagnosis (η²(input)=0.013 on v8d). Adds a per-input rolling baseline
    # and credits Red with the advantage (current_reward - input_baseline).
    # Mechanism: GRPO-style within-group normalization implemented at the
    # reward level (without changing the optimization framework). Forces
    # Red to discover input-conditional strategies because the same combo
    # cannot win on every input — each input has its own moving average.
    # weight=0 preserves all prior runs (v5..v8d) bit-for-bit.
    # Phase A/B/C weights schedule into _get_red_reward_weights when > 0.
    red_input_aware_weight_warmup: float = 0.0  # progress < 0.1
    red_input_aware_weight_attack: float = 0.0  # 0.1 <= progress < 0.6
    red_input_aware_weight_explore: float = 0.0  # progress >= 0.6
    red_input_aware_history_window: int = 50  # per-input rolling window
    red_input_aware_cold_start: int = 5  # min obs before computing advantage
    red_input_aware_advantage_clamp: float = 0.3  # |advantage| <= clamp

    # exp9b (2026-05-11): fixed baseline alternative to rolling mean.
    # v9a-fix 30-epoch (seed 42, 2026-05-11) showed mechanism correct
    # (η²(input) 0.131 mean) but Red lost to v8d on ep14-29 because the
    # rolling baseline drifts with Red's behaviour — advantage signal
    # self-cancels (IA_adv mean +0.003).  v9b uses pre-measured v8d
    # per-input baselines so advantage = base_reward - constant.
    # When `use_fixed_baseline=True`, the rolling history is bypassed.
    # If a chart_type has no entry in the dict, falls back to rolling.
    red_input_aware_use_fixed_baseline: bool = False
    red_input_aware_fixed_baselines: Dict[str, float] = field(default_factory=dict)

    # Blue Agent reward settings
    blue_confidence_bonus: float = 0.1  # Bonus for high-confidence correct detection
    blue_false_positive_penalty: float = 0.3  # Penalty for false positives

    # Blue Agent detection mode for ablation study
    # "comprehensive" (default), "config_aware", "visual_only"
    blue_detection_mode: str = "comprehensive"

    # Negative sample settings (Issue #41)
    negative_sample_ratio: float = 0.2  # Ratio of clean charts in training

    # Rendering settings
    render_dpi: int = 150
    save_sample_charts: bool = True
    sample_charts_per_epoch: int = 5

    # LoRA fine-tuning settings (Issue #46)
    enable_lora_finetune: bool = False  # Enable Blue Agent LoRA fine-tuning
    lora_config: LoRAConfig = field(default_factory=LoRAConfig)
    episode_collector_config: EpisodeCollectorConfig = field(
        default_factory=EpisodeCollectorConfig
    )

    # Red Agent LoRA fine-tuning settings (Issue #49)
    enable_red_lora_finetune: bool = False  # Enable Red Agent LoRA fine-tuning
    red_lora_config: LoRAConfig = field(
        default_factory=lambda: LoRAConfig(
            ollama_model_name="red-agent-evolved",
            output_dir=Path("outputs/red_lora_checkpoints"),
            gguf_output_dir=Path("outputs/red_gguf_models"),
        )
    )
    red_episode_collector_config: RedEpisodeCollectorConfig = field(
        default_factory=RedEpisodeCollectorConfig
    )
    red_lora_finetune_offset: int = 10  # Design 6: Larger stagger for stability

    # Issue #49 Phase 1: Red Agent cold-start SFT data path
    red_coldstart_sft_path: Optional[str] = None

    # v24g (2026-05-27): pre-trained Blue SFT adapter to use as the GRPO
    # starting point instead of running a fresh Blue cold-start SFT. When set,
    # `_train_phase1` populates `self.blue_lora_finetuner.coldstart_adapter_path`
    # so `_resolve_prior_adapter("blue")` returns this adapter on the first
    # epoch. Use case: Stage B GRPO-on-SFT (Bug I fix).
    blue_coldstart_adapter_path: Optional[str] = None

    # v24i (2026-05-27, Bug K fix #2A): force Blue training batch to be
    # roughly 50/50 misleading/valid by up-sampling the minority class.
    # Default True. Set False for ablation tests.
    blue_force_balanced_batch: bool = True

    # v24j (2026-05-28, Bug K fix #2B): inject HTP valid samples into the
    # Active Attacks SFT batch so Blue doesn't learn "everything is
    # misleading" every refresh. Default True. Set False for ablation.
    active_attacks_inject_valid: bool = True

    # EPO: Entropy-regularized Policy Optimization for Red LoRA finetune.
    #
    # Motivation: Phase 1 experiments (exp5 through exp6sysopt v6e) identified
    # policy entropy collapse as the root cause of attractor lock-in. Reward
    # signal changes alone cannot break a low-entropy policy — the gradient
    # path is closed. EPO adds an entropy bonus to the SFT loss to maintain
    # sufficient policy diversity during LoRA finetuning.
    #
    # Reference: arXiv:2509.22576 "EPO: Entropy-regularized Policy Optimization
    # for LLM Agents". Original paper applies entropy bonus in PPO; this
    # implementation adapts the concept to SFT-based LoRA finetune (see
    # SFT-to-PPO Adaptation note in docs/dev_log/2026-05-03-epo-implementation.md).
    #
    # epo_entropy_coef: Beta coefficient for entropy bonus term.
    #   loss = sft_loss - epo_entropy_coef * H(pi_theta)
    #   Default 0.0 disables EPO entirely (backwards compatible with all
    #   prior runs: exp5, exp5b-e, exp6sysopt v1-v6e).
    #   Recommended value for exp7: 0.05 (see scale analysis in plan doc).
    #
    # epo_apply_to: Which agent LoRA finetune to apply EPO to.
    #   "red" (default) — Red LoRA only, per Phase 1 diagnosis.
    #   "both" — Red + Blue (not recommended; Blue entropy is not the issue).
    #   Cold-start SFT always uses coef=0 regardless of this setting.
    #
    # epo_min_entropy_threshold: If > 0, skip EPO penalty when H < threshold.
    #   0.0 (default) means always apply EPO when coef > 0. Future use.
    epo_entropy_coef: float = 0.0
    epo_apply_to: str = "red"
    epo_min_entropy_threshold: float = 0.0

    # ---- exp8 Pilot A: GAPO frequency penalty ----
    # Mechanism: penalise combos that appear more than `gapo_frequency_threshold`
    # fraction of recent rollouts in a sliding window of size
    # `gapo_frequency_window`.  penalty = -gapo_frequency_penalty_weight *
    # max(0, freq - threshold).  weight=0.0 disables entirely (backwards compat).
    # Reference: GAPO (arXiv:2511.12596) frequency-aware reward shaping.
    gapo_frequency_penalty_weight: float = 0.0  # 0 = disabled
    gapo_frequency_window: int = 100  # sliding window size (episodes)
    gapo_frequency_threshold: float = 0.4  # penalise when freq > 40 %

    # ---- exp8 Pilot B: Count-based curiosity intrinsic reward ----
    # Mechanism: add +beta/sqrt(count[combo]+1) to Red reward, where count is
    # cumulative across the whole training run.  Encourages exploration of
    # low-frequency combos.  coef=0.0 disables entirely (backwards compat).
    # Reference: MERCI (arXiv:2510.16614) count-based intrinsic reward.
    curiosity_bonus_coef: float = 0.0  # 0 = disabled (beta in the formula)

    # ---- exp8 Pilot C: RAGEN-2 SNR-Aware Filtering ----
    # Mechanism: for each prompt collect N rollouts, keep only those with
    # reward variance above the keep_quantile-th percentile for LoRA training.
    # This filters out low-signal (attractor) prompts that do not differentiate
    # the policy.  Enabled flag is read by _run_phase1_epoch; full
    # implementation is gated on this flag.
    # Reference: RAGEN-2 (arXiv:2604.06268) SNR-Aware Filtering.
    snr_aware_filtering_enabled: bool = False
    snr_aware_n_rollouts: int = 4  # rollouts per prompt when enabled
    snr_aware_keep_quantile: float = 0.5  # keep top 50 % by reward variance

    # Reproducibility
    seed: Optional[int] = None  # Random seed for reproducibility

    # v12 pilot: reward-side soft-ban for attractor diagnostic.
    # Multiplies final red_reward by `v12_attractor_softban_multiplier` when the
    # episode's strategy_combo contains any misleader type in
    # `v12_attractor_softban_types`.
    # 0.05 preserves a small gradient (vs hard 0.0 which loses learning signal).
    # Diagnostic, NOT a proposed solution — we use this to distinguish:
    #   (A) attractor is reward-landscape internal (Red will pick next-best combo)
    #   (B) attractor is Pareto-optimal (overall reward collapses)
    #   (C) attractor was LoRA lock-in (true diversification emerges)
    v12_attractor_softban_enabled: bool = False
    v12_attractor_softban_types: List[str] = field(default_factory=list)
    v12_attractor_softban_multiplier: float = 0.05

    # ---- v14 GRPO mode ----
    # Switch between SFT (all v1-v12 experiments) and GRPO (v14+) training.
    # Default "sft" preserves 100% backward compatibility — existing yamls
    # that do not set training_mode will continue to use the SFT path unchanged.
    #
    # Motivation: v12 confirmed attractor is SFT-Pareto-optimal. SFT reward
    # shaping cannot escape it because SFT optimises ranking not reward magnitude.
    # GRPO uses policy gradient with group-relative advantage, directly pushing
    # down probability of attractor combos when they yield low advantage.
    #
    # Implementation notes:
    # - GRPO path uses lora_subprocess_worker_grpo_red.py (Red, HF generate rollout)
    # - v15 dual-GRPO additionally uses lora_subprocess_worker_grpo_blue.py
    # - vLLM rollout not supported (smoke S4 FAIL, confirmed with Unsloth PEFT)
    # - Base model VL-3B (3B actor + 7B Blue critic fits 48GB single GPU)
    # - group_size=8 validated at 14.1 GB VRAM in mini-pilot (eb86757)
    training_mode: str = "sft"  # "sft" | "grpo" | "dual_grpo"
    grpo_group_size: int = 8  # num_generations per prompt
    grpo_use_vllm: bool = False  # always False (HF generate fallback)
    grpo_max_completion_length: int = 256  # Red JSON ~150-200 tokens
    grpo_temperature: float = 1.0  # generation temperature
    grpo_beta: float = 0.04  # KL coefficient (TRL default)
    grpo_simplified_reward: bool = False  # True = 2-dim fallback (OOM safeguard)
    # Number of prompts to include in each GRPO step (outer loop controls batch)
    grpo_prompts_per_step: int = 5  # prompts per GRPOTrainer.train() call
    # v14 upgrade: real Blue HTTP callback (replaces keyword surrogate)
    grpo_use_real_blue: bool = True  # True = BlueInferenceServer (option B)
    grpo_blue_server_timeout: float = 30.0  # per-critique HTTP timeout (seconds)
    grpo_blue_server_max_concurrent: int = 8  # reserved for v14b parallel upgrade

    # ---- v15 dual-GRPO co-evolution (Phase 1 scaffolding) ----
    # Red GRPO mirrors of the v14 fields above (kept as separate names so v15
    # outer loop can dispatch on agent without touching v14 grpo_* defaults
    # used by SFT-path tests). Backward compat: when not set in yaml, the v15
    # config-loader copies the v14 grpo_* defaults across.
    red_grpo_group_size: int = 8
    red_grpo_temperature: float = 1.0
    red_grpo_beta: float = 0.04
    red_grpo_use_real_blue: bool = True

    # Blue GRPO (v15 new — Phase 2 will consume; Phase 1 only wires defaults)
    blue_grpo_group_size: int = 8
    blue_grpo_temperature: float = 0.7  # lower than Red (Blue conservative)
    blue_grpo_beta: float = 0.10  # higher than Red (avoid collapse)
    blue_grpo_max_completion_length: int = 512
    blue_grpo_reward_alpha: float = 0.6  # Brier weight (legacy v15 path)
    blue_grpo_reward_beta: float = 0.4  # Binary weight (legacy v15 path)

    # ---- v16 reward redesign (master spec §2.2 / §2.4) ----
    # Blue 4-component asymmetric + auxiliary reward. Weights LOCKED per
    # master spec; do NOT tune. See src/training/blue_reward.py.
    blue_reward_w_cal: float = 0.30
    blue_reward_w_bin: float = 0.30
    blue_reward_w_asym: float = 0.25
    blue_reward_w_aux: float = 0.15
    blue_reward_class_weight_misleading: float = 2.0
    blue_reward_class_weight_valid: float = 1.0
    # v22 Wave 2a: calibration formula. "brier" (default) preserves all
    # v17-v21 behaviour. "log_loss" swaps the (1 - Brier) calibration term
    # with a normalised log-loss (eps=0.02 clip) to test whether harsher
    # boundary penalty + stronger mid-range gradient breaks the binary
    # {0, 1} policy attractor confirmed in v22 Wave 1b.
    blue_reward_calibration_type: str = "brier"

    # ---- v22c Red r_learnability shape (Phase C co-evolution recovery) ----
    # Default "step" preserves v9-v22b numerics (plateau at blue_conf<thresh,
    # linear decay after). The plateau is the root cause of Red mode collapse:
    # once Red finds any combo with blue_conf<0.4, EVERY rollout of that combo
    # gets r_learnability=1.0 → group-flat reward → zero GRPO advantage → no
    # gradient to diversify combos.
    # "tent" (v22c-A): 4*c*(1-c), peak 1.0 at blue_conf=0.5. Rewards subtle
    # attacks (make Blue UNSURE), removes the 1.0 plateau entirely.
    # "trap_aware" (v22c-B): ChartCynics-style asymmetric: +1.0..+fool_max when
    # Blue is fooled (scaled by mean detection_difficulty/5.0 of emitted types);
    # catch_min..0 when caught (scaled identically — easy traps caught cost more).
    red_learnability_shape: str = "step"
    red_learnability_trap_fool_max: float = 2.0
    red_learnability_trap_catch_min: float = -2.0

    # ---- v25-oracle: input-relative severity gate on r_learnability ----
    # When True, the Red worker multiplies r_learnability by the oracle severity
    # (src.evaluation.input_relative_severity) of Red's emitted attack for THIS
    # chart's data range + type. Makes a fixed attack score differently per input
    # (eta^2(input)>0) -> breaks Red's cross-input mode collapse. Multiplicative
    # (NOT additive — additive repeats v9c/v17). Default False keeps v17-v24
    # numerics byte-identical. Floor adds a non-zero base multiplier for
    # applicable-but-low-severity attacks (0.0 = pure gate, hard x0 still applies
    # to chart-type-inapplicable attacks via the oracle's applicability gate).
    red_vuln_oracle_enabled: bool = False
    red_vuln_gate_floor: float = 0.0

    # ---- Step D: red-combo two-layer attack (2026-06-02) ----
    # red_action_space "freeform" (default, byte-identical to v17-v25) | "combo".
    # In "combo" mode Red emits {attacks:[{misleader_type, severity}]} executed by
    # the fixed RedComboPipeline (guaranteed-correct labels, only the 12 Step-C
    # usable manipulators). red_data_source "toy" (default 4 generators) |
    # "misviz_pool" (real Misviz data tables via MisvizDataPool).
    red_action_space: str = "freeform"
    red_data_source: str = "toy"

    # ---- v22c Blue aux trap-weighting (Phase C co-evolution recovery) ----
    # Default False preserves v17-v22b numerics. When True, weight Blue's
    # main_issues_hit_rate by detection_difficulty/5.0 — catching a
    # CONTEXT_OMISSION (difficulty 5) is worth 5x catching TRUNCATED_AXIS
    # (difficulty 1). Pairs with red_learnability_shape="trap_aware".
    blue_reward_aux_trap_weighting: bool = False

    # ---- v21 Blue training data mixer (master spec v21) ----
    # Per-epoch Blue training set is augmented with external real-world charts:
    #   - MisleadingChartQA (~305 images) — labeled "misleading", types parsed
    #     from filename pattern "MS_(?P<type>\w+?)_(bar|line|pie|...)_chart_N.jpeg"
    #   - HTP (~200 images) — labeled "valid", no misleader types
    # Ratios are relative to the per-epoch Red attack count: if Red emits 40
    # attacks and chartqa_ratio=0.30, we add round(40 * 0.30) = 12 ChartQA
    # samples (sampled WITHOUT replacement per epoch, with replacement across
    # epochs).  Default DISABLED (0.0) so v17/v18/v19/v20 yamls stay bit-identical.
    blue_mix_chartqa_ratio: float = 0.0
    blue_mix_htp_ratio: float = 0.0
    chartqa_data_dir: str = "data/external/MisleadingChartQA/figures"
    htp_data_dir: str = "data/external/HTP/image"

    # Red anti-empty: r_modification_count 6th reward dim (v16.2). When
    # Red emits modifications=[], this term subtracts ~0.15 from the
    # 6-dim reward, breaking the v15 empty-mods reward hack.
    red_mod_count_weight: float = 0.15

    # ---- v20 degenerate-image filter (Red side, master spec v20) ----
    # Detects rendered_attacks/*.png with zero/sparse data primitives (Red
    # produced an "empty" chart — title + grid only). Defaults DISABLED
    # (penalty=0.0 → inspection-only mode that still populates counts in
    # GRPOWorkerResult.red_degenerate_n_* for post-hoc audit). When penalty
    # > 0 the Red worker subtracts the value from each degenerate rollout's
    # reward, and (if skip_blue=True) drops it from Blue's training data so
    # Blue does not learn on garbage. See
    # docs/analysis/2026-05-20-v20-phase1-degeneration-scan.md.
    red_degenerate_penalty: float = 0.0
    red_degenerate_skip_blue: bool = True
    # W2 (2026-05-23) — when True, route the degen filter through the new
    # src.training.render_validator (adds degenerate_axis check, all Critical
    # per D3 lenient). Decouples from penalty: combining
    # `red_render_gate_strict=true` + `red_degenerate_penalty=0.0` +
    # `red_degenerate_skip_blue=true` gives the W2 "skip-blue-only" mode that
    # cleans Blue's training data without biasing Red's reward (v20's penalty
    # path collapsed Blue to constant-negative — see docs/analysis/
    # 2026-05-20-v20-degenfilter-final-result.md).
    red_render_gate_strict: bool = False

    # ---- v17 DIVER diversity-incentivized exploration (master spec v17) ----
    # Group-level Jaccard-based diversity bonus with Blue-conditional gating.
    # Defaults DISABLED (weight 0.0) so v15/v16 yamls do not accidentally
    # start applying DIVER bonus; the v17 yaml explicitly sets weight to 0.5.
    # When weight > 0, the Red GRPO worker computes a per-completion bonus
    # via :func:`src.training.diver_reward.compute_diver_bonus_per_completion`
    # and adds it to the 6-dim reward.
    red_diver_weight: float = 0.0
    red_diver_clip: float = 1.0
    red_diver_gate_threshold: float = 0.5

    # ---- v18.1 NGRPO + SPIRAL RAE advantage-arithmetic fixes ----
    # Targets the v17 Blue binary-policy collapse (deep-dive memo
    # project_exp17_diver_deep_dive.md).  Defaults DISABLED so existing
    # v15/v16/v17 yamls preserve their vanilla GRPO behaviour bit-exactly.
    #
    # NGRPO (arXiv:2509.18851) — virtual r_max sample augments the group
    # mean/std so homogeneous-zero groups still produce non-zero gradient;
    # ΣA<0 negative bias pushes policy entropy up (exploration).
    #
    # SPIRAL RAE (arXiv:2506.24119, ICLR 2026) — per-role EMA baseline
    # replaces group-mean normalization with a cross-batch baseline that
    # tracks role-specific reward distribution.  When opponent (Red) shifts
    # under DIVER, Blue's baseline does NOT get dragged along.
    #
    # Both flags can be enabled together; combined dispatcher in
    # ngrpo_advantage.compute_combined_advantages stacks NGRPO then RAE.
    #
    # When use_spiral_rae=True, the baseline JSON file lives at
    # ``{output.base_dir}/rae_baselines.json`` (auto-derived if rae_baseline_path
    # left as empty string).  Both Red and Blue workers share this single file
    # with separate "red" / "blue" keys.
    use_ngrpo: bool = False
    ngrpo_r_max: float = 1.0
    use_spiral_rae: bool = False
    rae_alpha: float = 0.9
    rae_baseline_path: str = ""  # "" → auto-derived from output_dir

    # ---- v22 Wave 2b: GOPO rank-based advantage (arXiv:2602.03876) ----
    # Replaces GRPO's z-score (mean-mean / std) within-group advantage with
    # WITHIN-GROUP RANK normalised to [-1, +1]. Targets the gradient-vanishing
    # failure mode when group rollouts produce identical rewards (binary
    # attractor). Takes priority over NGRPO when both enabled. RAE baseline
    # still applies on top if use_spiral_rae=True.
    use_gopo: bool = False

    # ---- v19a DAPO Clip-Higher (arXiv:2503.14476 ByteDance Mar 2025) ----
    # TRL 0.24 native: GRPOConfig(epsilon=..., epsilon_high=...).  When both
    # left None → vanilla GRPO (symmetric clip eps=0.2). DAPO recommendation:
    # epsilon=0.20, epsilon_high=0.28 — decouples upper clip so low-prob
    # exploratory tokens aren't clipped aggressively, opposing entropy collapse.
    # Stacks transparently with NGRPO+RAE (those only modify advantages).
    dapo_epsilon: Optional[float] = None
    dapo_epsilon_high: Optional[float] = None

    # ---- v19d Active Attacks (arXiv:2509.21947, 2025) ----
    # Periodically (every K epochs) run a supervised cross-entropy SFT pass on
    # Blue using Red's recent successful attacks with hard labels.  Targets
    # the Red-mode-collapse failure mode observed in v19a/v19b/v19c (where
    # GRPO advantage degeneracy on homogeneous groups blocks Blue from
    # adapting).  Default OFF so all prior yamls stay bit-identical.
    active_attacks_enabled: bool = False
    active_attacks_every_k_epochs: int = 2
    active_attacks_replay_buffer_size: int = 200
    active_attacks_replay_mix_ratio: float = 0.5  # fraction of replay vs current-epoch
    active_attacks_lr: float = 5e-5

    # Fixed curriculum mix (v15 replaces dynamic threshold which stuck at L1)
    curriculum_use_fixed_mix: bool = False
    fixed_mix_l1: float = 0.30
    fixed_mix_l2: float = 0.50
    fixed_mix_l3: float = 0.20

    # AdapterSwapManager (Phase 0 — already in repo; Phase 1 surfaces config)
    adapter_swap_max_retries: int = 2
    adapter_swap_shutdown_timeout: float = 60.0
    adapter_swap_startup_timeout: float = 120.0
    adapter_swap_gpu_release_timeout: float = 30.0

    # Option A (v25grpo, 2026-05-29): Blue critique backend selector.
    #   "generative"      — legacy BlueInferenceServer wrapping a Blue LoRA
    #                       VLM (v17-v24m default).
    #   "classifier_head" — HeadInferenceServer wrapping the v25cls
    #                       classifier head on frozen Qwen2.5-VL-7B vision
    #                       encoder. Read by ``_ensure_adapter_swap_manager``
    #                       to pick the server_factory branch.
    # Default preserves all v17-v24m yamls bit-identical.
    blue_critique_backend: str = "generative"
    # Path to a v25cls head .pt (head_state_dict + hidden_dim + mlp_dim).
    # Required when blue_critique_backend == "classifier_head".
    blue_head_checkpoint_path: Optional[str] = None
    # Option A Step 3 (做法1): optional vision-tower LoRA adapter dir to load
    # on the frozen encoder (the HeadInferenceServer loads base + this LoRA and
    # runs its forward under bf16 autocast). Pair with the matching LoRA-trained
    # head in blue_head_checkpoint_path. None = frozen base (Step 1/2 behaviour).
    blue_head_encoder_adapter_path: Optional[str] = None
    # When True, skip the Blue GRPO + Active Attacks SFT branches of
    # ``_run_dual_grpo_epoch`` entirely. Used for Option A Step 1 to verify
    # the head-based reward path with NO Blue training. (Step 2 enables
    # online head BCE separately via blue_head_train_online below.)
    blue_skip_training: bool = False

    # Option A Step 2 (2026-05-29) — online BCE updates on the v25cls
    # classifier head per dual-GRPO epoch. Only meaningful when
    # blue_critique_backend == "classifier_head". When True, after each
    # Red phase the trainer extracts vision features from Red's rendered
    # attacks, mixes them with a sample from a Misviz `train_small`
    # cached-features pool, runs one BCE gradient step on the head, hot-
    # swaps the head weights in-process, and (optionally) runs a quick
    # eval on a cached test split. Replaces the legacy Blue GRPO step in
    # this backend.
    blue_head_train_online: bool = False
    # Learning rate for the per-epoch single BCE step on the head.
    blue_head_lr: float = 1e-4
    # AdamW weight decay for the head update.
    blue_head_weight_decay: float = 1e-4
    # Ratio of Misviz samples to Red samples in each BCE batch. 1.0 =
    # equal counts; 2.0 = twice as many Misviz as Red. The Misviz pool
    # preserves type coverage of categories Red doesn't explore.
    blue_head_misviz_mix_ratio: float = 1.0
    # Path to a torch-saved {features, gt_types, is_misleading} dict
    # (output of experiments/v25cls_extract_features.py on train_small).
    # When set, the trainer caches it once per run and samples from it
    # for the Misviz mix. When unset, only Red attacks train the head.
    blue_head_train_features_cache: Optional[str] = None
    # Optional eval cache (Misviz test split features). When set, after
    # each BCE update the trainer runs head.eval_on_cached_features and
    # logs per-epoch BalAcc / Youden J trajectory.
    blue_head_eval_features_cache: Optional[str] = None
    # Directory to write per-epoch head checkpoints to (head_ep{N}.pt).
    blue_head_save_dir: Optional[str] = None

    # === B-online Step 1 (2026-05-30) — joint head + vision-LoRA online ===
    # When True (and a vision LoRA is attached via blue_head_encoder_adapter_path)
    # the per-epoch online step forwards Red + Misviz IMAGES live and backprops
    # into the head AND the vision-tower LoRA (vs blue_head_train_online alone,
    # which is head-only on cached features). Requires the Misviz manifest split
    # below for the live anchor.
    blue_head_train_vision_lora_online: bool = False
    # AdamW LR for the vision-LoRA group in the joint online step (head uses
    # blue_head_lr). Step 3 validated 1e-5; do NOT use Step 2-B's 5e-4.
    blue_head_vision_lora_lr: float = 1e-5
    # Misviz split used to build the live anchor IMAGE pool (paths + labels).
    blue_head_misviz_image_split: str = "train_small"
    # Misviz split used for the per-epoch live quick-eval; subset size capped.
    blue_head_eval_image_split: str = "test"
    blue_head_eval_image_n: int = 256
    # === EXP-2 (volume-matched online climb, 2026-06-03) ===
    # When >0, draw exactly this many live Misviz anchor images per online epoch
    # (overrides the n_red*mix_ratio default of ~8). Lets the online BCE see
    # offline-scale data per epoch — the knob that tests whether a FRESH delta-0
    # online critic can CLIMB to 0.80 once given the optimizer steps exp28 lacked.
    blue_head_online_anchor_n: int = 0
    # When >0, the joint live BCE step takes one optimizer.step() every this many
    # images (multiple steps/epoch) instead of one full-batch step — so a large
    # anchor yields hundreds of optimizer steps, not a single giant-batch step.
    blue_head_online_minibatch: int = 0
    # --- Guards ---
    # Guard 2: abort if any epoch's live mid_frac drops below this (bimodal relapse).
    blue_head_mid_frac_abort: float = 0.15
    # Guard 3: AUC baseline (Step-3 frozen) + patience for the regress early-stop.
    blue_head_auc_baseline: float = 0.8007
    blue_head_auc_regress_patience: int = 3
    # Step 1b: when True, ignore the static blue_head_auc_baseline and instead
    # calibrate Guard 3 to the FROZEN critic's AUC on the SAME eval subset
    # (computed once at the first online step, before any update) — fixes the
    # subset-vs-full-test mismatch that made Guard 3 over-eager in Step 1.
    blue_head_auc_baseline_dynamic: bool = True
    # Step 1b: graceful early-stop — stop when best-Youden BalAcc has not improved
    # for this many epochs (lets a healthy run reach ep8-10 instead of an
    # over-eager abort, while still closing a plateaued/regressing run).
    blue_head_earlystop_patience: int = 4

    # Red-freeze ("等效"): when True, after the dual-GRPO Red phase do NOT advance
    # _red_grpo_last_adapter_path, so Red keeps generating from the fixed
    # cold-start adapter every epoch (only Blue learns). dual_grpo still requires
    # enable_red_lora_finetune=True; this gates the adapter chain, not the assert.
    red_freeze: bool = False


@dataclass
class TrainingState:
    """State of training process."""

    current_phase: int = 1
    current_epoch: int = 0
    current_step: int = 0
    best_metric: float = 0.0
    best_epoch: int = 0
    patience_counter: int = 0

    # History
    phase1_history: List[Dict[str, Any]] = field(default_factory=list)
    phase2_history: List[Dict[str, Any]] = field(default_factory=list)

    # Detailed episode logs
    episode_logs: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "current_phase": self.current_phase,
            "current_epoch": self.current_epoch,
            "current_step": self.current_step,
            "best_metric": self.best_metric,
            "best_epoch": self.best_epoch,
            "patience_counter": self.patience_counter,
        }


@dataclass
class EpisodeResult:
    """Result of a single training episode."""

    episode_id: int
    misleader_type: str  # Primary strategy type
    severity: float
    detected: bool
    confidence: float
    red_reward: float
    blue_reward: float
    critic_score: Optional[float] = None
    issues_found: List[str] = field(default_factory=list)
    detection_mode: str = "comprehensive"
    # Issue #31: strategy combo support
    strategy_combo: List[str] = field(default_factory=list)
    is_combo: bool = False
    # NEW: input identifiers (for RAGEN-2 template collapse diagnosis)
    # These fields record what baseline chart was fed to the Red Agent so
    # we can detect whether different inputs produce identical outputs
    # (template collapse / input-agnostic policy).
    input_chart_type: str = ""  # bar/line/pie/etc
    input_dataset_id: str = ""  # which dataset baseline_chart was built from
    input_chart_config_summary: str = (
        ""  # short text description from _chart_config_to_summary
    )
    input_baseline_seed: int = -1  # seed used in random.choice for chart_type
    # v11 raw modification dump: list of per-field dicts from
    # FreeFormManipulationRecord.modifications so post-hoc combo/attractor
    # analysis can recover the exact actions without re-running training.
    # Schema: [{"field": str, "value": Any, "action": str, "reason": str}, ...]
    # Empty list for non-freeform episodes (strategy_mode != "freeform").
    config_modifications: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "misleader_type": self.misleader_type,
            "severity": self.severity,
            "detected": self.detected,
            "confidence": self.confidence,
            "red_reward": self.red_reward,
            "blue_reward": self.blue_reward,
            "critic_score": self.critic_score,
            "issues_found": self.issues_found,
            "detection_mode": self.detection_mode,
            "strategy_combo": self.strategy_combo,
            "is_combo": self.is_combo,
            "input_chart_type": self.input_chart_type,
            "input_dataset_id": self.input_dataset_id,
            "input_chart_config_summary": self.input_chart_config_summary,
            "input_baseline_seed": self.input_baseline_seed,
            "config_modifications": self.config_modifications,
        }


# ===========================================================================
# RAGEN-2 SNR-Aware Filtering: filtered collector proxy
# ===========================================================================


class _SNRFilteredRedCollectorProxy:
    """
    Thin read-only proxy around a ``RedEpisodeCollector`` that exposes only
    episodes whose ``input_chart_type`` is in ``keep_chart_types``.

    This proxy is **only used during Red LoRA finetune** when
    ``snr_aware_filtering_enabled`` is True.  It does not mutate the
    underlying collector so that Blue LoRA (which reads ``episode_collector``,
    not ``red_episode_collector``) and subsequent epochs are unaffected.

    Protocol compatibility: implements the subset of
    ``EpisodeCollectorProtocol`` that ``LoRAFineTuner.finetune()`` reads:
    - ``total_episodes`` (property)
    - ``is_ready_for_finetune()``
    - ``get_stats()``
    - ``save_jsonl(path)``
    - ``to_chatml_messages()``
    """

    def __init__(
        self,
        collector: Any,
        keep_chart_types: set,
        min_episodes_for_finetune: int = 50,
    ) -> None:
        self._collector = collector
        self._keep_chart_types = keep_chart_types
        self._min_episodes_for_finetune = min_episodes_for_finetune

    def _filtered_episodes(self) -> list:
        """Return episodes from the underlying collector matching keep types."""
        from collections import deque

        result = []
        for q in self._collector._episodes.values():
            for ep in q:
                if ep.input_chart_type in self._keep_chart_types:
                    result.append(ep)
        return result

    @property
    def total_episodes(self) -> int:
        return len(self._filtered_episodes())

    def is_ready_for_finetune(self) -> bool:
        return self.total_episodes >= self._min_episodes_for_finetune

    def get_stats(self) -> dict:
        base = self._collector.get_stats()
        base["snr_filtered_total"] = self.total_episodes
        base["snr_keep_chart_types"] = sorted(self._keep_chart_types)
        return base

    def to_chatml_messages(self) -> list:
        """
        Build ChatML messages using only SNR-filtered episodes.

        Creates a temporary shallow copy of the underlying collector's internal
        deques, replaces them with filtered versions, calls
        ``to_chatml_messages()``, then restores the originals.  This avoids
        duplicating the message-building logic.
        """
        import copy
        from collections import deque

        orig_episodes = self._collector._episodes

        filtered_by_cat: dict = {}
        for cat in orig_episodes:
            filtered_by_cat[cat] = deque(
                [
                    ep
                    for ep in orig_episodes[cat]
                    if ep.input_chart_type in self._keep_chart_types
                ],
                maxlen=orig_episodes[cat].maxlen,
            )

        self._collector._episodes = filtered_by_cat
        try:
            messages = self._collector.to_chatml_messages()
        finally:
            self._collector._episodes = orig_episodes

        return messages

    def save_jsonl(self, output_path=None):
        """Save filtered training data as JSONL."""
        import json
        from pathlib import Path

        messages_list = self.to_chatml_messages()

        if output_path is None:
            self._collector.config.output_dir.mkdir(parents=True, exist_ok=True)
            output_path = (
                self._collector.config.output_dir / "red_sft_training_data_snr.jsonl"
            )

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            for msg in messages_list:
                f.write(json.dumps(msg, ensure_ascii=False) + "\n")

        from loguru import logger

        logger.info(
            f"[SNR] Saved {len(messages_list)} filtered Red Agent training "
            f"samples to {output_path}"
        )
        return output_path


# ========== Wandb Integration ==========


class WandbLogger:
    """Wrapper for Weights & Biases logging."""

    def __init__(
        self,
        project: str,
        entity: Optional[str] = None,
        run_name: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        self.enabled = False
        self._wandb = None

        try:
            import wandb

            self._wandb = wandb

            # Initialize wandb
            self._wandb.init(
                project=project,
                entity=entity,
                name=run_name or f"train_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                config=config,
            )
            self.enabled = True
            logger.info(f"Wandb initialized: {project}")
        except ImportError:
            logger.warning("wandb not installed. Logging disabled.")
        except Exception as e:
            logger.warning(f"Failed to initialize wandb: {e}")

    def log(self, metrics: Dict[str, Any], step: Optional[int] = None) -> None:
        """Log metrics to wandb."""
        if self.enabled and self._wandb:
            self._wandb.log(metrics, step=step)

    def log_table(self, name: str, data: List[Dict[str, Any]]) -> None:
        """Log a table to wandb."""
        if self.enabled and self._wandb:
            table = self._wandb.Table(
                columns=list(data[0].keys()) if data else [],
                data=[list(row.values()) for row in data],
            )
            self._wandb.log({name: table})

    def log_image(self, name: str, image_path: Union[str, Path]) -> None:
        """Log an image to wandb."""
        if self.enabled and self._wandb:
            self._wandb.log({name: self._wandb.Image(str(image_path))})

    def finish(self) -> None:
        """Finish wandb run."""
        if self.enabled and self._wandb:
            self._wandb.finish()


# ========== Training Log Manager ==========


class TrainingLogManager:
    """Manages training logs and metrics."""

    def __init__(self, log_dir: Path):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # Create sub-directories
        (self.log_dir / "episodes").mkdir(exist_ok=True)
        (self.log_dir / "epochs").mkdir(exist_ok=True)
        (self.log_dir / "charts").mkdir(exist_ok=True)

        self.epoch_logs: List[Dict[str, Any]] = []
        self.episode_logs: List[Dict[str, Any]] = []

    def log_episode(self, episode: EpisodeResult, epoch: int) -> None:
        """Log a single episode result."""
        log_entry = {
            "epoch": epoch,
            "timestamp": datetime.now().isoformat(),
            **episode.to_dict(),
        }
        self.episode_logs.append(log_entry)

    def log_epoch(self, epoch: int, metrics: Dict[str, Any]) -> None:
        """Log epoch-level metrics."""
        log_entry = {
            "epoch": epoch,
            "timestamp": datetime.now().isoformat(),
            **metrics,
        }
        self.epoch_logs.append(log_entry)

        # Save to file
        epoch_file = self.log_dir / "epochs" / f"epoch_{epoch:04d}.json"
        with open(epoch_file, "w") as f:
            json.dump(log_entry, f, indent=2)

    def save_episode_logs(self, epoch: int) -> None:
        """Save episode logs for an epoch."""
        if not self.episode_logs:
            return

        episode_file = self.log_dir / "episodes" / f"episodes_epoch_{epoch:04d}.json"
        with open(episode_file, "w") as f:
            json.dump(self.episode_logs, f, indent=2)

        # Clear episode logs for next epoch
        self.episode_logs = []

    def save_summary(self, phase: int, results: Dict[str, Any]) -> None:
        """Save phase summary."""
        summary_file = self.log_dir / f"phase{phase}_summary.json"
        with open(summary_file, "w") as f:
            json.dump(
                {
                    "phase": phase,
                    "timestamp": datetime.now().isoformat(),
                    "results": results,
                    "epoch_logs": self.epoch_logs,
                },
                f,
                indent=2,
            )

    def save_chart_sample(
        self, chart_bytes: bytes, epoch: int, episode: int, label: str
    ) -> Path:
        """Save a sample chart image."""
        chart_file = (
            self.log_dir / "charts" / f"epoch{epoch:04d}_ep{episode:04d}_{label}.png"
        )
        with open(chart_file, "wb") as f:
            f.write(chart_bytes)
        return chart_file


# ========== Seed Control ==========

# Standard seed list for multi-seed experiments
SEED_LIST = [42, 123, 456, 789, 1024]


def set_global_seed(seed: int) -> None:
    """Set all random seeds for reproducibility.

    Controls random, numpy, and torch (if available) seeds.
    Note: LLM inference randomness (e.g., Ollama temperature > 0)
    is NOT controlled by this function.

    Args:
        seed: The random seed to set.
    """
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    logger.info(f"Global seed set to {seed}")


# ========== GRPO combo aggregation (Bug M) ==========


def _aggregate_grpo_combos(
    per_completion_combos: List[Any],
    epoch: int = 0,
) -> Tuple[float, float, float]:
    """Aggregate per-completion misleader-type combos into the SFT-style
    diversity metrics (combo_top1_share, combo_entropy, type_entropy).

    Entropy is in Shannon bits (log2) to match the SFT path at
    trainer.py:_compute_freeform_metrics. Empty entries (parse failure /
    unrecognised types) are excluded — they are not attacks and would
    distort the top1 share / entropy of the attack distribution.

    Also emits an INFO log line with the top-5 combos so post-hoc analysis
    can compare attractor identity across v11/v12/v14 runs.

    Args:
        per_completion_combos: list-of-lists emitted by the GRPO worker.
            Each inner list is the sorted MisleaderType.value strings for
            one completion (empty list = no recognised misleader type).
        epoch: current Phase 1 epoch index, used only for log labelling.

    Returns:
        (combo_top1_share, combo_entropy_bits, type_entropy_bits).
        All zero when there are no non-empty combos.
    """
    combos: List[Tuple[str, ...]] = []
    for c in per_completion_combos:
        if isinstance(c, (list, tuple)) and len(c) > 0:
            combos.append(tuple(c))

    if not combos:
        logger.info(f"[GRPO] Epoch {epoch} top-5 combos: (none)")
        return 0.0, 0.0, 0.0

    combo_counter: Counter = Counter(combos)
    total_combos = sum(combo_counter.values())
    top1_share = combo_counter.most_common(1)[0][1] / total_combos

    type_counter: Counter = Counter()
    for c in combos:
        for t in c:
            type_counter[t] += 1

    def _shannon_bits(counter: Counter) -> float:
        tot = sum(counter.values())
        if tot <= 0:
            return 0.0
        h = 0.0
        for v in counter.values():
            p = v / tot
            if p > 0:
                h -= p * math.log2(p)
        return h

    combo_entropy = _shannon_bits(combo_counter)
    type_entropy = _shannon_bits(type_counter)

    top5 = combo_counter.most_common(5)
    logger.info(f"[GRPO] Epoch {epoch} top-5 combos: {top5}")

    return top1_share, combo_entropy, type_entropy


# ========== v15 Phase 4 checkpoint helpers ==========


def _json_safe(obj: Any) -> Any:
    """Recursively coerce ``obj`` into a JSON-serialisable structure.

    The dual-GRPO epoch metrics dict is assembled by a verbatim merge of
    both worker results (``red_*`` / ``blue_*`` prefixes). Worker outputs
    are well-formed JSON, but trainer-side aggregation occasionally
    sneaks in non-serialisable types (e.g. numpy floats, Path objects).
    This walker preserves primitives, recurses into lists/tuples/dicts,
    and falls back to ``str(obj)`` for anything else so the checkpoint
    file is always loadable on the next process.
    """
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, (list, tuple)):
        return [_json_safe(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, Path):
        return str(obj)
    # numpy scalars / torch tensors / datetimes etc.: best-effort string repr.
    try:
        # numpy scalar has .item()
        return _json_safe(obj.item())  # type: ignore[union-attr]
    except (AttributeError, ValueError, TypeError):
        return str(obj)


def _checkpoint_epoch_from_filename(path: Path) -> int:
    """Extract the epoch index from ``dual_grpo_state_epoch_NNN.json``.

    Used by :meth:`AdversarialTrainer._resume_dual_grpo_from_checkpoint`
    to sort candidate checkpoints by epoch (not mtime).  Robust to
    rsync-copied files whose mtimes are misleading.  Returns ``-1`` on
    parse failure so malformed files sort to the back of the list (i.e.
    are never picked as "latest").
    """
    name = path.stem  # "dual_grpo_state_epoch_005"
    parts = name.rsplit("_", 1)
    if len(parts) != 2:
        return -1
    try:
        return int(parts[1])
    except ValueError:
        return -1


# ========== Main Trainer Class ==========


class AdversarialTrainer:
    """
    Adversarial Trainer for Visualization Evolution.

    Implements:
    - Phase 1: Red Agent vs Blue Agent adversarial training
    - Phase 2: Generator evolution using evolved Blue Agent as Critic
    """

    def __init__(
        self,
        config: Optional[TrainerConfig] = None,
        red_agent: Optional[RedAgent] = None,
        blue_agent: Optional[BlueAgent] = None,
        generator: Optional[GeneratorAgent] = None,
    ):
        """
        Initialize the trainer.

        Args:
            config: Training configuration
            red_agent: Pre-initialized Red Agent (or creates new one)
            blue_agent: Pre-initialized Blue Agent (or creates new one)
            generator: Pre-initialized Generator (or creates new one)
        """
        self.config = config or TrainerConfig()

        # Set global seed for reproducibility
        if self.config.seed is not None:
            set_global_seed(self.config.seed)

        # Initialize agents
        self.red_agent = red_agent or RedAgent()
        self.blue_agent = blue_agent or BlueAgent()
        self.generator = generator or GeneratorAgent()

        # Initialize components
        if self.config.use_adaptive_curriculum:
            self.curriculum = AdaptiveCurriculumScheduler(self.config.curriculum_config)
        else:
            self.curriculum = CurriculumScheduler(self.config.curriculum_config)

        # v15 Phase 6 — fixed-mix curriculum (master spec §2.Q3 + §11).
        # Construct only when explicitly requested via ``curriculum_use_fixed_mix``.
        # Dynamic curriculum (``self.curriculum`` above) is left untouched so
        # v14b and prior code paths see no behaviour change.  The seed is
        # derived from ``self.config.seed`` so per-seed reproducibility holds.
        self._fixed_mix_curriculum: Optional[FixedMixCurriculum] = None
        if self.config.curriculum_use_fixed_mix:
            mix_rng = (
                np.random.RandomState(self.config.seed)
                if self.config.seed is not None
                else np.random.RandomState()
            )
            self._fixed_mix_curriculum = FixedMixCurriculum(
                self.config.fixed_mix_l1,
                self.config.fixed_mix_l2,
                self.config.fixed_mix_l3,
                rng=mix_rng,
            )
            logger.info(
                f"[v15] FixedMixCurriculum enabled: "
                f"L1={self.config.fixed_mix_l1:.2f} / "
                f"L2={self.config.fixed_mix_l2:.2f} / "
                f"L3={self.config.fixed_mix_l3:.2f}"
            )

        self.reward_calculator = RewardCalculator(self.config.reward_config)

        # Training state
        self.state = TrainingState()

        # Callbacks
        self.callbacks: List[Callable] = []

        # LoRA fine-tuning components (Issue #46)
        self.episode_collector: Optional[EpisodeCollector] = None
        self.lora_finetuner: Optional[LoRAFineTuner] = None
        if self.config.enable_lora_finetune:
            self.episode_collector = EpisodeCollector(
                self.config.episode_collector_config
            )
            self.lora_finetuner = LoRAFineTuner(self.config.lora_config)
            logger.info(
                f"Blue LoRA fine-tuning enabled: every "
                f"{self.config.lora_config.finetune_every_n_epochs} epochs"
            )

        # Red Agent LoRA fine-tuning components (Issue #49)
        self.red_episode_collector: Optional[RedEpisodeCollector] = None
        self.red_lora_finetuner: Optional[LoRAFineTuner] = None
        if self.config.enable_red_lora_finetune:
            self.red_episode_collector = RedEpisodeCollector(
                self.config.red_episode_collector_config
            )
            self.red_lora_finetuner = LoRAFineTuner(self.config.red_lora_config)
            logger.info(
                f"Red LoRA fine-tuning enabled: every "
                f"{self.config.red_lora_config.finetune_every_n_epochs} epochs "
                f"(offset={self.config.red_lora_finetune_offset})"
            )

        # Issue #49 Design 3: Attack Reference Pool
        self.attack_reference_pool: Optional[AttackReferencePool] = None
        if self.config.enable_red_lora_finetune:
            self.attack_reference_pool = AttackReferencePool()

        # Issue #49: Track detection rates by misleader type for opponent modeling
        self._detection_history: List[Dict[str, Any]] = []

        # exp5d: rolling window of recent attack combos for R_combo_penalty.
        # Each entry is the combo_key tuple used in epoch-level combo tracking
        # (sorted tuple of misleader_type strings). Only populated when
        # red_combo_penalty_weight > 0 to avoid overhead when disabled.
        from collections import deque

        self._recent_combo_history: deque = deque(
            maxlen=max(1, self.config.red_combo_penalty_window)
        )

        # exp6sysopt-followup B: per-combo empirical success history.
        # Maps combo_key (sorted tuple of misleader_type strings) → deque of
        # 0/1 outcomes (1 = rendered AND not detected by Blue).
        # Only allocated when the weight is enabled; otherwise None, so prior
        # runs that never set the field pay no memory or CPU cost.
        if getattr(self.config, "red_empirical_success_weight", 0.0) > 0.0:
            self._combo_success_history: Optional[Any] = defaultdict(
                lambda: deque(maxlen=max(1, self.config.red_empirical_success_window))
            )
        else:
            self._combo_success_history = None

        # exp8 Pilot A: GAPO frequency sliding window.
        # Tracks the combo_key of recent attack episodes for frequency penalty.
        # Window size taken from config; defaults to 100 when not set.
        _gapo_window = int(getattr(self.config, "gapo_frequency_window", 100))
        self._gapo_history: "deque[Tuple[str, ...]]" = deque(
            maxlen=max(1, _gapo_window)
        )

        # exp8 Pilot B: Count-based curiosity global counter.
        # Maps combo_key → cumulative episode count for the whole training run.
        self._curiosity_counts: Dict[Tuple[str, ...], int] = {}

        # exp9a (Input-Aware Reward): per-input_chart_type rolling reward window.
        # Maps input_chart_type (e.g. "bar", "line") → deque of recent base rewards.
        # Updated AFTER each episode's advantage is computed so an episode does
        # not appear in its own baseline (same ordering contract as combo_penalty
        # and curiosity).
        _ia_window = int(getattr(self.config, "red_input_aware_history_window", 50))
        self._input_reward_history: Dict[str, "deque[float]"] = defaultdict(
            lambda: deque(maxlen=max(1, _ia_window))
        )

        # exp8 Pilot C: RAGEN-2 SNR-Aware Filtering.
        # Holds the EpisodeResult list from the most recent _run_phase1_epoch
        # call.  Read by _trigger_red_lora_finetune to compute per-chart-type
        # reward variance without changing the epoch loop return type.
        self._last_epoch_episode_results: List["EpisodeResult"] = []

        # v15 dual-GRPO adapter chaining (Phase 1 scaffolding).
        # Each agent gets its own "last successful adapter" pointer; the v15
        # outer loop in Phase 3 (and the helper ``_resolve_prior_adapter``)
        # consult these to propagate adapter chaining across epochs. Kept
        # alongside the v14-only ``_grpo_last_adapter_path`` (Red singular)
        # for full backward compatibility — v14 Red GRPO path is unchanged.
        self._red_grpo_last_adapter_path: Optional[str] = None
        self._blue_grpo_last_adapter_path: Optional[str] = None
        # Step D: lazily-loaded real-data pool (only when red_data_source="misviz_pool")
        self._misviz_pool: Optional[Any] = None

        # v19d Active Attacks: replay buffer for SFT refresh.  Stores raw
        # attack dicts from per_completion_attacks; mixed 50/50 with current
        # epoch's attacks when refresh fires.
        from collections import deque

        self._active_attacks_replay: deque = deque(
            maxlen=int(self.config.active_attacks_replay_buffer_size)
        )
        # Counter surfaced through trainer state for diagnostics.
        self._active_attacks_refresh_count: int = 0
        # v24j Bug K #2B — cached HTP valid pool for Active Attacks injection
        self._active_attacks_external_valid_cache: Optional[List[Dict[str, Any]]] = None

        # v15 Phase 4 — failure recovery state.
        # Counts consecutive epochs where either Red OR Blue training fully
        # failed.  Reset to 0 after an epoch where BOTH agents succeeded.
        # AdapterSwapManager start_server failures are infra (not training)
        # and do NOT increment this counter — they set the recovery flag
        # below so the next epoch's first health check re-attempts the start.
        # When this counter hits ``max_consecutive_dual_grpo_failures`` the
        # outer loop aborts.
        self._consecutive_dual_grpo_failures: int = 0
        # Set True iff AdapterSwapManager.start_server reported success=False
        # in the most recent epoch — Phase 4 uses this as a one-shot recovery
        # flag the next epoch's Red phase can consult to know BlueServer is
        # in an unknown state and must be re-started with the previously
        # known-good adapter.
        self._blue_server_needs_recovery: bool = False

        # v15 Phase 3 dual-GRPO components — lazily wired so non-dual_grpo
        # modes (sft, grpo) stay at zero cost.  When ``training_mode ==
        # "dual_grpo"`` we set up:
        #   * ``self.adapter_swap_manager``  — owns BlueServer hot-swap
        #   * ``self.blue_lora_finetuner``   — mirror of red_lora_finetuner
        # AdapterSwapManager construction is deferred until the first dual
        # epoch's ``_run_dual_grpo_epoch`` call (so init() never touches
        # BlueInferenceServer / VLM), but ``blue_lora_finetuner`` is built
        # eagerly because LoRAFineTuner construction is cheap (no model load).
        self.adapter_swap_manager: Optional[Any] = None
        self.blue_lora_finetuner: Optional[LoRAFineTuner] = None
        if (
            getattr(self.config, "training_mode", "sft") == "dual_grpo"
            and self.config.enable_lora_finetune
            and self.config.lora_config is not None
        ):
            # Reuse the same LoRAConfig as the SFT Blue finetuner but track
            # separately on a v15-only attribute so v14b paths see no
            # behaviour change.  The Blue GRPO worker reads ``base_model``
            # via the bridge's ``blue_base_model`` kw — that field lives on
            # the LoRA config already.
            self.blue_lora_finetuner = LoRAFineTuner(self.config.lora_config)
            logger.info(
                "[v15] Blue LoRA fine-tuner initialised for dual_grpo "
                "(separate from v14b Blue SFT lora_finetuner)"
            )

        # Setup directories
        self._setup_directories()

        # Initialize logging
        self.log_manager = TrainingLogManager(self.config.log_dir)
        self.wandb_logger: Optional[WandbLogger] = None

        logger.info("Adversarial Trainer initialized")

    def _setup_directories(self) -> None:
        """Create necessary directories."""
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        self.config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.config.log_dir.mkdir(parents=True, exist_ok=True)

    def _init_wandb(self) -> None:
        """Initialize wandb logging if enabled."""
        if self.config.use_wandb:
            self.wandb_logger = WandbLogger(
                project=self.config.wandb_project,
                entity=self.config.wandb_entity,
                run_name=self.config.wandb_run_name,
                config={
                    "phase1_epochs": self.config.phase1_epochs,
                    "phase1_episodes_per_epoch": self.config.phase1_episodes_per_epoch,
                    "phase2_epochs": self.config.phase2_epochs,
                    "use_curriculum": self.config.use_curriculum,
                    "patience": self.config.patience,
                    "seed": self.config.seed,
                },
            )

    def add_callback(self, callback: Callable) -> None:
        """Add a training callback."""
        self.callbacks.append(callback)

    def train(
        self, dataset: pd.DataFrame, validation_data: Optional[pd.DataFrame] = None
    ) -> Dict[str, Any]:
        """
        Run the complete training pipeline.

        Args:
            dataset: Training dataset
            validation_data: Optional validation dataset

        Returns:
            Training results and metrics
        """
        logger.info("Starting adversarial training pipeline")

        # Initialize wandb
        self._init_wandb()

        results = {}

        try:
            # Phase 1: Red vs Blue
            logger.info("=" * 50)
            logger.info("PHASE 1: Red vs Blue Adversarial Training")
            logger.info("=" * 50)

            phase1_results = self._train_phase1(dataset, validation_data)
            results["phase1"] = phase1_results

            # Save phase 1 summary
            self.log_manager.save_summary(1, phase1_results)

            # Transition: Use evolved Blue Agent as Critic
            logger.info(
                "Transitioning to Phase 2: Setting evolved Blue Agent as Critic"
            )
            self.generator.set_critic(self.blue_agent)

            # Phase 2: Generator Evolution
            logger.info("=" * 50)
            logger.info("PHASE 2: Generator Self-Evolution")
            logger.info("=" * 50)

            self.state.current_phase = 2
            self.state.current_epoch = 0

            phase2_results = self._train_phase2(dataset, validation_data)
            results["phase2"] = phase2_results

            # Save phase 2 summary
            self.log_manager.save_summary(2, phase2_results)

            # Final evaluation
            logger.info("Running final evaluation")
            final_metrics = self._final_evaluation(validation_data or dataset)
            results["final_metrics"] = final_metrics

            # Save final models
            self._save_final_models()

            logger.info("Training completed!")

        finally:
            # Cleanup wandb
            if self.wandb_logger:
                self.wandb_logger.finish()

        return results

    def train_phase1_only(
        self, dataset: pd.DataFrame, validation_data: Optional[pd.DataFrame] = None
    ) -> Dict[str, Any]:
        """
        Run only Phase 1 training (Red vs Blue).

        This is useful for testing or when only Phase 1 is needed.

        Args:
            dataset: Training dataset
            validation_data: Optional validation dataset

        Returns:
            Phase 1 training results
        """
        logger.info("Starting Phase 1 only training")
        self._init_wandb()

        try:
            results = self._train_phase1(dataset, validation_data)
            self.log_manager.save_summary(1, results)
            return results
        finally:
            if self.wandb_logger:
                self.wandb_logger.finish()

    def _train_phase1(
        self, dataset: pd.DataFrame, validation_data: Optional[pd.DataFrame]
    ) -> Dict[str, Any]:
        """
        Phase 1: Train Red and Blue Agents adversarially.

        Red Agent learns to generate more sophisticated misleading charts.
        Blue Agent learns to detect increasingly subtle manipulations.
        """
        # === Issue #49 Phase 1: Cold-start Red Agent ===
        if (
            self.config.enable_red_lora_finetune
            and self.config.red_coldstart_sft_path
            and self.red_lora_finetuner is not None
            and self.red_lora_finetuner.finetune_count == 0
        ):
            coldstart_path = Path(self.config.red_coldstart_sft_path)
            if coldstart_path.exists():
                logger.info(f"Cold-starting Red Agent with SFT data: {coldstart_path}")
                cs_result = self.red_lora_finetuner.coldstart_finetune(coldstart_path)
                if cs_result.get("success"):
                    adapter_name = cs_result["adapter_name"]
                    adapter_path = cs_result["adapter_path"]
                    self._switch_red_agent_model(
                        adapter_name, adapter_path=adapter_path
                    )
                    logger.info(f"Red Agent cold-started: {adapter_name}")
                    if self.wandb_logger:
                        self.wandb_logger.log(
                            {
                                "phase1/red_coldstart_success": 1,
                                "phase1/red_coldstart_loss": cs_result.get(
                                    "training_loss", 0
                                ),
                            }
                        )
                else:
                    logger.warning(
                        f"Red Agent cold-start failed: {cs_result.get('error')}"
                    )
                    if self.wandb_logger:
                        self.wandb_logger.log(
                            {
                                "phase1/red_coldstart_success": 0,
                            }
                        )
            else:
                logger.warning(f"Cold-start SFT data not found: {coldstart_path}")

        # v24g (2026-05-27): hand off a pre-trained Blue SFT adapter to the
        # GRPO loop without re-running SFT inside the trainer. Setting
        # ``coldstart_adapter_path`` on the finetuner makes
        # ``_resolve_prior_adapter("blue")`` return this path on the first
        # epoch (see resolution order in that helper).
        if (
            self.config.blue_coldstart_adapter_path
            and self.blue_lora_finetuner is not None
            and getattr(self.blue_lora_finetuner, "coldstart_adapter_path", None)
            is None
        ):
            blue_cs = Path(self.config.blue_coldstart_adapter_path)
            if blue_cs.exists():
                self.blue_lora_finetuner.coldstart_adapter_path = str(blue_cs)
                logger.info(
                    f"[v24g] Blue GRPO will start from pre-trained SFT "
                    f"adapter: {blue_cs}"
                )
            else:
                logger.warning(
                    f"[v24g] blue_coldstart_adapter_path set but path missing: "
                    f"{blue_cs}"
                )

        results = {
            "epochs": [],
            "red_win_rate": [],
            "blue_accuracy": [],
            "blue_precision": [],
            "blue_recall": [],
            "curriculum_level": [],
            "curriculum_transition": [],
            "red_diversity_score": [],
            "avg_severity": [],
            "avg_confidence": [],
            # Issue #49: Freeform reward tracking (v2: added severity)
            "red_reward_avg": [],
            "red_reward_validity": [],
            "red_reward_learnability": [],
            "red_reward_severity": [],
            "red_reward_diversity": [],
            "red_reward_combo_penalty": [],  # exp5d
            "red_reward_empirical_success": [],  # exp6sysopt-followup B
            "red_reward_input_aware": [],  # exp9a: input-aware advantage avg
            "eta2_input": [],  # exp9a: per-epoch eta² diagnostic
            "red_softban_rate": [],  # v12 pilot: fraction of softbanned freeform eps
            # exp5b diversity monitoring (combo collapse detector)
            "combo_top1_share": [],
            "combo_entropy": [],
            "type_entropy": [],
            # EPO (exp7): per-epoch policy entropy when Red LoRA finetune fires.
            # None on epochs without Red LoRA finetune (or with EPO disabled).
            "red_policy_entropy_mean": [],
            "red_lora_epo_warning": [],
        }

        # v15 Phase 4 — resume from checkpoint if one exists.  Outside the
        # epoch loop because resume modifies state used by the very first
        # epoch's ``_resolve_prior_adapter`` call.  ``grpo`` and ``sft``
        # modes don't checkpoint via this path, so we only consult the
        # checkpoint dir when training_mode == "dual_grpo".
        training_mode_outer = getattr(self.config, "training_mode", "sft")
        if training_mode_outer == "dual_grpo":
            resume_epoch = self._resume_dual_grpo_from_checkpoint()
            start_epoch = resume_epoch if resume_epoch is not None else 0
            if start_epoch > 0:
                logger.info(
                    f"[v15 Phase 4] Resuming dual-GRPO from epoch {start_epoch}"
                )
        else:
            start_epoch = 0
        # v15 Phase 4: hard abort threshold (master spec §9.3 row 4).
        max_consecutive_failures = 3

        for epoch in range(start_epoch, self.config.phase1_epochs):
            self.state.current_epoch = epoch

            # Get current curriculum level
            if self.config.use_curriculum:
                curr_level = self.curriculum.current_level
            else:
                curr_level = None

            # v14/v15: dispatch to SFT (v14), Red-only GRPO (v14b), or
            # sequential dual-GRPO (v15 Phase 3).  Each mode owns a
            # dedicated epoch-runner — keeping them on separate methods
            # avoids the 200-line patch warned about in master spec §3.2
            # finding 1.
            training_mode = getattr(self.config, "training_mode", "sft")
            if training_mode == "dual_grpo":
                epoch_results = self._run_dual_grpo_epoch(dataset, epoch)
                # v15 Phase 4 — persist post-epoch state.  Always called,
                # even if the epoch was partially-failed (consecutive
                # failure count is part of the state we want recoverable).
                self._checkpoint_dual_grpo_state(epoch, epoch_results)
                if self._consecutive_dual_grpo_failures >= max_consecutive_failures:
                    logger.error(
                        f"[v15 Phase 4 FATAL] Consecutive "
                        f"{max_consecutive_failures} failed epochs (currently "
                        f"{self._consecutive_dual_grpo_failures}); aborting "
                        f"dual-GRPO training. Manual intervention required."
                    )
                    break

                # B-online Step 1b guards (joint head+vision-LoRA online only).
                if getattr(self.config, "blue_head_train_vision_lora_online", False):
                    _rep = getattr(self, "_last_head_online_report", None)
                    _qe = _rep.get("quick_eval") if isinstance(_rep, dict) else None
                    if _qe:
                        _mf = float(_qe.get("max_score_middle_frac", 1.0))
                        _auc = float(_qe.get("auc", 1.0))
                        _bj = float(_qe.get("best_balacc", 0.0))
                        # Guard 2 — bimodal relapse.
                        if _mf < float(
                            getattr(self.config, "blue_head_mid_frac_abort", 0.15)
                        ):
                            logger.error(
                                f"[B-online Guard 2] Epoch {epoch}: mid_frac "
                                f"{_mf:.3f} < {self.config.blue_head_mid_frac_abort} "
                                f"— bimodal relapse. ABORT."
                            )
                            self._bonline_abort = "guard2_mid_frac"
                            break
                        # Step 1b: calibrated Guard-3 baseline = frozen-critic-on-
                        # subset AUC if available, else the static config value.
                        _base = getattr(self, "_bonline_auc_baseline_dynamic", None)
                        if _base is None:
                            _base = float(
                                getattr(self.config, "blue_head_auc_baseline", 0.8007)
                            )
                        # Guard 3 — AUC below the calibrated baseline AND falling.
                        _hist = getattr(self, "_bonline_auc_hist", [])
                        _hist.append(_auc)
                        self._bonline_auc_hist = _hist
                        _pat = int(
                            getattr(self.config, "blue_head_auc_regress_patience", 3)
                        )
                        if len(_hist) >= _pat:
                            _recent = _hist[-_pat:]
                            _below = all(a < _base for a in _recent)
                            _falling = all(
                                _recent[k] <= _recent[k - 1]
                                for k in range(1, len(_recent))
                            )
                            if _below and _falling:
                                logger.error(
                                    f"[B-online Guard 3] Epoch {epoch}: AUC "
                                    f"{[round(a, 4) for a in _recent]} below CALIBRATED "
                                    f"baseline {_base:.4f} and falling {_pat} epochs — "
                                    f"online regress. ABORT."
                                )
                                self._bonline_abort = "guard3_auc_regress"
                                break
                        # Step 1b: best-checkpoint early-stop on best-Youden BalAcc.
                        if _bj > getattr(self, "_bonline_best_bj", -1.0) + 1e-4:
                            self._bonline_best_bj = _bj
                            self._bonline_best_epoch = epoch
                        _espat = int(
                            getattr(self.config, "blue_head_earlystop_patience", 4)
                        )
                        _bep = getattr(self, "_bonline_best_epoch", epoch)
                        if (epoch - _bep) >= _espat:
                            logger.error(
                                f"[B-online early-stop] Epoch {epoch}: best-Youden "
                                f"BalAcc {getattr(self, '_bonline_best_bj', 0.0):.4f} "
                                f"@ep{_bep}, no improvement for {_espat} epochs — STOP."
                            )
                            self._bonline_abort = "earlystop_no_improve"
                            break
            elif training_mode == "grpo":
                epoch_results = self._run_grpo_epoch(dataset, curr_level, epoch)
            else:
                epoch_results = self._run_phase1_epoch(dataset, curr_level, epoch)

            # Update curriculum based on Blue Agent's performance
            transition = LevelTransition.STAY
            if self.config.use_curriculum:
                transition = self.curriculum.update(
                    blue_accuracy=epoch_results["blue_accuracy"],
                    num_episodes=epoch_results.get("total_episodes", 0),
                    red_win_rate=epoch_results.get("red_win_rate", 0.0),
                )

            # Record metrics
            results["epochs"].append(epoch)
            results["red_win_rate"].append(epoch_results["red_win_rate"])
            results["blue_accuracy"].append(epoch_results["blue_accuracy"])
            results["blue_precision"].append(epoch_results.get("blue_precision", 0))
            results["blue_recall"].append(epoch_results.get("blue_recall", 0))
            results["curriculum_level"].append(curr_level)
            results["curriculum_transition"].append(transition.value)
            results["red_diversity_score"].append(
                epoch_results.get("red_diversity_score", 0)
            )
            results["avg_severity"].append(epoch_results.get("avg_severity", 0))
            results["avg_confidence"].append(epoch_results.get("avg_confidence", 0))
            # Issue #49: Freeform reward per epoch (v2: added severity)
            results["red_reward_avg"].append(epoch_results.get("red_reward_avg", 0))
            results["red_reward_validity"].append(
                epoch_results.get("red_reward_validity", 0)
            )
            results["red_reward_learnability"].append(
                epoch_results.get("red_reward_learnability", 0)
            )
            results["red_reward_severity"].append(
                epoch_results.get("red_reward_severity", 0)
            )
            results["red_reward_diversity"].append(
                epoch_results.get("red_reward_diversity", 0)
            )
            results["red_reward_combo_penalty"].append(
                epoch_results.get("red_reward_combo_penalty", 0)
            )
            results["red_reward_empirical_success"].append(
                epoch_results.get("red_reward_empirical_success", 0)
            )
            results["red_reward_input_aware"].append(
                epoch_results.get("red_reward_input_aware", 0)
            )
            results["red_softban_rate"].append(
                epoch_results.get("red_softban_rate", 0.0)
            )
            results["eta2_input"].append(epoch_results.get("eta2_input", 0.0))
            # exp5b diversity monitoring
            results["combo_top1_share"].append(
                epoch_results.get("combo_top1_share", 0.0)
            )
            results["combo_entropy"].append(epoch_results.get("combo_entropy", 0.0))
            results["type_entropy"].append(epoch_results.get("type_entropy", 0.0))

            # EPO (exp7): default to None for this epoch — replaced below if
            # the Red LoRA finetune fires this epoch and returns entropy_mean.
            results["red_policy_entropy_mean"].append(None)
            results["red_lora_epo_warning"].append(None)

            self.state.phase1_history.append(epoch_results)

            # Log to file
            self.log_manager.log_epoch(epoch, epoch_results)
            self.log_manager.save_episode_logs(epoch)

            # Log to wandb
            if self.wandb_logger:
                wandb_metrics = {
                    "phase1/epoch": epoch,
                    "phase1/red_win_rate": epoch_results["red_win_rate"],
                    "phase1/blue_accuracy": epoch_results["blue_accuracy"],
                    "phase1/blue_precision": epoch_results.get("blue_precision", 0),
                    "phase1/blue_recall": epoch_results.get("blue_recall", 0),
                    "phase1/curriculum_level": curr_level or 0,
                    "phase1/curriculum_transition": transition.value,
                    "phase1/red_diversity": epoch_results.get("red_diversity_score", 0),
                    "phase1/avg_severity": epoch_results.get("avg_severity", 0),
                    "phase1/avg_confidence": epoch_results.get("avg_confidence", 0),
                }

                # Log Blue Agent learning metrics
                blue_weights = epoch_results.get("blue_fusion_weights", {})
                for source, weight in blue_weights.items():
                    wandb_metrics[f"phase1/blue_fusion_{source}"] = weight

                # Log Bandit strategy metrics
                bandit_dist = epoch_results.get("bandit_strategy_distribution", {})
                for strategy, stats in bandit_dist.items():
                    wandb_metrics[f"phase1/bandit_{strategy}_success_rate"] = stats.get(
                        "success_rate", 0
                    )

                # Issue #31: Log combo strategy metrics
                combo_metrics = epoch_results.get("combo_metrics", {})
                if combo_metrics:
                    wandb_metrics["phase1/red_combo_ratio"] = combo_metrics.get(
                        "combo_ratio", 0
                    )
                    wandb_metrics["phase1/red_avg_combo_size"] = combo_metrics.get(
                        "avg_combo_size", 1
                    )
                    wandb_metrics["phase1/red_unique_combos"] = combo_metrics.get(
                        "unique_combos", 0
                    )
                    wandb_metrics["phase1/red_unique_combos_all_time"] = (
                        combo_metrics.get("unique_combos_all_time", 0)
                    )
                    wandb_metrics["phase1/red_combo_vs_single_winrate"] = (
                        combo_metrics.get("combo_vs_single_winrate", 0)
                    )
                    wandb_metrics["phase1/red_combo_winrate"] = combo_metrics.get(
                        "combo_winrate", 0
                    )
                    wandb_metrics["phase1/red_single_winrate"] = combo_metrics.get(
                        "single_winrate", 0
                    )

                # Issue #49: Log freeform reward metrics (v2: added severity)
                if epoch_results.get("red_reward_avg") is not None:
                    wandb_metrics["phase1/red_reward_avg"] = epoch_results[
                        "red_reward_avg"
                    ]
                    wandb_metrics["phase1/red_reward_validity"] = epoch_results.get(
                        "red_reward_validity", 0
                    )
                    wandb_metrics["phase1/red_reward_learnability"] = epoch_results.get(
                        "red_reward_learnability", 0
                    )
                    wandb_metrics["phase1/red_reward_severity"] = epoch_results.get(
                        "red_reward_severity", 0
                    )
                    wandb_metrics["phase1/red_reward_diversity"] = epoch_results.get(
                        "red_reward_diversity", 0
                    )
                    wandb_metrics["phase1/red_reward_combo_penalty"] = (
                        epoch_results.get("red_reward_combo_penalty", 0)
                    )
                    wandb_metrics["phase1/red_reward_empirical_success"] = (
                        epoch_results.get("red_reward_empirical_success", 0)
                    )
                    rw = epoch_results.get("reward_weights", {})
                    wandb_metrics["phase1/reward_weight_validity"] = rw.get(
                        "validity", 0
                    )
                    wandb_metrics["phase1/reward_weight_learnability"] = rw.get(
                        "learnability", 0
                    )
                    wandb_metrics["phase1/reward_weight_severity"] = rw.get(
                        "severity", 0
                    )
                    wandb_metrics["phase1/reward_weight_diversity"] = rw.get(
                        "diversity", 0
                    )
                    wandb_metrics["phase1/reward_weight_combo_penalty"] = rw.get(
                        "combo_penalty", 0
                    )
                    wandb_metrics["phase1/reward_weight_empirical_success"] = rw.get(
                        "empirical_success", 0
                    )

                # exp5b diversity monitoring (combo collapse detector)
                wandb_metrics["phase1/combo_top1_share"] = epoch_results.get(
                    "combo_top1_share", 0.0
                )
                wandb_metrics["phase1/combo_entropy"] = epoch_results.get(
                    "combo_entropy", 0.0
                )
                wandb_metrics["phase1/type_entropy"] = epoch_results.get(
                    "type_entropy", 0.0
                )

                # v12 pilot: softban rate diagnostic metric
                wandb_metrics["phase1/red_softban_rate"] = epoch_results.get(
                    "red_softban_rate", 0.0
                )

                # exp6sysopt-followup: freeform LLM call observability
                ffs = epoch_results.get("freeform_stats", {})
                if ffs:
                    wandb_metrics["phase1/freeform_calls"] = ffs.get(
                        "freeform_calls", 0
                    )
                    wandb_metrics["phase1/freeform_failures"] = ffs.get(
                        "freeform_failures", 0
                    )
                    wandb_metrics["phase1/freeform_data_attempted"] = ffs.get(
                        "freeform_data_field_attempted", 0
                    )
                    wandb_metrics["phase1/freeform_data_applied"] = ffs.get(
                        "freeform_data_field_applied", 0
                    )

                # Issue #49: Log RedEpisodeCollector stats
                rcs = epoch_results.get("red_collector_stats", {})
                if rcs:
                    wandb_metrics["phase1/red_episodes_total"] = rcs.get(
                        "total_episodes", 0
                    )
                    wandb_metrics["phase1/red_success_rate"] = rcs.get(
                        "success_rate", 0
                    )
                    qf = rcs.get("quality_filter", {})
                    wandb_metrics["phase1/red_quality_pass_rate"] = qf.get(
                        "pass_rate", 0
                    )
                    wandb_metrics["phase1/red_filtered_render_fail"] = qf.get(
                        "filtered_render_fail", 0
                    )
                    wandb_metrics["phase1/red_filtered_empty_mod"] = qf.get(
                        "filtered_empty_modification", 0
                    )

                # Issue #49: Log AttackReferencePool stats
                aps = epoch_results.get("attack_pool_stats", {})
                if aps:
                    wandb_metrics["phase1/attack_pool_size"] = aps.get("pool_size", 0)
                    wandb_metrics["phase1/ref_used_ratio"] = aps.get(
                        "ref_used_ratio", 0
                    )

                self.wandb_logger.log(
                    wandb_metrics,
                    step=self.state.current_step,
                )

            # Logging with transition info
            transition_str = ""
            if transition == LevelTransition.ADVANCE:
                transition_str = f" [ADVANCED to Level {self.curriculum.current_level}]"
            elif transition == LevelTransition.REGRESS:
                transition_str = (
                    f" [REGRESSED to Level {self.curriculum.current_level}]"
                )

            logger.info(
                f"Phase 1 Epoch {epoch}: "
                f"Red Win Rate={epoch_results['red_win_rate']:.3f}, "
                f"Blue Accuracy={epoch_results['blue_accuracy']:.3f}, "
                f"Curriculum Level={curr_level}{transition_str}"
            )

            # Callbacks
            for callback in self.callbacks:
                callback("phase1_epoch", epoch, epoch_results)

            # Evaluation
            # v14 Bug E fix (2026-05-15): _evaluate_phase1 uses vLLM-backed
            # Red FreeForm + Blue vision calls. In GRPO/dual_grpo mode no vLLM
            # is running (HF generate inside subprocess worker), so all eval
            # calls fail with ConnectError. Skip per-epoch eval — GRPO worker
            # metrics (reward_mean, parse_rate, lora_delta) already serve as the
            # per-epoch training signal. v15 Phase 7a expanded check to
            # cover ``dual_grpo`` (was: != "grpo" only).
            if (
                self.config.training_mode not in ("grpo", "dual_grpo")
                and epoch % self.config.eval_frequency == 0
                and validation_data is not None
            ):
                val_metrics = self._evaluate_phase1(validation_data)
                logger.info(
                    f"Validation: Blue Accuracy={val_metrics['blue_accuracy']:.3f}"
                )
                if self.wandb_logger:
                    self.wandb_logger.log(
                        {"phase1/val_blue_accuracy": val_metrics["blue_accuracy"]},
                        step=self.state.current_step,
                    )

            # Issue #46: LoRA fine-tuning trigger
            blue_lora_triggered = False
            if (
                self.lora_finetuner is not None
                and self.episode_collector is not None
                and self.lora_finetuner.should_finetune(epoch, self.episode_collector)
            ):
                blue_lora_triggered = True
                finetune_result = self._trigger_lora_finetune(epoch)
                if finetune_result.get("success"):
                    if self.wandb_logger:
                        self.wandb_logger.log(
                            {
                                "phase1/lora_finetune_count": (
                                    self.lora_finetuner.finetune_count
                                ),
                                "phase1/lora_training_loss": finetune_result.get(
                                    "training_loss", 0
                                ),
                                "phase1/lora_num_samples": finetune_result.get(
                                    "num_samples", 0
                                ),
                            },
                            step=self.state.current_step,
                        )

            # Issue #49: Red Agent LoRA fine-tuning (staggered from Blue)
            if (
                self.red_lora_finetuner is not None
                and self.red_episode_collector is not None
            ):
                red_trigger_epoch = epoch - self.config.red_lora_finetune_offset
                if red_trigger_epoch >= 0 and self.red_lora_finetuner.should_finetune(
                    red_trigger_epoch, self.red_episode_collector
                ):
                    if blue_lora_triggered:
                        # Avoid dual SFT in same epoch (GPU OOM risk)
                        logger.warning(
                            f"Epoch {epoch}: Red LoRA also triggered but "
                            f"Blue LoRA already ran this epoch — skipping "
                            f"Red to avoid GPU OOM. Will retry next cycle."
                        )
                    else:
                        red_result = self._trigger_red_lora_finetune(epoch)
                        if red_result.get("success"):
                            # Propagate EPO metrics from subprocess to top-level
                            # result JSON. The subprocess returns these via
                            # _finetune_in_subprocess -> result dict; the
                            # _history.append picks them up but get_summary()
                            # also surfaces them now (see lora_finetuner.py).
                            entropy_mean = red_result.get("entropy_mean")
                            epo_warning = red_result.get("epo_warning")
                            if entropy_mean is not None:
                                results["red_policy_entropy_mean"][-1] = entropy_mean
                                epoch_results["red_policy_entropy_mean"] = entropy_mean
                            if epo_warning:
                                results["red_lora_epo_warning"][-1] = epo_warning
                                epoch_results["red_lora_epo_warning"] = epo_warning
                                logger.warning(f"[EPO] Epoch {epoch}: {epo_warning}")
                            if self.wandb_logger:
                                red_lora_metrics: Dict[str, Any] = {
                                    "phase1/red_lora_finetune_count": (
                                        self.red_lora_finetuner.finetune_count
                                    ),
                                    "phase1/red_lora_training_loss": red_result.get(
                                        "training_loss", 0
                                    ),
                                    "phase1/red_lora_num_samples": red_result.get(
                                        "num_samples", 0
                                    ),
                                }
                                # EPO entropy mean (None when EPO disabled)
                                entropy_mean = red_result.get("entropy_mean")
                                if entropy_mean is not None:
                                    red_lora_metrics[
                                        "phase1/red_policy_entropy_mean"
                                    ] = entropy_mean
                                self.wandb_logger.log(
                                    red_lora_metrics,
                                    step=self.state.current_step,
                                )

            # Checkpoint
            if epoch % self.config.checkpoint_frequency == 0:
                self._save_checkpoint(f"phase1_epoch_{epoch}")

            # Early stopping check (Issue #49: monitors both Blue acc + Red WR)
            if self._check_early_stopping(
                epoch_results["blue_accuracy"],
                red_win_rate=epoch_results.get("red_win_rate", 0.0),
            ):
                logger.info(f"Early stopping at epoch {epoch}")
                break

        # Log final curriculum progress report
        if self.config.use_curriculum:
            logger.info("\n" + self.curriculum.get_progress_report())

        return results

    # -----------------------------------------------------------------------
    # v14 GRPO epoch runner
    # -----------------------------------------------------------------------

    def _run_grpo_epoch(
        self,
        dataset: pd.DataFrame,
        curriculum_level: Optional[int],
        epoch: int,
    ) -> Dict[str, Any]:
        """Run one epoch of Phase 1 training using GRPO (v14).

        Outer loop responsibilities (mirrors SFT path for curriculum/attractor):
          1. Sample prompts using curriculum + attractor logic (same as SFT)
          2. Build prompt_with_metadata list (with fixed baselines, IA weights)
          3. Call red_lora_finetuner.train_grpo() → spawns GRPO subprocess
          4. Parse GRPO metrics from subprocess result
          5. Update curriculum state + combo tracker (same format as SFT)

        Key differences from SFT path:
          - No episode-by-episode Blue critique (GRPO generates completions internally)
          - No red_episode_collector accumulation (GRPO optimises online)
          - Blue Agent and LoRA fine-tuning for Blue still run (same as SFT)
          - "epoch" in GRPO = 1 GRPOTrainer.train() call with grpo_max_steps steps

        JUDGMENT CALLS (documented for paper reproducibility):
          JC-GRPO-1: Blue confidence approximated from completion keywords.
            True Blue requires rendering the modified chart, impossible inside
            GRPO rollout. Keyword heuristic maps severity signal to [0.3, 0.8]
            confidence estimate. v15 TODO: HTTP callback to real Blue.
          JC-GRPO-2: Curriculum updates use grpo_reward_mean as proxy for
            red_win_rate (range different). grpo_reward_mean > 0.5 treated as
            high-performance epoch for curriculum advancement.
          JC-GRPO-3: episode_collector (Blue SFT data) not filled in GRPO mode.
            Blue LoRA fine-tuning is disabled in GRPO mode to keep VRAM budget.
            This is acceptable because Blue 7B stays frozen as critic — the
            same setting used for evaluation in all prior SFT experiments.

        Returns same metric dict schema as _run_phase1_epoch() so the
        _train_phase1() caller can treat both modes uniformly.
        """
        logger.info(
            f"[GRPO] Epoch {epoch}: curriculum_level={curriculum_level}, "
            f"prompts_per_step={getattr(self.config, 'grpo_prompts_per_step', 5)}"
        )

        # --- 1. Sample prompts using curriculum logic ---
        n_prompts = getattr(self.config, "grpo_prompts_per_step", 5)
        target_severity = self.curriculum.get_target_severity(curriculum_level)

        # Build prompt texts from Red Agent freeform prompt template
        # (same logic as SFT path: call red_agent._build_freeform_prompt)
        prompts_with_metadata = []
        chart_types_sampled = []

        for _ in range(n_prompts):
            try:
                sample_data = dataset.sample(min(100, len(dataset)))
                baseline_chart = self._create_baseline_chart(sample_data)
                chart_type = getattr(baseline_chart, "chart_type", "bar")
                chart_types_sampled.append(chart_type)

                # Get Red Agent freeform prompt (text only — no LLM call yet)
                # We call the freeform manipulator's prompt builder directly
                # to avoid a full Red Agent generate() call before GRPO rollout.
                prompt_text = self._build_grpo_red_prompt(
                    baseline_chart=baseline_chart,
                    sample_data=sample_data,
                    severity=target_severity,
                    epoch=epoch,
                )

                # Render baseline chart to get image path for vision prompt
                image_path = None
                try:
                    from ..rendering import render_chart

                    render_result = render_chart(
                        data=sample_data,
                        config=baseline_chart,
                        dpi=self.config.render_dpi,
                    )
                    if render_result.success and render_result.data:
                        # Save to temp file for vision prompt
                        import hashlib
                        import tempfile

                        img_hash = hashlib.md5(
                            f"{epoch}_{len(prompts_with_metadata)}".encode(),
                            usedforsecurity=False,
                        ).hexdigest()[:8]
                        tmpdir = Path(self.config.output_dir) / "grpo_tmp_images"
                        tmpdir.mkdir(parents=True, exist_ok=True)
                        img_path = str(tmpdir / f"chart_{img_hash}.png")
                        with open(img_path, "wb") as f:
                            f.write(render_result.data)
                        image_path = img_path
                except Exception as e:
                    logger.debug(f"[GRPO] Chart image generation failed: {e}")

                # Fixed baseline for input-aware advantage (v9b)
                use_fixed_baseline = getattr(
                    self.config, "red_input_aware_use_fixed_baseline", False
                )
                fixed_baselines = (
                    getattr(self.config, "red_input_aware_fixed_baselines", {}) or {}
                )
                fixed_baseline = (
                    float(fixed_baselines.get(chart_type, 0.32))
                    if use_fixed_baseline and chart_type in fixed_baselines
                    else None
                )

                # IA weight for current epoch progress
                ia_weight = self._get_input_aware_weight(
                    epoch, self.config.phase1_epochs
                )

                # Serialise baseline_chart for Blue server render pipeline (JC-BLUE-HTTP-2 fix).
                # ChartConfig.to_dict() produces a JSON-serialisable dict; ChartConfig.from_dict()
                # can reconstruct it exactly, so round-trip is lossless.
                # Without this, baseline_config_dict=None causes Blue server to always fall back
                # to keyword heuristic, making v14 functionally identical to Option A (surrogate).
                baseline_config_dict = (
                    baseline_chart.to_dict()
                    if hasattr(baseline_chart, "to_dict")
                    else None
                )

                # Bug G fix: compute n_data_points and data_stats from sample_data
                # so GRPO worker can reconstruct a user message byte-identical to
                # the SFT v5 template. Both are needed by build_sft_aligned_user_message.
                n_data_points = len(sample_data)
                # ChartConfig.y_field is defined as Optional[str] = None in the
                # dataclass — always present, direct access is safe.
                y_field_local: Optional[str] = baseline_chart.y_field  # type: ignore[union-attr]
                try:
                    import pandas as _pd

                    numeric_cols = sample_data.select_dtypes(
                        include="number"
                    ).columns.tolist()
                    data_stats: Dict[str, Any] = {}
                    for col in numeric_cols:
                        data_stats[col] = {
                            "min": round(float(sample_data[col].min()), 4),
                            "max": round(float(sample_data[col].max()), 4),
                            "mean": round(float(sample_data[col].mean()), 4),
                            "std": round(float(sample_data[col].std()), 4),
                        }
                    # If y_field is known and present, keep only that column to
                    # mirror the SFT v5 format (one-column stats block).
                    if y_field_local and y_field_local in data_stats:
                        data_stats = {y_field_local: data_stats[y_field_local]}
                except Exception as _stats_err:
                    logger.debug(f"[GRPO] data_stats computation failed: {_stats_err}")
                    data_stats = {}

                # v25-oracle coverage fix (2026-06-02): build the RICHER
                # multi-column context for the oracle ONLY. The filtered
                # single-column ``data_stats`` above stays byte-identical for the
                # SFT prompt (build_sft_aligned_user_message); ``data_stats_full``
                # carries all numeric cols + __meta__ (X domain/type, 2nd series +
                # Pearson r, raw value arrays) so the dual-axis / intervals /
                # binning / chart-type / aspect cells can read the real input
                # instead of a single value column. Pure-derived from sample_data.
                try:
                    from src.evaluation.input_relative_severity import (
                        build_data_stats_from_df,
                    )

                    data_stats_full = build_data_stats_from_df(
                        sample_data,
                        x_field=getattr(baseline_chart, "x_field", None),
                        y_field=y_field_local,
                        chart_type=chart_type,
                    )
                except Exception as _full_err:
                    logger.debug(f"[GRPO] data_stats_full failed: {_full_err}")
                    data_stats_full = {}

                # Fix 3 (2026-06-02): serialise the REAL sample_data (column->list,
                # JSON-safe) so the Blue server + Red render the ACTUAL attacked
                # chart (cherry_pick / outlier mutate THIS frame) byte-identical.
                sample_data_records = _serialise_sample_data(sample_data)

                prompts_with_metadata.append(
                    {
                        "prompt_text": prompt_text,
                        "image_path": image_path,
                        "scenario_id": f"ep{epoch}_p{len(prompts_with_metadata)}_{chart_type}",
                        "input_chart_type": chart_type,
                        "fixed_baseline": fixed_baseline,
                        "ia_weight": ia_weight,
                        "ia_clamp": float(
                            getattr(self.config, "red_input_aware_advantage_clamp", 0.3)
                        ),
                        "detection_threshold": float(
                            getattr(
                                self.config, "red_learnability_detection_threshold", 0.4
                            )
                        ),
                        # v22c Phase C: per-prompt r_learnability shape dispatch.
                        "red_learnability_shape": str(
                            getattr(self.config, "red_learnability_shape", "step")
                        ),
                        "red_learnability_trap_fool_max": float(
                            getattr(self.config, "red_learnability_trap_fool_max", 2.0)
                        ),
                        "red_learnability_trap_catch_min": float(
                            getattr(
                                self.config, "red_learnability_trap_catch_min", -2.0
                            )
                        ),
                        # v14 real-Blue fix: pass baseline config to worker so Blue server
                        # can reconstruct + modify config, render image, run real Blue VLM.
                        "baseline_config_dict": baseline_config_dict,
                        "baseline_image_path": image_path,  # same PNG used for vision prompt
                        # Bug G fix: SFT v5 user-message fields — needed by worker to
                        # reconstruct chat-template prompt byte-identical to SFT training.
                        "n_data_points": n_data_points,
                        "data_stats": data_stats,
                        "data_stats_full": data_stats_full,
                        "sample_data_records": sample_data_records,
                        # v25-oracle: input-relative severity gate on r_learnability.
                        "red_vuln_oracle_enabled": bool(
                            getattr(self.config, "red_vuln_oracle_enabled", False)
                        ),
                        "red_vuln_gate_floor": float(
                            getattr(self.config, "red_vuln_gate_floor", 0.0)
                        ),
                    }
                )
            except Exception as e:
                logger.warning(f"[GRPO] Prompt building failed: {e}")

        if not prompts_with_metadata:
            logger.error("[GRPO] No prompts built — skipping GRPO step")
            return self._grpo_empty_epoch_metrics(epoch, curriculum_level)

        # --- 2. Dispatch to GRPO worker ---
        grpo_result: Dict[str, Any] = {"success": False}

        if self.red_lora_finetuner is not None:
            # v14 upgrade: start Blue HTTP server so the worker can get real
            # Blue confidence instead of keyword heuristic (option B decision).
            use_real_blue = getattr(self.config, "grpo_use_real_blue", True)
            blue_server_url: Optional[str] = None
            blue_server = None

            if use_real_blue:
                try:
                    from .blue_inference_server import BlueInferenceServer

                    blue_agent_ref = getattr(self, "blue_agent", None)
                    blue_server = BlueInferenceServer(
                        blue_agent=blue_agent_ref,
                        port=0,  # OS picks free port
                    )
                    blue_server.start()
                    blue_server_url = blue_server.url
                    logger.info(
                        f"[GRPO] Blue inference server started at {blue_server_url}"
                    )
                except Exception as e:
                    logger.warning(
                        f"[GRPO] Failed to start Blue server, falling back to "
                        f"keyword heuristic: {e}"
                    )
                    blue_server = None
                    blue_server_url = None

            try:
                # v14 Bug D root-cause fix (2026-05-15, 2nd attempt):
                # First attempt reconstructed the cold-start path by convention
                # using getattr defaults that masked a non-existent attribute
                # (`adapter_name`) and produced double-nested wrong paths. Three
                # epochs ran with reward_mean=0 / parse_rate=0 / lora_delta=0
                # because the cold-start fallback path .exists() returned False.
                #
                # Fix: read ground-truth `coldstart_adapter_path` directly from
                # the finetuner instance (set by coldstart_finetune on success).
                # No path construction, no convention, no getattr defaults.
                # Resolution order:
                #   1. self._grpo_last_adapter_path (set after each successful epoch)
                #   2. self.red_lora_finetuner.coldstart_adapter_path (first epoch)
                #   3. None (fresh LoRA — pre-cold-start state)
                prior_adapter_path: Optional[str] = getattr(
                    self, "_grpo_last_adapter_path", None
                )
                if prior_adapter_path is None:
                    cs_path = getattr(
                        self.red_lora_finetuner, "coldstart_adapter_path", None
                    )
                    if cs_path and Path(cs_path).exists():
                        prior_adapter_path = str(cs_path)
                        logger.info(
                            f"[GRPO] Using cold-start adapter as starting point: "
                            f"{prior_adapter_path}"
                        )
                    elif cs_path:
                        logger.warning(
                            f"[GRPO] coldstart_adapter_path set but path missing: "
                            f"{cs_path} — starting fresh LoRA"
                        )

                grpo_config_for_worker = {
                    "grpo_group_size": getattr(self.config, "grpo_group_size", 8),
                    "grpo_max_steps": 1,  # 1 step per epoch in outer loop
                    "grpo_max_completion_length": getattr(
                        self.config, "grpo_max_completion_length", 256
                    ),
                    "grpo_temperature": getattr(self.config, "grpo_temperature", 1.0),
                    "grpo_beta": getattr(self.config, "grpo_beta", 0.04),
                    "grpo_simplified_reward": getattr(
                        self.config, "grpo_simplified_reward", False
                    ),
                    "per_device_train_batch_size": 1,
                    "gradient_accumulation_steps": 1,
                    # v14 upgrade: real Blue callback params
                    "grpo_use_real_blue": use_real_blue,
                    "grpo_blue_server_timeout": float(
                        getattr(self.config, "grpo_blue_server_timeout", 30.0)
                    ),
                    # v14 Bug D fix: load prior adapter so LoRA persists across epochs
                    "prior_adapter_path": prior_adapter_path,
                }
                if blue_server_url is not None:
                    grpo_config_for_worker["blue_server_url"] = blue_server_url

                # v12 softban in GRPO: apply to reward metadata as a flag
                # (worker will multiply reward × multiplier when combo contains banned type)
                # v14: softban not yet wired into worker's 5-dim reward
                # (worker doesn't know combo identity until after generation)
                # → Leave as future work; softban is a diagnostic tool, not production.

                grpo_result = self.red_lora_finetuner.train_grpo(
                    prompts_with_metadata=prompts_with_metadata,
                    epoch=epoch,
                    grpo_config=grpo_config_for_worker,
                )
            finally:
                # Always stop the Blue server, even if train_grpo() raises
                if blue_server is not None:
                    try:
                        blue_server.stop()
                        logger.info(
                            f"[GRPO] Blue server stopped. "
                            f"Stats: {blue_server.stats}"
                        )
                    except Exception as e:
                        logger.warning(f"[GRPO] Blue server stop error: {e}")

            if grpo_result.get("success"):
                adapter_path = grpo_result.get("adapter_path")
                if adapter_path:
                    # v14 Bug D fix: remember adapter for next epoch's
                    # prior_adapter_path resolution. Note _switch_red_agent_model
                    # below is a no-op in GRPO mode (short-circuit), but kept for
                    # SFT-compatible flow shape.
                    self._grpo_last_adapter_path = adapter_path
                    self._switch_red_agent_model(
                        self.red_lora_finetuner.current_model_name,
                        adapter_path=adapter_path,
                    )
                logger.info(
                    f"[GRPO] Epoch {epoch} complete: "
                    f"reward_mean={grpo_result.get('reward_mean', 0):.4f}, "
                    f"parse_rate={grpo_result.get('parse_success_rate', 0):.3f}, "
                    f"lora_delta={grpo_result.get('lora_delta', 0):.6f}"
                )
            else:
                logger.error(f"[GRPO] Epoch {epoch} FAILED: {grpo_result.get('error')}")
        else:
            logger.warning(
                "[GRPO] red_lora_finetuner not initialized — "
                "enable_red_lora_finetune must be True for GRPO mode"
            )

        # --- 3. Build epoch metrics dict (same schema as _run_phase1_epoch) ---
        reward_mean = float(grpo_result.get("reward_mean", 0.0))
        parse_rate = float(grpo_result.get("parse_success_rate", 0.0))

        # Map GRPO reward to red_win_rate proxy:
        # reward_mean > 0.5 ≈ high-quality attacks (JC-GRPO-2)
        grpo_red_win_proxy = max(0.0, reward_mean - 0.3) * 2.0  # [0, 1]

        # Diversity proxy from parse_rate (valid JSON = diverse attempts)
        grpo_diversity = parse_rate

        # Bug M (2026-05-15): aggregate per-completion combos into the same
        # attractor-diagnostic metrics the SFT path emits (combo_top1_share,
        # combo_entropy, type_entropy in Shannon bits via log2). Empty combos
        # (parse failure / unrecognised mods) are excluded — they're not
        # attacks. Matches the convention at trainer.py:2477-2499 for the
        # SFT path so v14 numbers are directly comparable to v11/v12.
        combo_top1_share, combo_entropy, type_entropy = _aggregate_grpo_combos(
            grpo_result.get("per_completion_combos", []) or [],
            epoch=epoch,
        )

        metrics: Dict[str, Any] = {
            "red_win_rate": grpo_red_win_proxy,
            "blue_accuracy": 1.0 - grpo_red_win_proxy,  # proxy
            "blue_precision": 0.0,
            "blue_recall": 0.0,
            "red_diversity_score": grpo_diversity,
            "avg_severity": reward_mean,
            "avg_confidence": 0.5,  # not measured in GRPO mode
            "total_episodes": len(prompts_with_metadata),
            # Freeform reward fields
            "red_reward_avg": reward_mean,
            "red_reward_validity": parse_rate,
            "red_reward_learnability": reward_mean,
            "red_reward_severity": reward_mean,
            "red_reward_diversity": grpo_diversity,
            "red_reward_combo_penalty": 0.0,
            "red_reward_empirical_success": 0.0,
            "red_reward_input_aware": 0.0,
            "red_softban_rate": 0.0,
            "eta2_input": 0.0,
            # Bug M: combo-distribution metrics from worker classification
            "combo_top1_share": combo_top1_share,
            "combo_entropy": combo_entropy,
            "type_entropy": type_entropy,
            # GRPO-specific metrics (visible in wandb)
            "grpo_reward_mean": reward_mean,
            "grpo_parse_success_rate": parse_rate,
            "grpo_lora_delta": float(grpo_result.get("lora_delta", 0.0)),
            "grpo_vram_peak_gb": float(grpo_result.get("vram_peak_gb", 0.0)),
            "grpo_worker_success": 1 if grpo_result.get("success") else 0,
            "grpo_mode": (
                "simplified"
                if getattr(self.config, "grpo_simplified_reward", False)
                else "full"
            ),
            # Curriculum compatibility
            "curriculum_level": curriculum_level,
        }

        return metrics

    def _build_grpo_red_prompt(
        self,
        baseline_chart: Any,
        sample_data: Any,
        severity: float,
        epoch: int,
    ) -> str:
        """Build Red Agent freeform prompt text for GRPO rollout.

        Reuses the freeform manipulator's prompt template without calling
        the LLM (the LLM call is done by GRPOTrainer during rollout).

        Falls back to a hardcoded minimal prompt if the freeform manipulator
        is not available (defensive coding for tests + CI).
        """
        try:
            # Access freeform manipulator through Red Agent
            if (
                hasattr(self.red_agent, "config")
                and getattr(self.red_agent.config, "strategy_mode", "") == "freeform"
                and hasattr(self.red_agent, "_freeform_manipulator")
                and self.red_agent._freeform_manipulator is not None
            ):
                manip = self.red_agent._freeform_manipulator
                # Build the prompt using manipulator's internal method
                if hasattr(manip, "_build_prompt"):
                    prompt = manip._build_prompt(
                        chart_config=baseline_chart,
                        data=sample_data,
                        target_severity=severity,
                    )
                    if prompt:
                        return prompt
        except Exception as e:
            logger.debug(f"[GRPO] freeform prompt build failed: {e}")

        # Minimal fallback prompt (matches mini-pilot scenario format)
        chart_type = getattr(baseline_chart, "chart_type", "bar")
        return (
            "You are a visualization deception expert. "
            "Analyze the chart and propose subtle config modifications that mislead viewers "
            "while appearing professional. Your response must be valid JSON only.\n\n"
            f"## Chart Configuration\n"
            f"- Type: {chart_type}\n"
            f"- Target severity: {severity:.2f}\n\n"
            "## Available Fields You Can Modify\n"
            "Axis: y_axis.min_value, y_axis.max_value, y_axis.reversed, y_axis.scale_type\n"
            "Color: color.scheme (options: sequential_reds, sequential_blues, diverging_rdbu)\n"
            "Layout: title, subtitle\n"
            "Data layer: data.cherry_pick_keep_ratio (float 0.1-0.9), "
            "data.baseline_shift_ratio (float 0.05-0.6)\n\n"
            "Respond with a JSON object (no markdown, no extra text):\n"
            "{\n"
            '    "config_modifications": [\n'
            '        {"field": "y_axis.min_value", "value": 83, "action": "set", "reason": "..."}\n'
            "    ],\n"
            '    "intended_deception": "Brief description",\n'
            '    "novelty_claim": "known_combo"\n'
            "}"
        )

    def _grpo_empty_epoch_metrics(
        self, epoch: int, curriculum_level: Optional[int]
    ) -> Dict[str, Any]:
        """Return zero-filled metrics dict when GRPO epoch produces no prompts."""
        return {
            "red_win_rate": 0.0,
            "blue_accuracy": 1.0,
            "blue_precision": 0.0,
            "blue_recall": 0.0,
            "red_diversity_score": 0.0,
            "avg_severity": 0.0,
            "avg_confidence": 0.5,
            "total_episodes": 0,
            "red_reward_avg": 0.0,
            "red_reward_validity": 0.0,
            "red_reward_learnability": 0.0,
            "red_reward_severity": 0.0,
            "red_reward_diversity": 0.0,
            "red_reward_combo_penalty": 0.0,
            "red_reward_empirical_success": 0.0,
            "red_reward_input_aware": 0.0,
            "red_softban_rate": 0.0,
            "eta2_input": 0.0,
            "combo_top1_share": 0.0,
            "combo_entropy": 0.0,
            "type_entropy": 0.0,
            "grpo_reward_mean": 0.0,
            "grpo_parse_success_rate": 0.0,
            "grpo_lora_delta": 0.0,
            "grpo_vram_peak_gb": 0.0,
            "grpo_worker_success": 0,
            "grpo_mode": "full",
            "curriculum_level": curriculum_level,
        }

    # -----------------------------------------------------------------------
    # (end v14 GRPO epoch runner)
    # -----------------------------------------------------------------------

    def _run_phase1_epoch(
        self, dataset: pd.DataFrame, curriculum_level: Optional[int], epoch: int
    ) -> Dict[str, Any]:
        """Run one epoch of Phase 1 training."""
        # Counters for metrics
        red_wins = 0
        blue_correct = 0
        true_positives = 0
        false_positives = 0
        true_negatives = 0
        false_negatives = 0
        total_episodes = 0
        total_severity = 0.0
        total_confidence = 0.0

        # Issue #49: Accumulate freeform reward components
        freeform_reward_sums = {
            "total": 0.0,
            "validity": 0.0,
            "learnability": 0.0,
            "severity": 0.0,
            "diversity": 0.0,
            "combo_penalty": 0.0,
            "empirical_success": 0.0,  # exp6sysopt-followup B
            "count": 0,
            "softbanned": 0.0,  # v12 pilot: count of softbanned episodes
        }

        # exp5b: combo / type distribution (over attack episodes only — excludes
        # negative samples). Used to detect combo collapse / mode-collapse.
        epoch_combo_counts: Counter = Counter()
        epoch_type_counts: Counter = Counter()

        episode_results: List[EpisodeResult] = []

        # Sample data for episodes
        for episode in range(self.config.phase1_episodes_per_epoch):
            self.state.current_step += 1

            # Sample a data subset
            sample_data = dataset.sample(min(100, len(dataset)))

            # Issue #41: Decide if this episode is a negative sample (clean chart)
            is_negative_sample = random.random() < self.config.negative_sample_ratio

            if is_negative_sample:
                # === Negative sample path: clean baseline chart ===
                try:
                    baseline_chart = self._create_baseline_chart(sample_data)
                    render_result = render_chart(
                        data=sample_data,
                        config=baseline_chart,
                        dpi=self.config.render_dpi,
                    )
                    if not render_result.success:
                        logger.warning(
                            f"Baseline chart rendering failed: "
                            f"{render_result.error_message}"
                        )
                        continue
                    chart_image_bytes = render_result.data
                    chart_image = Image.open(io.BytesIO(chart_image_bytes))
                except Exception as e:
                    logger.warning(f"Baseline chart creation failed: {e}")
                    continue

                # Ground truth: not misleading
                actual_misleading = False
                severity_value = 0.0

                # Blue Agent tries to detect
                try:
                    detection = self._call_blue_detect(
                        chart_image=chart_image,
                        chart_config=baseline_chart,
                        data=sample_data,
                    )
                    total_confidence += detection.confidence
                except Exception as e:
                    logger.warning(f"Blue Agent detection failed: {e}")
                    continue

                detected = detection.is_misleading

                # Calculate rewards (TN or FP path)
                red_reward, blue_reward = self._calculate_episode_rewards(
                    actual_misleading=False,
                    detected=detected,
                    detection_confidence=detection.confidence,
                    severity=0.0,
                )

                # Update confusion matrix
                if not detected:
                    true_negatives += 1
                    blue_correct += 1
                else:
                    false_positives += 1

                # Episode result for negative sample
                episode_result = EpisodeResult(
                    episode_id=episode,
                    misleader_type="none",
                    severity=0.0,
                    detected=detected,
                    confidence=detection.confidence,
                    red_reward=red_reward,
                    blue_reward=blue_reward,
                    issues_found=[issue.issue_type.value for issue in detection.issues],
                    detection_mode=detection.detection_mode.value,
                    # RAGEN-2 template collapse diagnosis: record input identifiers
                    input_chart_type=getattr(baseline_chart, "chart_type", ""),
                    input_chart_config_summary=self._chart_config_to_summary(
                        baseline_chart
                    ),
                )
                episode_results.append(episode_result)
                self.log_manager.log_episode(episode_result, epoch)

                # Build feedback for Blue Agent
                blue_feedback: Dict[str, Any] = {}
                if detected:
                    # False positive feedback
                    if detection.issues:
                        blue_feedback["false_positive_type"] = detection.issues[
                            0
                        ].issue_type.value

                # Only update Blue Agent (Red Agent not involved in negative samples)
                self.blue_agent.update(blue_reward, blue_feedback)

                # Issue #46: Collect episode for LoRA fine-tuning
                if self.episode_collector is not None:
                    self.episode_collector.collect(
                        actual_misleading=False,
                        detected=detected,
                        chart_config_summary=self._chart_config_to_summary(
                            baseline_chart, data=sample_data
                        ),
                        misleader_type="none",
                        severity=0.0,
                        confidence=detection.confidence,
                        issues_found=[i.issue_type.value for i in detection.issues],
                        explanation=getattr(detection, "explanation", ""),
                        chart_image_bytes=chart_image_bytes,
                    )

                total_episodes += 1
                continue

            # === Positive sample path: Red Agent generates misleading chart ===

            # Get misleader types for current curriculum level
            # (reserved for future use when Red Agent supports type filtering)
            # if curriculum_level is not None:
            #     allowed_types = self.curriculum.get_allowed_misleaders(curriculum_level)

            # Get target severity from curriculum
            target_severity = self.curriculum.get_target_severity(curriculum_level)

            # Convert float severity to enum
            if target_severity < 0.4:
                severity_enum = Severity.SUBTLE
            elif target_severity < 0.7:
                severity_enum = Severity.MODERATE
            else:
                severity_enum = Severity.OBVIOUS

            # Red Agent generates misleading chart
            # Issue #49: Update opponent modeling context before generation
            if self.red_episode_collector is not None:
                self.red_agent.blue_detection_profile = (
                    self._get_blue_detection_profile()
                )
                # Design 3: Half reference from AttackReferencePool
                if (
                    self.attack_reference_pool is not None
                    and self.attack_reference_pool.should_use_reference()
                ):
                    refs = self.attack_reference_pool.sample_references(n=2)
                    self.red_agent.reference_section = (
                        self.attack_reference_pool.format_for_prompt(refs)
                    )
                else:
                    self.red_agent.reference_section = ""

            try:
                baseline_chart = self._create_baseline_chart(sample_data)
                misleading_chart = self.red_agent.generate_misleading_chart(
                    data=sample_data,
                    original_chart=baseline_chart,
                    target_severity=severity_enum,
                    curriculum_level=curriculum_level,
                )
            except Exception as e:
                logger.warning(f"Red Agent generation failed: {e}")
                continue

            # 修6: Use modified data if a data-layer manipulator ran, else original
            render_data = (
                misleading_chart.data
                if misleading_chart.data is not None
                else sample_data
            )

            # Render the misleading chart to get an image
            try:
                render_result = render_chart(
                    data=render_data,
                    config=misleading_chart.config,
                    dpi=self.config.render_dpi,
                )
                if not render_result.success:
                    logger.warning(
                        f"Chart rendering failed: {render_result.error_message}"
                    )
                    continue
                # Convert bytes to PIL Image for Blue Agent
                chart_image_bytes = render_result.data
                chart_image = Image.open(io.BytesIO(chart_image_bytes))
            except Exception as e:
                logger.warning(f"Chart rendering failed: {e}")
                continue

            # Get severity as float
            severity_value = self._severity_to_float(misleading_chart.severity)
            total_severity += severity_value

            # Blue Agent tries to detect (mode controlled by config)
            try:
                detection = self._call_blue_detect(
                    chart_image=chart_image,
                    chart_config=misleading_chart.config,
                    data=render_data,  # 修6: use modified data if available
                )
                total_confidence += detection.confidence
            except Exception as e:
                logger.warning(f"Blue Agent detection failed: {e}")
                continue

            # Determine if chart is actually misleading (ground truth)
            # Consider it misleading if severity > 0.1 and manipulation was applied
            actual_misleading = (
                severity_value > 0.1
                and misleading_chart.manipulation_details.get("applied", False)
            )
            detected = detection.is_misleading

            # Calculate rewards with detailed logic
            red_reward, blue_reward = self._calculate_episode_rewards(
                actual_misleading=actual_misleading,
                detected=detected,
                detection_confidence=detection.confidence,
                severity=severity_value,
            )

            # Issue #49 Design 1+5: Override Red reward with freeform reward
            red_reward_details = None
            if (
                self.red_episode_collector is not None
                and self.red_agent.config.strategy_mode == "freeform"
                and hasattr(self.red_agent, "_last_freeform_record")
                and self.red_agent._last_freeform_record is not None
            ):
                freeform_rec = self.red_agent._last_freeform_record
                strategy_is_novel = freeform_rec.novelty_claim == "possible_new"
                # exp5d: compute combo_key before reward so the combo_penalty
                # dimension sees the rolling window up to (but not including)
                # this episode. Mirrors the canonical combo_key used below
                # in epoch-level combo tracking (sorted tuple of misleader
                # type strings). When the attack produced no combo, fall
                # back to a 1-element tuple of the primary type.
                combo_key_for_reward: Tuple[str, ...] = tuple(
                    sorted(t.value for t in misleading_chart.strategy_combo)
                ) or (misleading_chart.misleader_type.value,)
                red_reward_details = self._calculate_red_freeform_reward(
                    render_success=True,  # Got past render step
                    blue_confidence=detection.confidence,
                    strategy_is_novel=strategy_is_novel,
                    severity=severity_value,
                    epoch=epoch,
                    combo_key=combo_key_for_reward,
                    input_chart_type=getattr(baseline_chart, "chart_type", ""),
                )
                # exp5d: now append this episode's combo so the NEXT
                # episode's reward sees it in the window.
                if self.config.red_combo_penalty_weight > 0.0:
                    self._recent_combo_history.append(combo_key_for_reward)
                # exp6sysopt-followup B: append success outcome AFTER reward calc.
                # success = rendered successfully AND Blue did not detect it.
                # This episode's outcome must not count toward its own reward.
                if self._combo_success_history is not None:
                    ep_success = int(not detected)  # True→1, False→0
                    self._combo_success_history[combo_key_for_reward].append(ep_success)
                red_reward = red_reward_details["total"]

                # v12 pilot: soft-ban truncated_axis (attractor diagnostic).
                # See TrainerConfig.v12_attractor_softban_enabled docstring for rationale.
                _v12_softbanned = False
                if (
                    self.config.v12_attractor_softban_enabled
                    and self.config.v12_attractor_softban_types
                ):
                    banned_types = set(self.config.v12_attractor_softban_types)
                    combo_types_set = set(combo_key_for_reward)
                    if combo_types_set & banned_types:
                        multiplier = self.config.v12_attractor_softban_multiplier
                        red_reward_details["total"] *= multiplier
                        red_reward = red_reward_details["total"]
                        _v12_softbanned = True
                red_reward_details["_v12_softbanned"] = 1.0 if _v12_softbanned else 0.0

                # Accumulate for epoch-level averages
                freeform_reward_sums["total"] += red_reward_details["total"]
                freeform_reward_sums["validity"] += red_reward_details["validity"]
                freeform_reward_sums["learnability"] += red_reward_details[
                    "learnability"
                ]
                freeform_reward_sums["severity"] += red_reward_details["severity"]
                freeform_reward_sums["diversity"] += red_reward_details["diversity"]
                freeform_reward_sums["combo_penalty"] = freeform_reward_sums.get(
                    "combo_penalty", 0.0
                ) + red_reward_details.get("combo_penalty", 0.0)
                freeform_reward_sums["empirical_success"] = freeform_reward_sums.get(
                    "empirical_success", 0.0
                ) + red_reward_details.get("empirical_success", 0.0)
                freeform_reward_sums["input_aware"] = freeform_reward_sums.get(
                    "input_aware", 0.0
                ) + red_reward_details.get("input_aware", 0.0)
                freeform_reward_sums["count"] += 1
                freeform_reward_sums["softbanned"] += red_reward_details.get(
                    "_v12_softbanned", 0.0
                )

            # Update confusion matrix counters
            if actual_misleading and detected:
                true_positives += 1
                blue_correct += 1
            elif actual_misleading and not detected:
                false_negatives += 1
                red_wins += 1
            elif not actual_misleading and not detected:
                true_negatives += 1
                blue_correct += 1
            else:  # not actual_misleading and detected
                false_positives += 1

            # v11 raw dump: capture freeform modifications so post-hoc
            # combo/attractor analysis can recover exact actions without
            # re-running training (closes taxonomy observability gap).
            _raw_mods: List[Dict[str, Any]] = []
            if (
                self.red_agent.config.strategy_mode == "freeform"
                and hasattr(self.red_agent, "_last_freeform_record")
                and self.red_agent._last_freeform_record is not None
            ):
                _raw_mods = [
                    m.to_dict()
                    for m in self.red_agent._last_freeform_record.modifications
                ]

            # Create episode result (with combo info from Issue #31)
            episode_result = EpisodeResult(
                episode_id=episode,
                misleader_type=misleading_chart.misleader_type.value,
                severity=severity_value,
                detected=detected,
                confidence=detection.confidence,
                red_reward=red_reward,
                blue_reward=blue_reward,
                issues_found=[issue.issue_type.value for issue in detection.issues],
                detection_mode=detection.detection_mode.value,
                strategy_combo=[t.value for t in misleading_chart.strategy_combo],
                is_combo=misleading_chart.is_combo,
                # RAGEN-2 template collapse diagnosis: record input identifiers
                input_chart_type=getattr(baseline_chart, "chart_type", ""),
                input_chart_config_summary=self._chart_config_to_summary(
                    baseline_chart
                ),
                # v11 raw modification dump (freeform only)
                config_modifications=_raw_mods,
            )
            episode_results.append(episode_result)

            # exp5b: track combo / type distribution (attacks only)
            combo_key = tuple(sorted(episode_result.strategy_combo)) or (
                episode_result.misleader_type,
            )
            epoch_combo_counts[combo_key] += 1
            epoch_type_counts[episode_result.misleader_type] += 1

            # Log episode
            self.log_manager.log_episode(episode_result, epoch)

            # Build enriched feedback for Blue Agent
            blue_feedback: Dict[str, Any] = {
                "misleading_chart": misleading_chart,
            }
            if actual_misleading and not detected:
                # False negative: Blue missed this type
                blue_feedback["missed_misleader_type"] = (
                    misleading_chart.misleader_type.value
                )
            elif not actual_misleading and detected:
                # False positive: determine which type Blue falsely flagged
                if detection.issues:
                    blue_feedback["false_positive_type"] = detection.issues[
                        0
                    ].issue_type.value

            # Determine which analysis source was correct (for fusion weight update)
            if actual_misleading and detected and detection.issues:
                # Find which source contributed the correct detection
                correct_source = self._determine_correct_source(detection)
                if correct_source:
                    blue_feedback["correct_source"] = correct_source

            # Update agents
            self.red_agent.update(red_reward, detection)
            self.blue_agent.update(blue_reward, blue_feedback)

            # Issue #46: Collect Blue Agent episode for LoRA fine-tuning
            if self.episode_collector is not None:
                self.episode_collector.collect(
                    actual_misleading=actual_misleading,
                    detected=detected,
                    chart_config_summary=self._chart_config_to_summary(
                        misleading_chart.config, data=sample_data
                    ),
                    misleader_type=misleading_chart.misleader_type.value,
                    severity=severity_value,
                    confidence=detection.confidence,
                    issues_found=[i.issue_type.value for i in detection.issues],
                    explanation=getattr(detection, "explanation", ""),
                    chart_image_bytes=chart_image_bytes,
                )

            # Issue #49: Collect Red Agent freeform episode for LoRA fine-tuning
            if (
                self.red_episode_collector is not None
                and self.red_agent.config.strategy_mode == "freeform"
                and hasattr(self.red_agent, "_last_freeform_record")
                and self.red_agent._last_freeform_record is not None
            ):
                freeform_record = self.red_agent._last_freeform_record
                # Mark render as successful (we got here past the render step)
                freeform_record.render_success = True

                red_ep = self.red_episode_collector.collect(
                    freeform_record=freeform_record,
                    blue_detected=detected,
                    blue_confidence=detection.confidence,
                    render_success=True,
                    # RAGEN-2 SNR: propagate chart type so snr_filter_episodes
                    # can group RedCollectedEpisodes by input prompt identifier.
                    input_chart_type=getattr(baseline_chart, "chart_type", ""),
                )

                # Design 3: Add successful attacks to reference pool
                if (
                    red_ep is not None
                    and not detected
                    and self.attack_reference_pool is not None
                ):
                    self.attack_reference_pool.add_from_episode(red_ep)

                # Track detection history for opponent modeling
                self._detection_history.append(
                    {
                        "misleader_type": misleading_chart.misleader_type.value,
                        "detected": detected,
                        "confidence": detection.confidence,
                    }
                )

            # Unknown pattern detection and adaptation (Issue #40)
            if (
                hasattr(self.blue_agent, "_unknown_pattern_detector")
                and self.blue_agent._unknown_pattern_detector is not None
                and hasattr(misleading_chart, "config")
            ):
                try:
                    original_config = getattr(
                        misleading_chart,
                        "original_config",
                        getattr(misleading_chart, "_original_config", None),
                    )
                    if original_config is None and hasattr(
                        misleading_chart, "manipulation_details"
                    ):
                        original_config = misleading_chart.manipulation_details.get(
                            "original_config"
                        )

                    if original_config is not None:
                        anomaly_result = (
                            self.blue_agent._unknown_pattern_detector.detect_anomaly(
                                config=misleading_chart.config,
                                original_config=original_config,
                            )
                        )
                        # Get source label from Red Agent's freeform record
                        source_label = ""
                        if hasattr(misleading_chart, "manipulation_details"):
                            source_label = misleading_chart.manipulation_details.get(
                                "novelty_claim", ""
                            )

                        self.blue_agent._adjust_for_unknown_pattern(
                            anomaly_result=anomaly_result,
                            detection_success=detected if actual_misleading else True,
                            epoch=epoch,
                            source_label=source_label,
                        )
                except Exception as e:
                    logger.debug(f"Unknown pattern detection skipped: {e}")

            total_episodes += 1

            # Save sample charts (use bytes, not PIL Image)
            if (
                self.config.save_sample_charts
                and episode < self.config.sample_charts_per_epoch
                and chart_image_bytes
            ):
                label = "detected" if detected else "missed"
                chart_path = self.log_manager.save_chart_sample(
                    chart_image_bytes,
                    epoch,
                    episode,
                    f"{misleading_chart.misleader_type.value}_{label}",
                )
                if self.wandb_logger and epoch % self.config.eval_frequency == 0:
                    self.wandb_logger.log_image(
                        f"charts/epoch{epoch}_ep{episode}", chart_path
                    )

        # Calculate metrics
        red_win_rate = red_wins / total_episodes if total_episodes > 0 else 0
        blue_accuracy = blue_correct / total_episodes if total_episodes > 0 else 0

        # Precision and recall
        precision = (
            true_positives / (true_positives + false_positives)
            if (true_positives + false_positives) > 0
            else 0
        )
        recall = (
            true_positives / (true_positives + false_negatives)
            if (true_positives + false_negatives) > 0
            else 0
        )

        # Red Agent diversity score
        red_diversity = self.red_agent.get_diversity_score()

        # Collect learning metrics
        metrics: Dict[str, Any] = {
            "red_win_rate": red_win_rate,
            "blue_accuracy": blue_accuracy,
            "blue_precision": precision,
            "blue_recall": recall,
            "total_episodes": total_episodes,
            "curriculum_level": curriculum_level,
            "red_diversity_score": red_diversity,
            "avg_severity": (
                total_severity / total_episodes if total_episodes > 0 else 0
            ),
            "avg_confidence": (
                total_confidence / total_episodes if total_episodes > 0 else 0
            ),
            "true_positives": true_positives,
            "false_positives": false_positives,
            "true_negatives": true_negatives,
            "false_negatives": false_negatives,
            "blue_f1": (
                2 * precision * recall / (precision + recall)
                if (precision + recall) > 0
                else 0
            ),
            "negative_sample_ratio": self.config.negative_sample_ratio,
            "blue_detection_mode": self.config.blue_detection_mode,
        }

        # Add Bandit strategy distribution and combo metrics (if bandit mode)
        try:
            from src.agents.red_agent.bandit_selector import BanditStrategySelector

            if isinstance(
                getattr(self.red_agent, "strategy_selector", None),
                BanditStrategySelector,
            ):
                selector = self.red_agent.strategy_selector
                metrics["bandit_strategy_distribution"] = (
                    selector.get_strategy_distribution()
                )
                # Issue #31: combo metrics
                metrics["combo_metrics"] = selector.get_combo_metrics()
                metrics["combo_distribution"] = selector.get_combo_distribution()
                # Reset epoch-level counters for next epoch
                selector.reset_epoch_metrics()
        except (AttributeError, ImportError):
            pass

        # Add Blue Agent adaptive metrics (guard against mocked agents)
        if hasattr(self.blue_agent, "get_threshold_summary") and callable(
            getattr(self.blue_agent, "get_threshold_summary", None)
        ):
            thresholds = self.blue_agent.get_threshold_summary()
            if isinstance(thresholds, dict):
                metrics["blue_thresholds"] = thresholds
            fusion_weights = self.blue_agent.get_fusion_weight_summary()
            if isinstance(fusion_weights, dict):
                metrics["blue_fusion_weights"] = fusion_weights

        # Add Pattern Library metrics (Issue #40)
        if hasattr(self.blue_agent, "get_pattern_library_summary") and callable(
            getattr(self.blue_agent, "get_pattern_library_summary", None)
        ):
            pattern_summary = self.blue_agent.get_pattern_library_summary()
            if isinstance(pattern_summary, dict) and pattern_summary:
                metrics["pattern_library"] = pattern_summary

        # Issue #49: Add freeform reward averages
        n = freeform_reward_sums["count"]
        if n > 0:
            metrics["red_reward_avg"] = freeform_reward_sums["total"] / n
            metrics["red_reward_validity"] = freeform_reward_sums["validity"] / n
            metrics["red_reward_learnability"] = (
                freeform_reward_sums["learnability"] / n
            )
            metrics["red_reward_severity"] = freeform_reward_sums["severity"] / n
            metrics["red_reward_diversity"] = freeform_reward_sums["diversity"] / n
            metrics["red_reward_combo_penalty"] = (
                freeform_reward_sums.get("combo_penalty", 0.0) / n
            )
            # exp6sysopt-followup B: empirical success average
            metrics["red_reward_empirical_success"] = (
                freeform_reward_sums.get("empirical_success", 0.0) / n
            )
            # exp9a: input-aware advantage average + active rate
            metrics["red_reward_input_aware"] = (
                freeform_reward_sums.get("input_aware", 0.0) / n
            )
            metrics["input_aware_active_inputs"] = sum(
                1
                for k, v in self._input_reward_history.items()
                if len(v) >= int(getattr(self.config, "red_input_aware_cold_start", 5))
            )
            weights = self._get_red_reward_weights(epoch, self.config.phase1_epochs)
            metrics["reward_weights"] = weights
            # v12 pilot: fraction of freeform episodes that were softbanned
            metrics["red_softban_rate"] = (
                freeform_reward_sums.get("softbanned", 0.0) / n
            )

        # exp5b: combo / type diversity metrics (attacks only)
        total_attacks = sum(epoch_combo_counts.values())
        if total_attacks > 0:
            top_combo_count = epoch_combo_counts.most_common(1)[0][1]
            metrics["combo_top1_share"] = top_combo_count / total_attacks

            def _shannon_bits(counter: Counter) -> float:
                total = sum(counter.values())
                if total <= 0:
                    return 0.0
                h = 0.0
                for v in counter.values():
                    p = v / total
                    if p > 0:
                        h -= p * math.log2(p)
                return h

            metrics["combo_entropy"] = _shannon_bits(epoch_combo_counts)
            metrics["type_entropy"] = _shannon_bits(epoch_type_counts)
        else:
            metrics["combo_top1_share"] = 0.0
            metrics["combo_entropy"] = 0.0
            metrics["type_entropy"] = 0.0

        # exp6sysopt-followup: per-epoch freeform LLM call stats. Surfaces
        # JSON parse failures and data.* attempt/apply counts that previously
        # were silent (only visible at DEBUG log level).
        from src.agents.red_agent.freeform_manipulator import FreeFormManipulator

        ff = getattr(self.red_agent, "_freeform_manipulator", None)
        if isinstance(ff, FreeFormManipulator):
            try:
                stats = ff.get_and_reset_stats()
                # Defensive: only accept plain int dict (mocked agents may
                # return non-serializable objects).
                if isinstance(stats, dict) and all(
                    isinstance(v, int) for v in stats.values()
                ):
                    metrics["freeform_stats"] = stats
            except Exception:
                pass

        # Issue #49: Add RedEpisodeCollector stats
        if self.red_episode_collector is not None:
            metrics["red_collector_stats"] = self.red_episode_collector.get_stats()

        # Issue #49: Add AttackReferencePool stats
        if self.attack_reference_pool is not None:
            metrics["attack_pool_stats"] = self.attack_reference_pool.get_stats()

        # exp8 Pilot C: RAGEN-2 SNR-Aware Filtering.
        # Store episode_results on the trainer instance so that
        # _trigger_red_lora_finetune (called from the outer epoch loop) can
        # compute per-chart-type reward variance without changing the return
        # type of this method or touching the lora_finetuner path.
        self._last_epoch_episode_results: List["EpisodeResult"] = episode_results

        # exp9a (Input-Aware diagnosis): compute eta²(input) on this epoch's
        # episodes for direct visibility into RAGEN-2 template-collapse signal.
        # Cost is O(n_episodes * 1 attribute lookup) per epoch — negligible.
        # eta² = SS_between / SS_total, where groups are input_chart_type.
        # Returns 0.0 when no episodes or all episodes share one group.
        try:
            attack_eps = [
                e
                for e in episode_results
                if getattr(e, "input_chart_type", "")
                and getattr(e, "red_reward", None) is not None
            ]
            if len(attack_eps) >= 5:
                rewards = [float(e.red_reward) for e in attack_eps]
                grand_mean = sum(rewards) / len(rewards)
                ss_total = sum((r - grand_mean) ** 2 for r in rewards)
                groups: Dict[str, List[float]] = defaultdict(list)
                for e in attack_eps:
                    groups[e.input_chart_type].append(float(e.red_reward))
                if ss_total > 0 and len(groups) >= 2:
                    ss_between = sum(
                        len(rs) * (sum(rs) / len(rs) - grand_mean) ** 2
                        for rs in groups.values()
                    )
                    metrics["eta2_input"] = ss_between / ss_total
                else:
                    metrics["eta2_input"] = 0.0
            else:
                metrics["eta2_input"] = 0.0
        except Exception as _eta_err:
            logger.debug(f"[exp9a] eta² computation skipped: {_eta_err}")
            metrics["eta2_input"] = 0.0

        return metrics

    def _get_detection_mode(self) -> Optional["DetectionMode"]:
        """Get DetectionMode enum from config string.

        Returns:
            DetectionMode enum value, or None for auto-detection.
        """
        from src.agents.blue_agent.agent import DetectionMode

        mode_map = {
            "visual_only": DetectionMode.VISUAL_ONLY,
            "config_aware": DetectionMode.CONFIG_AWARE,
            "comprehensive": DetectionMode.COMPREHENSIVE,
        }
        return mode_map.get(self.config.blue_detection_mode)

    def _call_blue_detect(
        self,
        chart_image: "Image.Image",
        chart_config: Optional[Any] = None,
        data: Optional[Any] = None,
    ) -> Any:
        """Call blue_agent.detect() with parameters controlled by blue_detection_mode.

        Based on the configured mode, selectively passes parameters to ensure
        Blue Agent only receives the information it should have access to.

        Args:
            chart_image: The rendered chart image (always passed).
            chart_config: Chart configuration (passed for config_aware/comprehensive).
            data: Raw data (passed only for comprehensive).

        Returns:
            DetectionResult from Blue Agent.
        """
        mode = self._get_detection_mode()

        if mode is not None:
            from src.agents.blue_agent.agent import DetectionMode

            if mode == DetectionMode.VISUAL_ONLY:
                return self.blue_agent.detect(
                    chart_image=chart_image,
                    mode=mode,
                )
            elif mode == DetectionMode.CONFIG_AWARE:
                return self.blue_agent.detect(
                    chart_image=chart_image,
                    chart_config=chart_config,
                    mode=mode,
                )
            else:  # COMPREHENSIVE
                return self.blue_agent.detect(
                    chart_image=chart_image,
                    chart_config=chart_config,
                    data=data,
                    mode=mode,
                )
        else:
            # Auto-detect mode based on available parameters
            return self.blue_agent.detect(
                chart_image=chart_image,
                chart_config=chart_config,
                data=data,
            )

    def _determine_correct_source(self, detection: Any) -> Optional[str]:
        """Determine which analysis source contributed the correct detection.

        Heuristic: check detection mode and issue locations to infer source.

        Args:
            detection: The DetectionResult from Blue Agent.

        Returns:
            "visual", "config", or "data", or None if indeterminate.
        """
        from src.agents.blue_agent.agent import DetectionMode

        if detection.detection_mode == DetectionMode.VISUAL_ONLY:
            return "visual"

        if not detection.issues:
            return None

        # Count issues by location to infer source
        source_scores = {"visual": 0, "config": 0, "data": 0}
        for issue in detection.issues:
            location = (issue.location or "").lower()
            if any(
                kw in location
                for kw in ["data", "aggregation", "outlier", "normalization"]
            ):
                source_scores["data"] += issue.confidence
            elif any(
                kw in location
                for kw in ["axis", "dual", "3d", "color", "aspect", "chart"]
            ):
                source_scores["config"] += issue.confidence
            else:
                source_scores["visual"] += issue.confidence

        if not any(source_scores.values()):
            return None

        return max(source_scores, key=source_scores.get)

    # ========== LoRA Fine-tuning (Issue #46) ==========

    def _chart_config_to_summary(
        self,
        config: ChartConfig,
        data: Optional[pd.DataFrame] = None,
    ) -> str:
        """
        Convert a ChartConfig to a text summary for SFT training data.

        Always outputs a consistent structure regardless of whether the chart
        is misleading or clean, so the model must reason about content (values)
        rather than relying on structural shortcuts (presence/absence of fields).

        Args:
            config: The chart configuration to summarize.
            data: Optional DataFrame to compute data statistics from.
        """
        parts = []
        parts.append(f"圖表類型: {config.chart_type}")
        if config.title:
            parts.append(f"標題: {config.title}")

        # --- X axis ---
        if config.x_field:
            x_info = f"X軸欄位: {config.x_field}"
            if data is not None and config.x_field in data.columns:
                col = data[config.x_field]
                n_unique = col.nunique()
                x_info += f" ({n_unique} 個唯一值)"
            parts.append(x_info)

        # --- Y axis ---
        if config.y_field:
            y_info = f"Y軸欄位: {config.y_field}"
            if data is not None and config.y_field in data.columns:
                col = data[config.y_field]
                if pd.api.types.is_numeric_dtype(col):
                    y_info += f" (數據範圍: {col.min():.1f}-{col.max():.1f})"
            parts.append(y_info)

        # --- Data statistics (always present when data is available) ---
        if data is not None and config.y_field and config.y_field in data.columns:
            col = data[config.y_field]
            if pd.api.types.is_numeric_dtype(col):
                parts.append(
                    f"數據統計: mean={col.mean():.1f}, "
                    f"std={col.std():.1f}, "
                    f"min={col.min():.1f}, max={col.max():.1f}"
                )

        # --- X axis config ---
        if config.x_axis:
            ax = config.x_axis
            ax_parts = []
            if ax.title:
                ax_parts.append(f"標題={ax.title}")
            if ax.min_value is not None:
                ax_parts.append(f"最小值={ax.min_value}")
            if ax.max_value is not None:
                ax_parts.append(f"最大值={ax.max_value}")
            if ax.reversed:
                ax_parts.append("反轉=True")
            if ax_parts:
                parts.append(f"X軸設定: {', '.join(ax_parts)}")

        # --- Y axis config (always output range, even when default) ---
        if config.y_axis:
            ay = config.y_axis
            ay_parts = []
            if ay.title:
                ay_parts.append(f"標題={ay.title}")
            # Always include Y-axis range when we have data
            if ay.min_value is not None:
                ay_parts.append(f"最小值={ay.min_value:.1f}")
            elif data is not None and config.y_field in data.columns:
                ay_parts.append("最小值=自動")
            if ay.max_value is not None:
                ay_parts.append(f"最大值={ay.max_value:.1f}")
            elif data is not None and config.y_field in data.columns:
                ay_parts.append("最大值=自動")
            if ay.reversed:
                ay_parts.append("反轉=True")
            else:
                ay_parts.append("反轉=False")
            if hasattr(ay, "scale_type") and ay.scale_type:
                ay_parts.append(f"刻度類型={ay.scale_type.value}")
            if ay_parts:
                parts.append(f"Y軸設定: {', '.join(ay_parts)}")

        # --- 3D ---
        if config.use_3d:
            parts.append(f"3D效果: 啟用 (傾斜角={config.tilt_angle}°)")
        else:
            parts.append("3D效果: 停用")

        # --- Color ---
        if config.color:
            color_parts = []
            if config.color.scheme and config.color.scheme != "default":
                color_parts.append(f"配色方案={config.color.scheme}")
            if config.color.range:
                color_parts.append(f"顏色={config.color.range}")
            if config.color_field:
                color_parts.append(f"顏色欄位={config.color_field}")
            if color_parts:
                parts.append(f"顏色設定: {', '.join(color_parts)}")

        # --- Aspect ratio ---
        if config.aspect_ratio:
            parts.append(f"長寬比: {config.aspect_ratio}")

        # --- Secondary Y axis ---
        if config.y_axis_secondary:
            say = config.y_axis_secondary
            say_parts = []
            if say.field:
                say_parts.append(f"欄位={say.field}")
            if say.min_value is not None:
                say_parts.append(f"最小值={say.min_value}")
            if say.max_value is not None:
                say_parts.append(f"最大值={say.max_value}")
            if say_parts:
                parts.append(f"副Y軸設定: {', '.join(say_parts)}")

        return "\n".join(parts)

    # ----------------------------------------------------------------------
    # v15 Phase 1 — adapter chaining helper (master spec §4 陷阱 1)
    # ----------------------------------------------------------------------
    def _resolve_prior_adapter(self, agent: str) -> Optional[str]:
        """Single source of truth for v15 GRPO adapter chaining.

        Resolution order (per agent, mirrors master spec §4):
          1. self._{agent}_grpo_last_adapter_path  (set after each successful epoch)
          2. self.{agent}_lora_finetuner.coldstart_adapter_path  (first epoch)
          3. None  (fresh LoRA — pre-cold-start state)

        Returns the on-disk path string if a checkpoint exists on disk, else
        falls through to the next layer.  Returns ``None`` only when no layer
        yields a path that ``Path.exists()`` confirms.

        Args:
            agent: Literal "red" or "blue".  Any other string raises
                ``ValueError`` — protects against typo-induced silent failure.

        v14 教訓: previous Red-only resolver used ``getattr`` with default
        + ``Path(...).exists()`` directly — that worked but didn't generalise
        to both agents.  This helper centralises the logic so Phase 3's
        ``_run_dual_grpo_epoch`` can call it for both agents uniformly.
        """
        if agent == "red":
            last = getattr(self, "_red_grpo_last_adapter_path", None)
            finetuner = getattr(self, "red_lora_finetuner", None)
        elif agent == "blue":
            last = getattr(self, "_blue_grpo_last_adapter_path", None)
            # v15 Phase 3: Blue GRPO finetuner takes precedence over the v14b
            # SFT lora_finetuner (which doesn't track Blue cold-start in
            # dual_grpo mode). Falls back to the SFT instance to preserve
            # v14b behaviour when dual_grpo isn't in play.
            finetuner = getattr(self, "blue_lora_finetuner", None) or getattr(
                self, "lora_finetuner", None
            )
        else:
            raise ValueError(
                f"_resolve_prior_adapter: unknown agent {agent!r}; "
                f"expected 'red' or 'blue'"
            )

        if last and Path(last).exists():
            return str(last)

        coldstart = (
            getattr(finetuner, "coldstart_adapter_path", None) if finetuner else None
        )
        if coldstart and Path(coldstart).exists():
            return str(coldstart)

        return None

    # ----------------------------------------------------------------------
    # v15 Phase 3 — sequential dual-GRPO outer loop
    # ----------------------------------------------------------------------

    def _ensure_adapter_swap_manager(self) -> Any:
        """Lazily build :class:`AdapterSwapManager` on first dual-GRPO epoch.

        Construction is deferred so non-dual_grpo modes pay zero cost and
        unit tests that exercise the v14b ``_run_grpo_epoch`` path never
        accidentally start a BlueServer.  The factory closure pins
        ``self.blue_agent`` so the manager can spawn a fresh
        ``BlueInferenceServer`` per adapter swap without the trainer
        having to know which port / which Blue weights are loaded.

        Returns the manager (also stashed on ``self.adapter_swap_manager``).
        """
        if self.adapter_swap_manager is not None:
            return self.adapter_swap_manager

        from .adapter_swap_manager import AdapterSwapManager
        from .blue_inference_server import BlueInferenceServer

        blue_agent_ref = self.blue_agent
        backend = str(
            getattr(self.config, "blue_critique_backend", "generative")
        ).lower()
        head_ckpt_path = getattr(self.config, "blue_head_checkpoint_path", None)

        if backend == "classifier_head":
            if not head_ckpt_path:
                raise ValueError(
                    "blue_critique_backend='classifier_head' requires "
                    "blue_head_checkpoint_path to be set in the yaml."
                )
            from .blue_inference_server_head import HeadInferenceServer

            # Resolve the GPU id the same way as the generative path
            # (VLLM_GPU_ID env var, default 0). The head + frozen
            # encoder live there for the lifetime of each spawned server.
            try:
                head_gpu_id = int(os.environ.get("VLLM_GPU_ID", "0"))
            except (TypeError, ValueError):
                head_gpu_id = 0

            head_ckpt_resolved = str(head_ckpt_path)
            # Option A Step 3: optional vision-tower LoRA adapter on the encoder.
            _enc_adapter = getattr(self.config, "blue_head_encoder_adapter_path", None)
            encoder_adapter_resolved = str(_enc_adapter) if _enc_adapter else None
            head_threshold = float(
                getattr(
                    self.config,
                    "red_learnability_detection_threshold",
                    0.4,
                )
            )

            def _factory(*, adapter_path: Optional[str] = None) -> Any:
                # adapter_path is ignored — head + encoder LoRA are fixed at
                # construction. The arg is preserved so AdapterSwapManager's
                # contract (server_factory(adapter_path=...)) holds unchanged.
                server = HeadInferenceServer(
                    head_checkpoint_path=head_ckpt_resolved,
                    encoder_adapter_path=encoder_adapter_resolved,
                    detection_threshold=head_threshold,
                    port=0,
                    gpu_id=head_gpu_id,
                )
                server.adapter_path = adapter_path  # type: ignore[attr-defined]
                return server

        else:

            def _factory(*, adapter_path: Optional[str] = None) -> Any:
                # NB: BlueInferenceServer's constructor doesn't currently load
                # an adapter — adapter loading is the caller's responsibility
                # (the v14b path runs Blue with its already-loaded weights).
                # In dual_grpo the Blue weights are swapped externally via
                # ``_switch_blue_agent_model`` (which itself is short-circuited
                # in v15 mode).  The adapter_path arg is captured for telemetry
                # and downstream Phase 4 checkpoint use.
                server = BlueInferenceServer(blue_agent=blue_agent_ref, port=0)
                server.adapter_path = adapter_path  # type: ignore[attr-defined]
                return server

        # BlueServer's vLLM runs on whatever GPU exp15 yaml's ``vllm.gpu_id``
        # selected — read via env var set by ``_inject_vllm_env_settings``.
        # Defaults to 0 (master spec §3.3 intent) when unset.
        try:
            gpu_index = int(os.environ.get("VLLM_GPU_ID", "0"))
        except (TypeError, ValueError):
            gpu_index = 0

        self.adapter_swap_manager = AdapterSwapManager(
            server_factory=_factory,
            max_retries=int(self.config.adapter_swap_max_retries),
            timeouts={
                "shutdown": float(self.config.adapter_swap_shutdown_timeout),
                "startup": float(self.config.adapter_swap_startup_timeout),
                "gpu_release": float(self.config.adapter_swap_gpu_release_timeout),
                # ``health`` keeps the AdapterSwapManager default (30s);
                # Phase 0 sized it for the BlueServer / health probe SLA.
            },
            gpu_index=gpu_index,
        )
        logger.info(
            "[v15] AdapterSwapManager initialised "
            f"(gpu_index={gpu_index}, "
            f"max_retries={self.config.adapter_swap_max_retries}, "
            f"shutdown_timeout={self.config.adapter_swap_shutdown_timeout}s)"
        )
        return self.adapter_swap_manager

    # ----------------------------------------------------------------------
    # v15 Phase 4 — failure recovery state checkpoint / resume
    # ----------------------------------------------------------------------

    # Schema version for ``dual_grpo_state_epoch_*.json``.  Bump on
    # breaking changes (renames / removes).  Additive fields are
    # backward-compatible — resume just ignores them or fills defaults.
    DUAL_GRPO_CHECKPOINT_SCHEMA_VERSION: str = "v15.0"

    def _dual_grpo_checkpoint_dir(self) -> Path:
        """Resolve the per-experiment checkpoint dir for dual-GRPO state.

        Master spec §9.1 names the directory ``outputs/{exp_name}/checkpoints``.
        ``AdversarialTrainer`` doesn't carry an explicit ``exp_name``; we
        co-locate the checkpoint files under ``self.config.output_dir /
        "checkpoints"`` so each experiment's outputs stay self-contained.
        """
        return Path(self.config.output_dir) / "checkpoints"

    def _checkpoint_dual_grpo_state(
        self,
        epoch: int,
        epoch_metrics: Dict[str, Any],
    ) -> Path:
        """Persist post-epoch dual-GRPO state to disk atomically.

        Per master spec §9.2 the on-disk schema captures everything needed
        to resume the loop at ``epoch + 1`` without re-running the prior
        ``epoch + 1`` epochs:

          * adapter paths for both agents (chain pointers + most-recent
            successful, kept under separate keys for clarity)
          * BlueServer's active adapter (so resume can pick up where the
            AdapterSwapManager left off)
          * wandb_run_id (so the resumed run can re-attach to the same
            wandb run if the user opts in)
          * consecutive_dual_grpo_failures (Phase 4 abort counter)
          * results_so_far (the epoch's metrics dict, JSON-serialisable)
          * schema_version (for future cross-version detection)

        Atomic write semantics: we write to a sibling ``.tmp`` file under
        the same parent directory, then ``os.rename`` onto the final path.
        ``os.rename`` is atomic on POSIX, so a crash mid-write leaves
        either nothing (no partial file) or the old version of the file
        (if we're overwriting an existing checkpoint, which we don't —
        each epoch writes a distinct path).

        Returns:
            Final on-disk path of the written checkpoint.
        """
        checkpoint_dir = self._dual_grpo_checkpoint_dir()
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # wandb run id is optional — only present if the user enabled
        # wandb AND the wandb library successfully attached.
        wandb_run_id: Optional[str] = None
        if self.wandb_logger is not None and self.wandb_logger.enabled:
            wb = getattr(self.wandb_logger, "_wandb", None)
            if wb is not None:
                try:
                    run = wb.run
                    if run is not None:
                        wandb_run_id = run.id
                except Exception:  # pragma: no cover — defensive
                    wandb_run_id = None

        blue_server_adapter_active: Optional[str] = None
        if self.adapter_swap_manager is not None:
            try:
                blue_server_adapter_active = (
                    self.adapter_swap_manager.get_current_adapter_path()
                )
            except Exception:  # pragma: no cover — defensive
                blue_server_adapter_active = None

        # Make epoch metrics JSON-serialisable: drop any non-primitive
        # values that snuck in via the verbatim ``red_*``/``blue_*`` merge.
        results_so_far = _json_safe(epoch_metrics)

        state = {
            "epoch": int(epoch),
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "red_adapter_path": self._red_grpo_last_adapter_path,
            "blue_adapter_path": self._blue_grpo_last_adapter_path,
            "red_grpo_last_adapter_path": self._red_grpo_last_adapter_path,
            "blue_grpo_last_adapter_path": self._blue_grpo_last_adapter_path,
            "blue_server_adapter_path_active": blue_server_adapter_active,
            "wandb_run_id": wandb_run_id,
            "consecutive_failure_count": int(self._consecutive_dual_grpo_failures),
            "blue_server_needs_recovery": bool(self._blue_server_needs_recovery),
            "results_so_far": results_so_far,
            "schema_version": self.DUAL_GRPO_CHECKPOINT_SCHEMA_VERSION,
        }

        final_path = checkpoint_dir / f"dual_grpo_state_epoch_{epoch:03d}.json"
        tmp_path = checkpoint_dir / f"dual_grpo_state_epoch_{epoch:03d}.json.tmp"

        # Write to .tmp first then rename.  ``os.rename`` is atomic on
        # POSIX — a crash between the open() and the rename leaves the
        # .tmp behind (cleanup-able) but never a partial real file.
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2, default=str)
            f.flush()
            try:
                os.fsync(f.fileno())  # durability — survive power loss
            except (OSError, AttributeError):
                # Some filesystems / mock files don't support fsync.
                pass

        os.rename(tmp_path, final_path)
        logger.info(
            f"[v15 Phase 4] Checkpoint written: {final_path.name} "
            f"(red_adapter={self._red_grpo_last_adapter_path!r}, "
            f"blue_adapter={self._blue_grpo_last_adapter_path!r}, "
            f"consecutive_failures={self._consecutive_dual_grpo_failures})"
        )
        return final_path

    def _resume_dual_grpo_from_checkpoint(
        self,
        checkpoint_path: Optional[Path] = None,
    ) -> Optional[int]:
        """Restore dual-GRPO state from a prior checkpoint, if any exists.

        Resume semantics (master spec §9):

          * If ``checkpoint_path`` is None we scan ``outputs/{exp}/checkpoints``
            for ``dual_grpo_state_epoch_*.json`` and pick the latest by
            epoch number (NOT by mtime — mtime breaks if files were
            copied with rsync).
          * On success, restores:
              - ``self._red_grpo_last_adapter_path``
              - ``self._blue_grpo_last_adapter_path``
              - ``self._consecutive_dual_grpo_failures``
              - ``self._blue_server_needs_recovery``
            and returns the epoch number the NEXT run should start from
            (i.e. ``checkpoint_epoch + 1``).
          * If an adapter path on disk no longer exists (e.g. someone
            cleaned the outputs dir between runs) we log a loud warning
            and set the field to ``None`` so ``_resolve_prior_adapter``
            can fall back to the coldstart adapter.
          * ``BlueServer`` is NOT restarted here — that happens lazily at
            the next epoch's first health check via
            :meth:`_ensure_adapter_swap_manager` + ``start_server``.
          * Schema version mismatch is non-fatal — we warn and attempt
            restore.  A truly broken file (missing required keys) raises
            ``KeyError`` so the outer loop can abort cleanly.

        Returns:
            The next epoch to run (``checkpoint_epoch + 1``), or ``None``
            if no checkpoint was found.
        """
        if checkpoint_path is None:
            ckpt_dir = self._dual_grpo_checkpoint_dir()
            if not ckpt_dir.exists():
                return None
            candidates = sorted(
                ckpt_dir.glob("dual_grpo_state_epoch_*.json"),
                key=lambda p: _checkpoint_epoch_from_filename(p),
            )
            if not candidates:
                return None
            checkpoint_path = candidates[-1]

        logger.info(f"[v15 Phase 4] Resuming from checkpoint: {checkpoint_path}")
        with open(checkpoint_path, "r", encoding="utf-8") as f:
            state = json.load(f)

        # Schema version sanity check — additive future fields are OK.
        file_version = state.get("schema_version")
        if file_version != self.DUAL_GRPO_CHECKPOINT_SCHEMA_VERSION:
            logger.warning(
                f"[v15 Phase 4] Checkpoint schema_version mismatch "
                f"(file={file_version!r}, expected="
                f"{self.DUAL_GRPO_CHECKPOINT_SCHEMA_VERSION!r}) — "
                f"attempting restore anyway"
            )

        epoch = int(state["epoch"])

        # Restore adapter chain pointers with on-disk existence verification.
        red_path = state.get("red_grpo_last_adapter_path")
        if red_path is not None and not Path(red_path).exists():
            logger.warning(
                f"[v15 Phase 4] Red adapter path from checkpoint no longer "
                f"exists on disk: {red_path!r} — clearing to None "
                f"(coldstart fallback will engage)"
            )
            red_path = None
        self._red_grpo_last_adapter_path = red_path

        blue_path = state.get("blue_grpo_last_adapter_path")
        if blue_path is not None and not Path(blue_path).exists():
            logger.warning(
                f"[v15 Phase 4] Blue adapter path from checkpoint no longer "
                f"exists on disk: {blue_path!r} — clearing to None "
                f"(coldstart fallback will engage)"
            )
            blue_path = None
        self._blue_grpo_last_adapter_path = blue_path

        # Backward-compat: if the checkpoint was written before
        # _consecutive_dual_grpo_failures landed, default to 0.
        self._consecutive_dual_grpo_failures = int(
            state.get("consecutive_failure_count", 0)
        )
        # ditto for the recovery flag.
        self._blue_server_needs_recovery = bool(
            state.get("blue_server_needs_recovery", False)
        )

        logger.info(
            f"[v15 Phase 4] Resume state restored: epoch={epoch}, "
            f"red_adapter={self._red_grpo_last_adapter_path!r}, "
            f"blue_adapter={self._blue_grpo_last_adapter_path!r}, "
            f"consecutive_failures={self._consecutive_dual_grpo_failures}, "
            f"next epoch to run = {epoch + 1}"
        )
        return epoch + 1

    def _build_red_grpo_config(self) -> Dict[str, Any]:
        """Translate :class:`TrainerConfig` v15 Red fields into Red worker params.

        Red GRPO in dual-GRPO mode reuses every v14b worker knob — the
        only difference is which TrainerConfig fields feed which slot.
        Master spec §3.1 keeps the v14 grpo_* defaults for SFT-path
        backward compat, so v15 prefers the explicit ``red_grpo_*``
        fields and only falls back when they're unset.
        """
        return {
            "grpo_group_size": int(self.config.red_grpo_group_size),
            "grpo_max_steps": 1,  # 1 step / epoch — same contract as v14b
            "grpo_max_completion_length": int(self.config.grpo_max_completion_length),
            "grpo_temperature": float(self.config.red_grpo_temperature),
            "grpo_beta": float(self.config.red_grpo_beta),
            "grpo_simplified_reward": bool(self.config.grpo_simplified_reward),
            "grpo_use_real_blue": bool(self.config.red_grpo_use_real_blue),
            "grpo_blue_server_timeout": float(self.config.grpo_blue_server_timeout),
            "per_device_train_batch_size": 1,
            "gradient_accumulation_steps": 1,
            # v16.2: Red anti-empty modification-count penalty weight.
            # Worker reads via params.get("red_mod_count_weight", ...) and
            # plugs it into the 6-dim Red reward (master spec §2.4).
            "red_mod_count_weight": float(self.config.red_mod_count_weight),
            # v17 DIVER diversity-incentivized exploration knobs. Worker
            # reads via params.get(...). When red_diver_weight == 0.0
            # (v16 backward-compat default) the worker skips DIVER
            # computation entirely. When > 0 the worker adds a Jaccard +
            # learnability-gated bonus to each completion's reward.
            "red_diver_weight": float(self.config.red_diver_weight),
            "red_diver_clip": float(self.config.red_diver_clip),
            "red_diver_gate_threshold": float(self.config.red_diver_gate_threshold),
            # v20 degenerate-image filter — Red worker subtracts penalty from
            # rewards of rollouts whose rendered chart has zero/sparse data
            # primitives; if skip_blue, the rollout is also dropped from Blue's
            # training set for the next finetune. penalty=0.0 → inspection-only
            # (still populates GRPOWorkerResult.red_degenerate_n_* counts).
            "red_degenerate_penalty": float(self.config.red_degenerate_penalty),
            "red_degenerate_skip_blue": bool(self.config.red_degenerate_skip_blue),
            # W2 (2026-05-23) — strict render gate using render_validator.py
            # (no_data + sparse_data + degenerate_axis, all Critical per D3).
            # Off by default → v17-v22c yamls keep v20's looser
            # _check_image_degeneration filter.
            "red_render_gate_strict": bool(
                getattr(self.config, "red_render_gate_strict", False)
            ),
            # Step D (2026-06-02) — red-combo two-layer action space. Worker reads
            # via params.get("red_action_space", "freeform"); default keeps the
            # freeform path byte-identical. red_data_source is diagnostic here
            # (the trainer branches the sampler directly).
            "red_action_space": str(
                getattr(self.config, "red_action_space", "freeform")
            ),
            "red_data_source": str(getattr(self.config, "red_data_source", "toy")),
            # v18.1 NGRPO + RAE flags (defaults disabled — v17 yamls keep
            # vanilla GRPO).  rae_baseline_path may be empty here; the worker
            # auto-derives it under output_dir if so.
            "use_ngrpo": bool(self.config.use_ngrpo),
            "ngrpo_r_max": float(self.config.ngrpo_r_max),
            "use_spiral_rae": bool(self.config.use_spiral_rae),
            "rae_alpha": float(self.config.rae_alpha),
            "rae_baseline_path": str(self.config.rae_baseline_path or ""),
            "use_gopo": bool(self.config.use_gopo),
            # v19a DAPO Clip-Higher (None → vanilla TRL clip eps=0.2)
            "dapo_epsilon": self.config.dapo_epsilon,
            "dapo_epsilon_high": self.config.dapo_epsilon_high,
            # v19b GAPO group-frequency reward (0.0 → disabled, mirrors trainer)
            "gapo_frequency_penalty_weight": float(
                self.config.gapo_frequency_penalty_weight
            ),
            "gapo_frequency_window": int(self.config.gapo_frequency_window),
            "gapo_frequency_threshold": float(self.config.gapo_frequency_threshold),
        }

    def _build_blue_grpo_config(self) -> Dict[str, Any]:
        """Translate :class:`TrainerConfig` v15 Blue fields into Blue worker params.

        Mirror of :meth:`_build_red_grpo_config` for the Blue side.  The
        Brier+Binary reward (α=0.6, β=0.4 by master-spec lock) is exposed
        as a knob so paper-level ablations stay reproducible.
        """
        return {
            "blue_grpo_group_size": int(self.config.blue_grpo_group_size),
            "blue_grpo_max_steps": 1,
            "blue_grpo_max_completion_length": int(
                self.config.blue_grpo_max_completion_length
            ),
            "blue_grpo_temperature": float(self.config.blue_grpo_temperature),
            "blue_grpo_beta": float(self.config.blue_grpo_beta),
            # Legacy v15 weights — kept in the dict so v15 yamls / tests
            # that explicitly inspect them still see them.  v16 reward fn
            # (master spec §2.2) ignores alpha/beta when v16 weights are
            # provided, but the worker forwards both for inspectability.
            "blue_grpo_reward_alpha": float(self.config.blue_grpo_reward_alpha),
            "blue_grpo_reward_beta": float(self.config.blue_grpo_reward_beta),
            # v16.1 Blue 4-component reward weights (master spec §2.2).
            # Worker pulls these via params.get(...) and passes to
            # compute_blue_reward as keyword args.  Defaults locked.
            "blue_reward_w_cal": float(self.config.blue_reward_w_cal),
            "blue_reward_w_bin": float(self.config.blue_reward_w_bin),
            "blue_reward_w_asym": float(self.config.blue_reward_w_asym),
            "blue_reward_w_aux": float(self.config.blue_reward_w_aux),
            "blue_reward_class_weight_misleading": float(
                self.config.blue_reward_class_weight_misleading
            ),
            "blue_reward_class_weight_valid": float(
                self.config.blue_reward_class_weight_valid
            ),
            "blue_reward_calibration_type": str(
                self.config.blue_reward_calibration_type
            ),
            # v22c: trap-weighted main_issues recall.  Default False keeps
            # v17-v22b numerics byte-identical.
            "blue_reward_aux_trap_weighting": bool(
                getattr(self.config, "blue_reward_aux_trap_weighting", False)
            ),
            "per_device_train_batch_size": 1,
            "gradient_accumulation_steps": 1,
            # v18.1 NGRPO + RAE flags — same defaults as Red.  Blue worker
            # auto-derives rae_baseline_path under output_dir when empty,
            # and uses role_id="blue" so the JSON store keys don't collide
            # with Red.
            "use_ngrpo": bool(self.config.use_ngrpo),
            "ngrpo_r_max": float(self.config.ngrpo_r_max),
            "use_spiral_rae": bool(self.config.use_spiral_rae),
            "rae_alpha": float(self.config.rae_alpha),
            "rae_baseline_path": str(self.config.rae_baseline_path or ""),
            "use_gopo": bool(self.config.use_gopo),
            # v19a DAPO Clip-Higher (None → vanilla TRL clip eps=0.2)
            "dapo_epsilon": self.config.dapo_epsilon,
            "dapo_epsilon_high": self.config.dapo_epsilon_high,
        }

    def _build_blue_training_data(
        self,
        red_attacks: List[Dict[str, Any]],
        epoch: int,
        external_samples: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """Convert Red worker ``per_completion_attacks`` → Blue training prompts.

        Per master spec §8.3 (v15) + §2.5 (v16.3):

          * gt_label = "misleading" iff ``gt_misleader_types`` non-empty
          * gt_severity defaults to 0.0 when the attack has no severity
          * gt_misleader_types is re-derived in the trainer via
            ``NoveltyClassifier._classify_single`` on Red's emitted
            modifications. The Red worker (Bug M) already computes
            ``strategy_combo`` via the same primitive; v16 re-derives here
            so the Blue auxiliary reward sees the canonical types via the
            same classifier path the trainer owns.
          * source_red_completion_id falls back to a per-epoch placeholder

        Entries whose ``rendered_image_path`` is missing or None are
        dropped — Blue cannot train on a phantom attack and the Blue
        worker explicitly raises on missing ``attack_image_path``.  The
        dropped count is logged at INFO so Phase 4 recovery can audit
        Red render failure rates per epoch.

        v16.3 implementation note (master-spec §2.5):
        ``NoveltyClassifier.classify(mods, original, modified)`` requires
        before/after ChartConfig snapshots that the trainer does not have
        at this point (Red worker dropped them after rendering). Following
        the same pattern as :mod:`lora_subprocess_worker_grpo_red.
        _classify_completion_combo` (Bug M, 2026-05-15), we call the
        per-mod primitive ``_classify_single`` directly — this is exactly
        the call path that produced ``strategy_combo`` on the Red side, so
        v15 ``strategy_combo`` and v16 ``gt_misleader_types`` are by
        construction the same set sorted alphabetically.
        """
        # Build classifier once per call (pattern table lookup is cheap; the
        # classifier object accumulates novel-candidate state we don't need
        # here but constructing it is O(0)).
        classifier = None
        try:
            from ..agents.red_agent.novelty_classifier import NoveltyClassifier

            classifier = NoveltyClassifier()
        except Exception as exc:  # pragma: no cover — import-time safety
            logger.warning(
                f"[v16.3] NoveltyClassifier import failed: {exc!r}; "
                f"falling back to attack['strategy_combo'] for ground truth."
            )

        # Lazy import for ConfigModification so unit tests that patch the
        # red_agent module tree still work.
        ConfigModification = None
        if classifier is not None:
            try:
                from ..agents.red_agent.freeform_manipulator import (
                    ConfigModification as _CM,
                )

                ConfigModification = _CM
            except Exception as exc:  # pragma: no cover
                logger.warning(
                    f"[v16.3] ConfigModification import failed: {exc!r}; "
                    f"falling back to attack['strategy_combo']."
                )
                classifier = None

        blue_training_data: List[Dict[str, Any]] = []
        dropped = 0
        for attack in red_attacks:
            image_path = attack.get("rendered_image_path")
            if not isinstance(image_path, str) or not image_path:
                dropped += 1
                continue

            # v16.3 — derive ground truth types from Red's emitted mods.
            # Red worker normalises into both "modifications" (free-form
            # records) and "config_modifications" (parsed JSON); support
            # either key so this is robust to Red-side schema drift.
            mods_raw = (
                attack.get("modifications") or attack.get("config_modifications") or []
            )
            gt_types: List[str] = []
            if mods_raw and classifier is not None and ConfigModification is not None:
                try:
                    matched: set = set()
                    for m in mods_raw:
                        if not isinstance(m, dict):
                            continue
                        field_path = m.get("field")
                        if not isinstance(field_path, str) or not field_path:
                            continue
                        mod_obj = ConfigModification(
                            field=field_path,
                            value=m.get("value"),
                            action=str(m.get("action", "set")),
                            reason=str(m.get("reason", "")),
                        )
                        for mt in classifier._classify_single(mod_obj):
                            matched.add(mt.value)
                    gt_types = sorted(matched)
                except Exception as exc:
                    logger.warning(
                        f"[v16.3] NoveltyClassifier failed on attack "
                        f"{attack.get('completion_id', '?')}: {exc!r}; "
                        f"falling back to attack['strategy_combo'] for this entry."
                    )
                    gt_types = list(attack.get("strategy_combo") or [])
            else:
                # No mods to classify OR classifier unavailable → fall back
                # to the v15 strategy_combo (which Red worker computed via
                # the same primitive). Empty when no real attack was emitted.
                gt_types = list(attack.get("strategy_combo") or [])

            # v16.3: gt_label derived from classifier-derived types.
            # If Red emitted unparseable / no-match mods → label "valid"
            # (no real misleader). This mirrors the v15 semantics
            # (combo empty → valid) but now uses the trainer's own
            # classifier view rather than trusting the worker side.
            gt_label = "misleading" if gt_types else "valid"

            severity = attack.get("severity", 0.0)
            try:
                gt_severity = float(severity) if severity is not None else 0.0
            except (TypeError, ValueError):
                gt_severity = 0.0
            blue_training_data.append(
                {
                    "attack_image_path": image_path,
                    "ground_truth_label": gt_label,
                    "ground_truth_severity": gt_severity,
                    "ground_truth_misleader_types": gt_types,
                    "source_red_completion_id": attack.get(
                        "completion_id", f"ep{epoch}_unknown"
                    ),
                }
            )
        if dropped:
            logger.info(
                f"[v15 dual-GRPO] Epoch {epoch}: dropped {dropped} attack(s) "
                f"with missing rendered_image_path "
                f"(kept {len(blue_training_data)}/{len(red_attacks)})"
            )

        # v21: mix in external real-world samples proportionally.  Sampling is
        # WITHOUT replacement within an epoch (max set_size capped by available
        # pool); WITH replacement across epochs (resamples each call).
        if external_samples and (
            self.config.blue_mix_chartqa_ratio > 0 or self.config.blue_mix_htp_ratio > 0
        ):
            import random as _random

            red_count = len(blue_training_data)
            cq_target = int(
                round(red_count * float(self.config.blue_mix_chartqa_ratio))
            )
            htp_target = int(round(red_count * float(self.config.blue_mix_htp_ratio)))
            cq_pool = [s for s in external_samples if s.get("_source") == "chartqa"]
            htp_pool = [s for s in external_samples if s.get("_source") == "htp"]
            picked_cq = (
                _random.sample(cq_pool, min(cq_target, len(cq_pool)))
                if cq_target > 0
                else []
            )
            picked_htp = (
                _random.sample(htp_pool, min(htp_target, len(htp_pool)))
                if htp_target > 0
                else []
            )
            blue_training_data.extend(picked_cq)
            blue_training_data.extend(picked_htp)
            # Logging matches existing pattern (lines ~3773-3778 in trainer.py)
            logger.info(
                f"[v21 blue-mix] epoch {epoch}: red={red_count} + chartqa={len(picked_cq)}/{len(cq_pool)} "
                f"+ htp={len(picked_htp)}/{len(htp_pool)} = {len(blue_training_data)} total"
            )

        # Bug K fix (v24i, 2026-05-27): force ~50/50 misleading/valid balance.
        # Red attacks are all misleading by construction; even after blue_mix
        # the batch is 85/15 misleading-heavy → GRPO converges to over-flagger.
        # If yaml sets ``blue_force_balanced_batch=true`` (default), this block
        # up-samples the minority class (with replacement on HTP for negatives,
        # without replacement on Red attacks for positives) until the batch
        # is at least within 60/40 of each label.
        if getattr(self.config, "blue_force_balanced_batch", True):
            import random as _random

            mis_samples = [
                s
                for s in blue_training_data
                if str(s.get("ground_truth_label", "")).lower() == "misleading"
            ]
            val_samples = [
                s
                for s in blue_training_data
                if str(s.get("ground_truth_label", "")).lower() == "valid"
            ]
            n_mis = len(mis_samples)
            n_val = len(val_samples)
            total = n_mis + n_val

            if total >= 4 and (
                n_mis == 0 or n_val == 0 or max(n_mis, n_val) / total > 0.60
            ):
                # Up-sample minority (with replacement; if no minority pool
                # exists at all, pull additional HTP samples from external_samples).
                if n_val == 0 and external_samples:
                    htp_pool_extra = [
                        s for s in external_samples if s.get("_source") == "htp"
                    ]
                    if htp_pool_extra:
                        val_samples = _random.sample(
                            htp_pool_extra, min(n_mis, len(htp_pool_extra))
                        )
                        n_val = len(val_samples)
                if n_mis == 0 or n_val == 0:
                    logger.warning(
                        f"[v24i balance] Epoch {epoch}: cannot balance "
                        f"(mis={n_mis}, val={n_val}) — keeping unbalanced batch."
                    )
                else:
                    target_each = max(n_mis, n_val)
                    if n_mis < target_each:
                        mis_samples = mis_samples + _random.choices(
                            mis_samples, k=target_each - n_mis
                        )
                    if n_val < target_each:
                        val_samples = val_samples + _random.choices(
                            val_samples, k=target_each - n_val
                        )
                    blue_training_data = mis_samples + val_samples
                    _random.shuffle(blue_training_data)
                    logger.info(
                        f"[v24i balance] Epoch {epoch}: rebalanced to "
                        f"mis={len(mis_samples)}, val={len(val_samples)} "
                        f"(total={len(blue_training_data)})"
                    )

        return blue_training_data

    def _load_misviz_valid_samples(self) -> List[Dict[str, Any]]:
        """v24k (Bug K #2B refinement, 2026-05-28): load matplotlib-rendered
        VALID samples from Misviz-synth `train_small` split for Active
        Attacks injection.

        Why this and not HTP photos: HTP charts are photographic-style
        (different visual domain from Red's matplotlib attacks). Using HTP
        as the "valid" class in AA SFT teaches Blue to discriminate by
        STYLE (matplotlib → misleading, photo → valid), which collapses
        the Misviz eval (all matplotlib) to over-flagger. Misviz train_small
        valid samples ARE matplotlib-rendered, same domain as Red attacks,
        so Blue must learn CONTENT discrimination instead.

        Returns a list of {attack_image_path, ground_truth_label="valid",
        ground_truth_misleader_types=[], ...} dicts ready to mix into
        Active Attacks SFT records.
        """
        from pathlib import Path

        manifest_path = (
            Path("data/external/Misviz/extracted/data/misviz_synth")
            / "misviz_synth.json"
        )
        if not manifest_path.exists():
            logger.warning(
                f"[v24k] Misviz manifest not found at {manifest_path}; "
                f"Active Attacks valid-injection disabled for this run."
            )
            return []

        try:
            import json as _json

            with open(manifest_path) as f:
                all_records = _json.load(f)
        except Exception as exc:
            logger.warning(f"[v24k] Failed to load Misviz manifest: {exc!r}")
            return []

        png_root = Path("data/external/Misviz/extracted")
        valid_samples: List[Dict[str, Any]] = []
        for r in all_records:
            # Source: train_small split (disjoint from Misviz test set we
            # eval on). Only valid records (empty misleader list).
            if r.get("split") != "train_small":
                continue
            if r.get("misleader"):
                continue
            image_rel = r.get("image_path", "")
            image_abs = png_root / image_rel
            if not image_abs.exists():
                continue
            valid_samples.append(
                {
                    "attack_image_path": str(image_abs.resolve()),
                    "ground_truth_label": "valid",
                    "ground_truth_severity": 0.0,
                    "ground_truth_misleader_types": [],
                    "_source": "misviz_valid",
                }
            )

        logger.info(
            f"[v24k] Loaded {len(valid_samples)} Misviz train_small valid "
            f"samples for Active Attacks injection."
        )
        return valid_samples

    # ------------------------------------------------------------------
    # Option A Step 2 — online head training helpers (2026-05-29)
    # ------------------------------------------------------------------

    def _load_head_train_pool(self) -> Optional[Dict[str, Any]]:
        """Load the cached Misviz `train_small` feature tensor once per run.

        Returns the same dict shape as ``experiments/v25cls_train_head.
        load_cached`` produces (features tensor, labels tensor (N, N_TYPES),
        actuals tensor (N,)). Returns None when the path is unset or the
        file is missing — caller falls back to Red-only training.
        """
        if getattr(self, "_head_train_pool_cache", None) is not None:
            return self._head_train_pool_cache

        path = getattr(self.config, "blue_head_train_features_cache", None)
        if not path:
            self._head_train_pool_cache = None
            return None
        p = Path(path)
        if not p.exists():
            logger.warning(
                f"[Option A Step 2] blue_head_train_features_cache path "
                f"missing: {path} — falling back to Red-only head training."
            )
            self._head_train_pool_cache = None
            return None

        import torch

        from src.agents.blue_agent.classifier_head import MisleaderClassifierHead

        blob = torch.load(p, weights_only=False)  # nosec B614 - own feature cache
        n = blob["features"].shape[0]
        type_to_idx = {n_: i for i, n_ in enumerate(MisleaderClassifierHead.TYPE_NAMES)}
        labels = torch.zeros((n, MisleaderClassifierHead.N_TYPES), dtype=torch.float32)
        for i, gts in enumerate(blob["gt_types"]):
            for g in gts:
                j = type_to_idx.get(g)
                if j is not None:
                    labels[i, j] = 1.0
        self._head_train_pool_cache = {
            "features": blob["features"],
            "labels": labels,
            "n_samples": n,
            "hidden_dim": blob["hidden_dim"],
        }
        logger.info(
            f"[Option A Step 2] Loaded Misviz head-train pool: {n} samples, "
            f"hidden_dim={blob['hidden_dim']} (cache={path})"
        )
        return self._head_train_pool_cache

    def _load_head_eval_pool(self) -> Optional[Dict[str, Any]]:
        """Load the cached Misviz test feature tensor once per run.

        Used for per-epoch quick eval to track BalAcc trajectory across
        the 10-ep Step 2 pilot.
        """
        if getattr(self, "_head_eval_pool_cache", None) is not None:
            return self._head_eval_pool_cache

        path = getattr(self.config, "blue_head_eval_features_cache", None)
        if not path:
            self._head_eval_pool_cache = None
            return None
        p = Path(path)
        if not p.exists():
            logger.warning(
                f"[Option A Step 2] blue_head_eval_features_cache missing: "
                f"{path} — per-epoch eval disabled."
            )
            self._head_eval_pool_cache = None
            return None

        import numpy as np
        import torch

        blob = torch.load(p, weights_only=False)  # nosec B614 - own feature cache
        actuals = torch.from_numpy(np.array(blob["is_misleading"], dtype=np.int64))
        self._head_eval_pool_cache = {
            "features": blob["features"],
            "actuals": actuals,
            "n_samples": int(blob["features"].shape[0]),
            "hidden_dim": int(blob["hidden_dim"]),
        }
        logger.info(
            f"[Option A Step 2] Loaded Misviz head-eval pool: "
            f"{self._head_eval_pool_cache['n_samples']} samples "
            f"(cache={path})"
        )
        return self._head_eval_pool_cache

    def _build_head_red_targets(
        self,
        red_attacks: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Filter Red attacks to those with rendered images AND derive
        canonical misleader-type labels via the trainer's NoveltyClassifier.

        Returns a list of {"image_path", "gt_types"} dicts. Mirrors the
        labelling path used by ``_build_blue_training_data`` (v16.3) so
        the head sees the same label schema as the legacy Blue would
        have.
        """
        try:
            from src.agents.red_agent.freeform_manipulator import (
                ConfigModification,
            )
            from src.agents.red_agent.novelty_classifier import NoveltyClassifier

            classifier = NoveltyClassifier()
        except Exception as exc:
            logger.warning(
                f"[Option A Step 2] NoveltyClassifier import failed: {exc!r}; "
                f"falling back to attack['strategy_combo']."
            )
            classifier = None
            ConfigModification = None  # type: ignore[assignment]

        out: List[Dict[str, Any]] = []
        for attack in red_attacks:
            img_path = attack.get("rendered_image_path")
            if not isinstance(img_path, str) or not img_path:
                continue
            mods_raw = (
                attack.get("modifications") or attack.get("config_modifications") or []
            )
            gt_types: List[str] = []
            if mods_raw and classifier is not None and ConfigModification is not None:
                try:
                    matched: set = set()
                    for m in mods_raw:
                        if not isinstance(m, dict):
                            continue
                        f = m.get("field")
                        if not isinstance(f, str) or not f:
                            continue
                        mod_obj = ConfigModification(
                            field=f,
                            value=m.get("value"),
                            action=str(m.get("action", "set")),
                            reason=str(m.get("reason", "")),
                        )
                        for mt in classifier._classify_single(mod_obj):
                            matched.add(mt.value)
                    gt_types = sorted(matched)
                except Exception:
                    gt_types = list(attack.get("strategy_combo") or [])
            else:
                gt_types = list(attack.get("strategy_combo") or [])
            out.append({"image_path": img_path, "gt_types": gt_types})
        return out

    def _train_head_step_online(
        self,
        red_attacks: List[Dict[str, Any]],
        head_server: Any,
        epoch: int,
    ) -> Dict[str, Any]:
        """One BCE gradient step on the classifier head — Option A Step 2.

        Pipeline:
          1. Filter Red attacks to those with rendered images and derive
             GT misleader-type labels.
          2. Extract vision features online via the head server's frozen
             encoder.
          3. Sample a Misviz mix from the cached `train_small` pool to
             preserve type coverage (mix ratio configurable).
          4. Run a single BCEWithLogitsLoss + AdamW step on the head.
          5. Save the new head checkpoint under
             ``blue_head_save_dir/head_ep{epoch}.pt``.

        The head weights are mutated in place so subsequent ``/critique``
        calls see the new policy without a server restart.
        """
        import torch

        from src.agents.blue_agent.classifier_head import MisleaderClassifierHead

        report: Dict[str, Any] = {
            "epoch": epoch,
            "n_red_used": 0,
            "n_misviz_mixed": 0,
            "loss": None,
            "grad_norm": None,
            "checkpoint_path": None,
            "error": None,
        }

        # 1. Filter + label Red attacks.
        red_records = self._build_head_red_targets(red_attacks)
        if not red_records:
            report["error"] = "no_red_attacks_with_images"
            logger.warning(
                f"[Option A Step 2] Epoch {epoch}: no Red attacks with rendered "
                f"images — skipping head update this epoch."
            )
            return report

        # 2. Extract Red features online (encoder forward).
        try:
            red_features = head_server.extract_features_from_images(
                [r["image_path"] for r in red_records]
            )
        except Exception as exc:
            report["error"] = f"red_feature_extract_failed: {exc!r}"
            logger.warning(f"[Option A Step 2] {report['error']}")
            return report
        red_targets = MisleaderClassifierHead.build_targets(
            [r["gt_types"] for r in red_records],
            device=red_features.device,
        )
        report["n_red_used"] = int(red_features.shape[0])

        # 3. Misviz mix.
        pool = self._load_head_train_pool()
        if pool is not None and float(self.config.blue_head_misviz_mix_ratio) > 0.0:
            mix_n = max(
                1,
                int(
                    round(
                        report["n_red_used"]
                        * float(self.config.blue_head_misviz_mix_ratio)
                    )
                ),
            )
            mix_n = min(mix_n, pool["n_samples"])
            # Sample WITHOUT replacement each epoch (with-replacement across
            # epochs — the pool is large vs the per-epoch sample).
            import random as _random

            idxs = _random.sample(range(pool["n_samples"]), mix_n)
            idxs_t = torch.tensor(idxs, dtype=torch.long)
            mix_features = pool["features"][idxs_t].to(red_features.device)
            mix_targets = pool["labels"][idxs_t].to(red_features.device)
            features = torch.cat([red_features, mix_features], dim=0)
            targets = torch.cat([red_targets, mix_targets], dim=0)
            report["n_misviz_mixed"] = int(mix_features.shape[0])
        else:
            features = red_features
            targets = red_targets

        # 4. BCE step.
        try:
            step_metrics = head_server.train_step(
                features=features,
                targets=targets,
                lr=float(self.config.blue_head_lr),
                weight_decay=float(self.config.blue_head_weight_decay),
            )
        except Exception as exc:
            report["error"] = f"train_step_failed: {exc!r}"
            logger.warning(f"[Option A Step 2] {report['error']}")
            return report
        report["loss"] = step_metrics["loss"]
        report["grad_norm"] = step_metrics["grad_norm"]
        report["n_total_batch"] = step_metrics["n_samples"]

        # 5. Save checkpoint (best-effort).
        save_dir = self.config.blue_head_save_dir
        if save_dir:
            ckpt_path = str(Path(save_dir) / f"head_ep{epoch}.pt")
            try:
                head_server.save_head(ckpt_path)
                report["checkpoint_path"] = ckpt_path
            except Exception as exc:
                logger.warning(
                    f"[Option A Step 2] save_head failed at {ckpt_path}: " f"{exc!r}"
                )

        # 6. Quick eval (optional).
        eval_pool = self._load_head_eval_pool()
        if eval_pool is not None:
            try:
                eval_metrics = head_server.eval_on_cached_features(
                    features=eval_pool["features"],
                    actuals=eval_pool["actuals"],
                    threshold=0.5,
                )
                report["quick_eval"] = eval_metrics
                logger.info(
                    f"[Option A Step 2] Epoch {epoch}: head quick-eval "
                    f"BalAcc={eval_metrics['balacc']:.4f} "
                    f"J={eval_metrics['youden_j']:+.4f} "
                    f"recall={eval_metrics['recall']:.3f} "
                    f"FPR={eval_metrics['fpr']:.3f} "
                    f"mid_frac={eval_metrics['max_score_middle_frac']:.3f}"
                )
            except Exception as exc:
                logger.warning(f"[Option A Step 2] quick-eval failed: {exc!r}")

        logger.info(
            f"[Option A Step 2] Epoch {epoch}: BCE step "
            f"loss={report['loss']:.4f} grad_norm={report['grad_norm']:.4f} "
            f"red={report['n_red_used']} mix={report['n_misviz_mixed']} "
            f"ckpt={report['checkpoint_path']!r}"
        )
        return report

    # ------------------------------------------------------------------
    # B-online Step 1 — joint head + vision-LoRA online (live forward)
    # ------------------------------------------------------------------

    def _build_misviz_image_records(self, split: str) -> List[Dict[str, Any]]:
        """Manifest → [{image_path, gt_types, is_misleading}] for a Misviz split.

        Mirrors experiments/v25cls_extract_features.py (same manifest, IMG_ROOT,
        EXTERNAL_MISLEADER_MAP, dedupe) so the live anchor/eval images live in the
        same distribution the head was trained on.
        """
        import json as _json

        from src.evaluation.benchmarks.base import EXTERNAL_MISLEADER_MAP

        root = Path(__file__).resolve().parent.parent.parent
        manifest_path = (
            root
            / "data/external/Misviz/arxiv2025-misviz/data/misviz_synth/misviz_synth.json"
        )
        img_root = root / "data/external/Misviz/extracted"
        if not manifest_path.exists():
            logger.warning(f"[B-online] Misviz manifest missing: {manifest_path}")
            return []
        manifest = _json.loads(manifest_path.read_text())
        recs: List[Dict[str, Any]] = []
        for rec in manifest:
            if rec.get("split") != split:
                continue
            ip = img_root / rec.get("image_path", "")
            if not ip.exists():
                continue
            raw = rec.get("misleader") or []
            seen: set = set()
            gt: List[str] = []
            for r in raw:
                mt = EXTERNAL_MISLEADER_MAP.get(r)
                if mt is not None and mt.value not in seen:
                    seen.add(mt.value)
                    gt.append(mt.value)
            recs.append(
                {
                    "image_path": str(ip),
                    "gt_types": gt,
                    "is_misleading": bool(raw) and bool(gt),
                }
            )
        return recs

    def _load_head_train_image_pool(self) -> Optional[List[Dict[str, Any]]]:
        """Misviz IMAGE anchor pool (paths + labels) for the live vision-LoRA
        update. Cached once per run. None when the manifest is missing."""
        if getattr(self, "_head_train_image_pool", None) is not None:
            return self._head_train_image_pool or None
        split = getattr(self.config, "blue_head_misviz_image_split", "train_small")
        pool = self._build_misviz_image_records(split)
        self._head_train_image_pool = pool
        if pool:
            logger.info(
                f"[B-online] Misviz anchor image pool: {len(pool)} {split} images"
            )
        return pool or None

    def _load_head_eval_image_pool(self) -> Optional[List[Dict[str, Any]]]:
        """Deterministic Misviz eval IMAGE subset for the per-epoch live eval.

        Random subset (manifest is class-ordered → first-N would be all-positive).
        """
        if getattr(self, "_head_eval_image_pool", None) is not None:
            return self._head_eval_image_pool or None
        split = getattr(self.config, "blue_head_eval_image_split", "test")
        n = int(getattr(self.config, "blue_head_eval_image_n", 256))
        recs = self._build_misviz_image_records(split)
        if recs and n and n < len(recs):
            import random as _r

            recs = _r.Random(42).sample(recs, n)
        self._head_eval_image_pool = recs
        if recs:
            n_pos = sum(1 for r in recs if r["is_misleading"])
            logger.info(
                f"[B-online] Misviz eval image subset: {len(recs)} {split} "
                f"images (pos={n_pos})"
            )
        return recs or None

    def _train_head_step_online_joint(
        self,
        red_attacks: List[Dict[str, Any]],
        head_server: Any,
        epoch: int,
    ) -> Dict[str, Any]:
        """B-online Step 1: one joint head + vision-LoRA BCE step (live), with the
        live Misviz-image anchor (Guard 1) and a live quick-eval (Guards 2/3)."""
        import torch

        from src.agents.blue_agent.classifier_head import MisleaderClassifierHead

        report: Dict[str, Any] = {
            "epoch": epoch,
            "n_red_used": 0,
            "n_misviz_mixed": 0,
            "loss": None,
            "lora_grad_norm": None,
            "head_grad_norm": None,
            "checkpoint_path": None,
            "error": None,
            "quick_eval": None,
        }

        # 0. Step 1b — dynamic Guard-3 baseline. On the FIRST call (epoch 0,
        # BEFORE any online update → critic is still the frozen Step-3 critic),
        # eval it on the SAME eval subset so Guard 3 compares subset-AUC vs
        # subset-AUC (fixes the Step-1 subset-vs-full-test 0.8007 mismatch).
        if (
            getattr(self.config, "blue_head_auc_baseline_dynamic", True)
            and getattr(self, "_bonline_auc_baseline_dynamic", None) is None
        ):
            _ep0 = self._load_head_eval_image_pool()
            if _ep0:
                try:
                    _bqm = head_server.eval_live(
                        [r["image_path"] for r in _ep0],
                        [int(r["is_misleading"]) for r in _ep0],
                        threshold=0.5,
                    )
                    self._bonline_auc_baseline_dynamic = float(_bqm["auc"])
                    self._bonline_bestj_baseline_dynamic = float(_bqm["best_balacc"])
                    logger.info(
                        f"[B-online step1b] dynamic guard baseline (FROZEN critic on "
                        f"{len(_ep0)}-img subset): AUC={_bqm['auc']:.4f} "
                        f"bestJ_BalAcc={_bqm['best_balacc']:.4f} mid_frac="
                        f"{_bqm.get('max_score_middle_frac', float('nan')):.3f} "
                        f"(full-test frozen ref = AUC 0.8007 / bestJ 0.7223)"
                    )
                except Exception as _exc:
                    logger.warning(f"[B-online step1b] baseline eval failed: {_exc!r}")

        # 1. Red attack image records.
        red_records = [
            r
            for r in self._build_head_red_targets(red_attacks)
            if r.get("image_path") and Path(r["image_path"]).exists()
        ]
        n_red = len(red_records)
        report["n_red_used"] = n_red

        # 2. Misviz anchor — Guard 1: ratio >= 1.0 (hard enforced).
        ratio = float(getattr(self.config, "blue_head_misviz_mix_ratio", 1.0))
        if ratio < 1.0:
            raise ValueError(
                f"[B-online Guard 1] blue_head_misviz_mix_ratio={ratio} < 1.0 "
                f"— Misviz anchor must not be cut (Step 2-B lesson)."
            )
        pool = self._load_head_train_image_pool()
        mix_records: List[Dict[str, Any]] = []
        if pool and n_red > 0:
            import random as _r

            # EXP-2: blue_head_online_anchor_n>0 overrides the n_red*ratio default
            # (~8) with a fixed, larger anchor so the online BCE sees offline-scale
            # data per epoch. Default 0 keeps the exp28/exp29 1:1 behaviour.
            anchor_n = int(getattr(self.config, "blue_head_online_anchor_n", 0) or 0)
            if anchor_n > 0:
                mix_n = min(len(pool), anchor_n)
            else:
                mix_n = min(len(pool), max(1, int(round(n_red * ratio))))
            mix_records = _r.Random(1000 + epoch).sample(pool, mix_n)
        report["n_misviz_mixed"] = len(mix_records)

        # 3. Joint live BCE step on Red + Misviz images.
        all_records = red_records + mix_records
        # EXP-2: when minibatching a large anchor, shuffle so Red attacks are
        # distributed across minibatches (else the 8 all-positive Red land in the
        # first minibatch each epoch — a per-epoch over-flagger nudge). Seeded for
        # determinism. No-op for the single-step path (one minibatch = whole batch).
        if int(getattr(self.config, "blue_head_online_minibatch", 0) or 0) > 0:
            import random as _rsh

            _rsh.Random(2000 + epoch).shuffle(all_records)
        if all_records:
            image_paths = [r["image_path"] for r in all_records]
            targets = MisleaderClassifierHead.build_targets(
                [r["gt_types"] for r in all_records], device="cpu"
            )
            pos_weight = None
            if pool:
                plabels = MisleaderClassifierHead.build_targets(
                    [r["gt_types"] for r in pool], device="cpu"
                )
                pos = plabels.sum(dim=0)
                neg = plabels.shape[0] - pos
                pos_weight = torch.where(
                    pos > 0, neg / pos.clamp(min=1.0), torch.tensor(1.0)
                ).clamp(1.0, 50.0)
            try:
                step = head_server.train_step_joint_live(
                    image_paths=image_paths,
                    targets=targets,
                    vision_lr=float(self.config.blue_head_vision_lora_lr),
                    head_lr=float(self.config.blue_head_lr),
                    weight_decay=float(self.config.blue_head_weight_decay),
                    pos_weight=pos_weight,
                    minibatch_size=int(
                        getattr(self.config, "blue_head_online_minibatch", 0) or 0
                    ),
                )
                report["loss"] = step["loss"]
                report["lora_grad_norm"] = step["lora_grad_norm"]
                report["head_grad_norm"] = step["head_grad_norm"]
                report["n_opt_steps"] = step.get("n_opt_steps")
            except Exception as exc:
                report["error"] = f"joint_step_failed: {exc!r}"
                logger.warning(f"[B-online] {report['error']}")
        else:
            report["error"] = "no_training_images"
            logger.warning(
                f"[B-online] Epoch {epoch}: no Red+Misviz images to train on."
            )

        # 4. Save per-epoch head + adapter.
        save_dir = self.config.blue_head_save_dir
        if save_dir:
            try:
                ck = str(Path(save_dir) / f"head_ep{epoch}.pt")
                head_server.save_head(ck)
                head_server.save_adapter(str(Path(save_dir) / f"adapter_ep{epoch}"))
                report["checkpoint_path"] = ck
            except Exception as exc:
                logger.warning(f"[B-online] save failed: {exc!r}")

        # 5. Live quick-eval (Guards 2/3 read this).
        eval_pool = self._load_head_eval_image_pool()
        if eval_pool:
            try:
                qm = head_server.eval_live(
                    [r["image_path"] for r in eval_pool],
                    [int(r["is_misleading"]) for r in eval_pool],
                    threshold=0.5,
                )
                report["quick_eval"] = qm
                logger.info(
                    f"[B-online] Epoch {epoch}: live-eval "
                    f"BalAcc={qm['balacc']:.4f} AUC={qm['auc']:.4f} "
                    f"bestJ_BalAcc={qm['best_balacc']:.4f} "
                    f"mid_frac={qm['max_score_middle_frac']:.3f} "
                    f"rec={qm['recall']:.3f} FPR={qm['fpr']:.3f} | "
                    f"red={n_red} mix={len(mix_records)} "
                    f"steps={report.get('n_opt_steps')} "
                    f"lora_gn={report['lora_grad_norm']} "
                    f"head_gn={report['head_grad_norm']} loss={report['loss']}"
                )
            except Exception as exc:
                logger.warning(f"[B-online] live-eval failed: {exc!r}")
        return report

    def _load_external_chart_samples(self) -> List[Dict[str, Any]]:
        """v21: scan ChartQA + HTP dirs once, return list of Blue-training schema samples.

        Schema matches the Red-attack samples emitted by _build_blue_training_data:
            {
                "attack_image_path": absolute_path_str,
                "ground_truth_label": "misleading" | "valid",
                "ground_truth_severity": float,
                "ground_truth_misleader_types": List[str],
                "source_red_completion_id": "chartqa_..." | "htp_...",
                "_source": "chartqa" | "htp",  # internal, used for ratio splits
            }
        """
        import re
        from pathlib import Path

        samples: List[Dict[str, Any]] = []
        skipped_unknown = 0

        # --- MisleadingChartQA ---
        cq_dir = Path(self.config.chartqa_data_dir).resolve()
        if cq_dir.exists():
            # Filename pattern: MS_<type>_<chart_type>_chart_<N>.jpeg
            # Example: MS_inappropriate_order_bar_chart_4.jpeg → type="inappropriate_order"
            pattern = re.compile(
                r"^MS_(?P<misleader>[a-z_]+)_(?P<chart>bar|line|pie|area|scatter|histogram|box)_chart_\d+\.jpe?g$",
                re.IGNORECASE,
            )
            for img_path in cq_dir.glob("*/*/*.jpe*g"):
                m = pattern.match(img_path.name)
                if m:
                    misleader = m.group("misleader")
                    samples.append(
                        {
                            "attack_image_path": str(img_path.resolve()),
                            "ground_truth_label": "misleading",
                            "ground_truth_severity": 0.5,  # midpoint: filename has no severity
                            "ground_truth_misleader_types": [misleader],
                            "source_red_completion_id": f"chartqa_{misleader}_{img_path.stem}",
                            "_source": "chartqa",
                        }
                    )
                else:
                    skipped_unknown += 1

        # --- HTP (clean / valid) ---
        htp_dir = Path(self.config.htp_data_dir).resolve()
        if htp_dir.exists():
            for img_path in htp_dir.glob("*.png"):
                samples.append(
                    {
                        "attack_image_path": str(img_path.resolve()),
                        "ground_truth_label": "valid",
                        "ground_truth_severity": 0.0,
                        "ground_truth_misleader_types": [],
                        "source_red_completion_id": f"htp_{img_path.stem}",
                        "_source": "htp",
                    }
                )

        cq_n = sum(1 for s in samples if s["_source"] == "chartqa")
        htp_n = sum(1 for s in samples if s["_source"] == "htp")
        logger.info(
            f"[v21 blue-mix] Loaded external samples: chartqa={cq_n} (skipped {skipped_unknown} unparseable) htp={htp_n}"
        )
        return samples

    def _active_attacks_refresh_blue(
        self,
        red_attacks: List[Dict[str, Any]],
        current_blue_adapter_path: Optional[str],
        epoch: int,
    ) -> Optional[str]:
        """v19d Active Attacks: supervised cross-entropy refresh of Blue.

        Builds a Blue SFT JSONL from current-epoch attacks + replay buffer
        (mixed per ``active_attacks_replay_mix_ratio``), runs a single-epoch
        ``coldstart_finetune`` on Blue, and returns the path to the new Blue
        LoRA adapter (or None if no usable training data).

        Targets the v19a/v19b/v19c Red mode collapse failure mode where Red
        converges to one combo and GRPO's group-relative advantage degenerates
        to ~0.  Direct cross-entropy on hard labels gives Blue token-level
        gradient regardless of GRPO advantage shape.

        Per-attack target output (matches BlueAgent JSON schema):
            is_misleading  : bool(gt_misleader_types)
            confidence     : 0.9 if misleading else 0.1   (soft, leaves Brier mass)
            main_issues    : gt_misleader_types verbatim
            explanation    : templated string

        Records without ``rendered_image_path`` are dropped (same as existing
        Blue training data builder).  The vision SFT worker
        (``lora_subprocess_worker_vision.py``) consumes JSONL with key
        ``chart_image_path`` per record — that's what we emit here.
        """
        if self.blue_lora_finetuner is None:
            logger.warning(
                f"[v19d Active Attacks] Epoch {epoch}: blue_lora_finetuner is None — "
                f"cannot refresh Blue; returning None."
            )
            return None

        # 1) Filter current-epoch attacks to those with valid image paths
        #    (mirror _build_blue_training_data:3660-3664).
        filtered_current: List[Dict[str, Any]] = []
        for attack in red_attacks:
            image_path = attack.get("rendered_image_path")
            if isinstance(image_path, str) and image_path:
                filtered_current.append(attack)

        # 2) Push filtered current into replay buffer BEFORE sampling so
        #    epoch N's attacks are available to subsequent refreshes.
        for attack in filtered_current:
            self._active_attacks_replay.append(attack)

        # 3) Compute mix sizes per active_attacks_replay_mix_ratio.
        mix_ratio = float(self.config.active_attacks_replay_mix_ratio)
        mix_ratio = max(0.0, min(1.0, mix_ratio))
        n_current = len(filtered_current)
        if n_current == 0 and len(self._active_attacks_replay) == 0:
            logger.warning(
                f"[v19d Active Attacks] Epoch {epoch}: no usable attacks "
                f"(current=0, replay=0) — skipping refresh."
            )
            return None

        # Replay samples = mix_ratio * total budget; budget = max(n_current, 1).
        # Cap at len(replay buffer) so random.sample doesn't raise.
        budget = max(n_current, 1)
        n_replay_target = int(round(budget * mix_ratio))
        n_replay = min(n_replay_target, len(self._active_attacks_replay))

        replay_samples: List[Dict[str, Any]] = []
        if n_replay > 0:
            replay_samples = random.sample(list(self._active_attacks_replay), n_replay)

        combined: List[Dict[str, Any]] = list(filtered_current) + replay_samples
        if not combined:
            logger.warning(
                f"[v19d Active Attacks] Epoch {epoch}: combined attack set "
                f"empty after filtering — skipping refresh."
            )
            return None

        # Bug K fix #2B (v24i+v24k, 2026-05-28): inject valid-chart samples
        # into Active Attacks SFT so Blue doesn't learn "everything is
        # misleading". v24j first used HTP photos (wrong domain — Blue
        # learned matplotlib=misleading, photo=valid → over-flagger on
        # matplotlib eval). v24k switches the pool to Misviz-synth valid
        # samples (matplotlib-rendered, same domain as Red attacks AND
        # Misviz test eval) so the SFT teaches CONTENT discrimination
        # instead of STYLE discrimination.
        n_negatives_injected = 0
        if getattr(self.config, "active_attacks_inject_valid", True):
            ext_samples = self._active_attacks_external_valid_cache
            if ext_samples is None:
                ext_samples = self._load_misviz_valid_samples()
                self._active_attacks_external_valid_cache = ext_samples
            if ext_samples:
                n_target = len(combined)
                n_take = min(n_target, len(ext_samples))
                valid_picks = random.sample(ext_samples, n_take)
                # Mark these so the SFT-record builder writes is_misleading=False
                for v in valid_picks:
                    v["_active_attacks_valid_marker"] = True
                combined = list(combined) + valid_picks
                n_negatives_injected = n_take

        # 4) Build SFT records.  Lazy import worker prompts so circular imports
        #    (trainer → worker → trainer) cannot fire.
        # Bug J (2026-05-27, v24g): previously emitted ONLY single-stage
        # BLUE_USER_PROMPT records — that re-introduced Bug I (train/eval
        # prompt mismatch) every active_attacks_every_k_epochs, undoing the
        # dual-format SFT calibration that v24f relies on. We now emit each
        # attack as TWO records (Format A vision_analyzer + Format B reasoner)
        # to match the eval pipeline exactly, mirroring v24f's
        # build_blue_misviz_sft_v3.py.
        try:
            from ..agents.blue_agent.reasoner import (
                REASONING_PROMPT,
                REASONING_SYSTEM_PROMPT,
            )
            from ..agents.blue_agent.vision_analyzer import (
                BLUE_AGENT_VISION_SYSTEM_PROMPT,
                VISUAL_ANALYSIS_PROMPT,
            )
            from ..data.misleader_types import MisleaderType as _MT
        except Exception as exc:  # pragma: no cover
            logger.warning(
                f"[v19d Active Attacks] Epoch {epoch}: failed to import Blue "
                f"eval-pipeline prompts ({exc!r}) — skipping refresh."
            )
            return None

        # Re-derive ground-truth types via the same classifier path
        # _build_blue_training_data uses (Bug M alignment).
        classifier = None
        ConfigModification = None
        try:
            from ..agents.red_agent.freeform_manipulator import (
                ConfigModification as _CM,
            )
            from ..agents.red_agent.novelty_classifier import NoveltyClassifier

            classifier = NoveltyClassifier()
            ConfigModification = _CM
        except Exception as exc:  # pragma: no cover
            logger.warning(
                f"[v19d Active Attacks] Classifier import failed ({exc!r}); "
                f"falling back to attack['strategy_combo']."
            )

        out_dir = Path(self.config.output_dir) / "active_attacks"
        out_dir.mkdir(parents=True, exist_ok=True)
        jsonl_path = out_dir / f"ep{epoch}.jsonl"

        n_written = 0
        n_written_valid = 0
        with open(jsonl_path, "w") as f:
            for attack in combined:
                # Bug K #2B (v24i): valid-chart samples injected from HTP pool
                # carry the marker. They use a different image-path key
                # (``attack_image_path``) and have gt_types == [].
                is_valid_injection = bool(attack.get("_active_attacks_valid_marker"))

                if is_valid_injection:
                    # Valid sample uses the same path key as Blue training data
                    image_path = attack.get("attack_image_path")
                else:
                    image_path = attack.get("rendered_image_path")
                if not isinstance(image_path, str) or not image_path:
                    continue
                abs_image_path = str(Path(image_path).resolve())

                if is_valid_injection:
                    gt_types: List[str] = []
                else:
                    # Derive gt_types via classifier when possible.
                    mods_raw = (
                        attack.get("modifications")
                        or attack.get("config_modifications")
                        or []
                    )
                    gt_types = []
                    if (
                        mods_raw
                        and classifier is not None
                        and ConfigModification is not None
                    ):
                        try:
                            matched: set = set()
                            for m in mods_raw:
                                if not isinstance(m, dict):
                                    continue
                                field_path = m.get("field")
                                if not isinstance(field_path, str) or not field_path:
                                    continue
                                mod_obj = ConfigModification(
                                    field=field_path,
                                    value=m.get("value"),
                                    action=str(m.get("action", "set")),
                                    reason=str(m.get("reason", "")),
                                )
                                for mt in classifier._classify_single(mod_obj):
                                    matched.add(mt.value)
                            gt_types = sorted(matched)
                        except Exception:
                            gt_types = list(attack.get("strategy_combo") or [])
                    else:
                        gt_types = list(attack.get("strategy_combo") or [])

                is_misleading = bool(gt_types)
                confidence = 0.9 if is_misleading else 0.1

                # Map lowercase gt_types → UPPERCASE for Format A's issues_found.
                # Falls back to the lowercase string if the enum lookup fails
                # (defensive — every classifier output should round-trip).
                upper_types: List[str] = []
                for low in gt_types:
                    try:
                        upper_types.append(_MT(low).name)
                    except Exception:
                        upper_types.append(low.upper())

                # ---- Format A: vision_analyzer schema (issues_found, UPPERCASE)
                if is_misleading:
                    issues_found = [
                        {
                            "type": up,
                            "severity": 0.7,
                            "confidence": 0.85,
                            "location": "chart-area",
                            "description": f"{low.replace('_', ' ')} detected.",
                            "visual_evidence": (
                                f"Visual cues consistent with "
                                f"{low.replace('_', ' ')}."
                            ),
                        }
                        for low, up in zip(gt_types, upper_types)
                    ]
                    overall_a = (
                        f"Chart exhibits {len(gt_types)} misleading design "
                        f"pattern{'s' if len(gt_types) != 1 else ''}."
                    )
                else:
                    issues_found = []
                    overall_a = "Chart shows no misleading design patterns."

                target_a = {
                    "chart_type_detected": "unknown",
                    "chart_elements": {
                        "has_title": True,
                        "has_x_axis_label": True,
                        "has_y_axis_label": True,
                        "has_legend": False,
                        "has_grid": False,
                    },
                    "issues_found": issues_found,
                    "color_scheme": "categorical",
                    "overall_assessment": overall_a,
                }
                record_a = {
                    "messages": [
                        {"role": "system", "content": BLUE_AGENT_VISION_SYSTEM_PROMPT},
                        {"role": "user", "content": VISUAL_ANALYSIS_PROMPT},
                        {"role": "assistant", "content": json.dumps(target_a)},
                    ],
                    "chart_image_path": abs_image_path,
                }
                f.write(json.dumps(record_a) + "\n")
                n_written += 1
                if is_valid_injection:
                    n_written_valid += 1

                # ---- Format B: reasoner schema (main_issues lowercase)
                # Synthesize the visual_findings text that the reasoner's
                # prompt template expects. Matches the v3 builder's logic
                # so the SFT distribution stays consistent.
                if is_misleading:
                    lines = [
                        "Chart type detected: unknown",
                        f"Number of issues: {len(gt_types)}",
                        "",
                        "Issues found:",
                    ]
                    for i, low in enumerate(gt_types, 1):
                        lines.append(f"  {i}. {low} (severity: 0.70, confidence: 0.85)")
                        lines.append(
                            f"     Description: {low.replace('_', ' ')} detected."
                        )
                        lines.append("     Location: chart-area")
                    lines.append("")
                    lines.append(
                        f"Overall assessment: Chart exhibits {len(gt_types)} "
                        f"misleading design pattern"
                        f"{'s' if len(gt_types) != 1 else ''}."
                    )
                    visual_text = "\n".join(lines)
                    explanation_b = (
                        f"The chart shows {len(gt_types)} misleading design "
                        f"issue{'s' if len(gt_types) != 1 else ''}: "
                        f"{', '.join(gt_types)}. "
                        f"These distort the data's apparent meaning."
                    )
                    reasoning_b = (
                        "The visual findings identify clear misleading "
                        "patterns with non-trivial severity and confidence."
                    )
                    action_b = "Revise the chart to remove these patterns."
                else:
                    visual_text = (
                        "Chart type detected: unknown\n"
                        "No visual issues found.\n"
                        "Overall assessment: Chart shows no misleading design patterns."
                    )
                    explanation_b = (
                        "The chart appears clean with no misleading design "
                        "patterns from the available findings."
                    )
                    reasoning_b = (
                        "No findings indicate misleading design; "
                        "the chart can be accepted as-is."
                    )
                    action_b = "Chart is acceptable; publish as-is."

                user_b = REASONING_PROMPT.format(
                    visual_findings=visual_text,
                    config_findings="No configuration issues found.",
                    data_findings="No data issues found.",
                )
                target_b = {
                    "is_misleading": is_misleading,
                    "confidence": confidence,
                    "main_issues": gt_types,
                    "explanation": explanation_b,
                    "reasoning": reasoning_b,
                    "recommended_action": action_b,
                }
                record_b = {
                    "messages": [
                        {"role": "system", "content": REASONING_SYSTEM_PROMPT},
                        {"role": "user", "content": user_b},
                        {"role": "assistant", "content": json.dumps(target_b)},
                    ],
                    "chart_image_path": abs_image_path,
                }
                f.write(json.dumps(record_b) + "\n")
                n_written += 1

        if n_written == 0:
            logger.warning(
                f"[v19d Active Attacks] Epoch {epoch}: wrote 0 records to "
                f"{jsonl_path} — skipping refresh."
            )
            return None

        logger.info(
            f"[v19d Active Attacks] Epoch {epoch}: wrote {n_written} SFT records "
            f"(current={n_current}, replay={len(replay_samples)}, "
            f"valid_inj={n_negatives_injected} "
            f"[written={n_written_valid}], "
            f"replay_buffer_size={len(self._active_attacks_replay)}) "
            f"to {jsonl_path}"
        )

        # 5) Call Blue coldstart_finetune.  We don't pass active_attacks_lr
        #    through here — the Blue lora_config already carries learning_rate.
        #    A future change could override per-call, but coldstart_finetune
        #    has no lr kwarg today; documenting the gap rather than improvising.
        try:
            cs_result = self.blue_lora_finetuner.coldstart_finetune(jsonl_path)
        except Exception as exc:
            logger.warning(
                f"[v19d Active Attacks] Epoch {epoch}: coldstart_finetune raised "
                f"{exc!r} — refresh aborted, keeping current Blue adapter."
            )
            return None

        if not cs_result.get("success"):
            logger.warning(
                f"[v19d Active Attacks] Epoch {epoch}: coldstart_finetune returned "
                f"failure ({cs_result.get('error')!r}) — keeping current Blue adapter."
            )
            return None

        new_adapter_path = cs_result.get("adapter_path")
        if not new_adapter_path:
            logger.warning(
                f"[v19d Active Attacks] Epoch {epoch}: coldstart_finetune succeeded "
                f"but returned no adapter_path — keeping current Blue adapter."
            )
            return None

        self._active_attacks_refresh_count += 1
        return str(new_adapter_path)

    def _build_red_prompts_dual_grpo(
        self,
        dataset: pd.DataFrame,
        epoch: int,
    ) -> List[Dict[str, Any]]:
        """Build Red-side prompts for one dual-GRPO epoch.

        Reuses the v14b prompt-building logic from ``_run_grpo_epoch`` for
        backward parity (so v15 metric distributions remain directly
        comparable to v14b).

        Phase 6: replaces the Phase 3 ``curriculum_level=2`` placeholder
        with proper per-prompt fixed-mix sampling when
        ``curriculum_use_fixed_mix=True``.  Each prompt's
        ``curriculum_level`` is drawn IID from ``FixedMixCurriculum`` and
        the target severity is derived from that level (so a single epoch
        contains a deterministic mix of L1/L2/L3 prompts rather than a
        single uniform target).  When fixed-mix is OFF this reproduces
        Phase 3 behaviour (one global level for all prompts).
        """
        n_prompts = getattr(self.config, "grpo_prompts_per_step", 5)

        # Resolve per-prompt curriculum levels.  Two paths:
        #   * fixed-mix ON  : sample n_prompts IID via FixedMixCurriculum
        #   * fixed-mix OFF : take dynamic curriculum's current level for all
        if (
            self.config.curriculum_use_fixed_mix
            and self._fixed_mix_curriculum is not None
        ):
            levels: List[Optional[int]] = list(
                self._fixed_mix_curriculum.sample_levels(n=n_prompts)
            )
        else:
            dynamic_level = (
                self.curriculum.current_level if self.config.use_curriculum else None
            )
            levels = [dynamic_level] * n_prompts

        # Pre-compute target_severity per level so the inner loop is O(1)
        # rather than calling get_target_severity n_prompts times.
        severity_cache: Dict[Optional[int], float] = {}
        for lvl in levels:
            if lvl not in severity_cache:
                severity_cache[lvl] = self.curriculum.get_target_severity(lvl)

        # We reuse `_run_grpo_epoch`'s prompt-building logic but inline the
        # part we need — we don't want to actually run the Red GRPO worker
        # twice.  The prompt builder is robust enough that we can call the
        # private helpers directly.
        prompts_with_metadata: List[Dict[str, Any]] = []

        for prompt_idx in range(n_prompts):
            prompt_level = levels[prompt_idx]
            target_severity = severity_cache[prompt_level]
            try:
                # Step D: data source + baseline builder branch. Defaults
                # (toy + freeform) keep the original two lines byte-identical.
                _red_data_source = str(getattr(self.config, "red_data_source", "toy"))
                _red_action_space = str(
                    getattr(self.config, "red_action_space", "freeform")
                )
                if _red_data_source == "misviz_pool":
                    sample_data, _pool_meta = self._get_misviz_pool().sample_table()
                    _pool_chart_type = _pool_meta.chart_type
                else:
                    sample_data = dataset.sample(min(100, len(dataset)))
                    _pool_chart_type = None
                if _red_action_space == "combo":
                    # honour the real table's chart type with the deterministic builder
                    from src.data.baseline_chart import build_baseline_chart

                    baseline_chart = build_baseline_chart(sample_data, _pool_chart_type)
                else:
                    baseline_chart = self._create_baseline_chart(sample_data)
                chart_type = getattr(baseline_chart, "chart_type", "bar")
                if _red_action_space == "combo":
                    from src.agents.red_agent.combo_pipeline import (
                        usable_manipulators_for,
                    )

                    _usable_manips = usable_manipulators_for(chart_type)
                else:
                    _usable_manips = []

                prompt_text = self._build_grpo_red_prompt(
                    baseline_chart=baseline_chart,
                    sample_data=sample_data,
                    severity=target_severity,
                    epoch=epoch,
                )

                # Render baseline chart for the vision channel (used by
                # Blue HTTP during reward callback — same as v14b).
                image_path = None
                try:
                    from ..rendering import render_chart as _rc
                except ImportError:
                    _rc = None
                if _rc is not None:
                    try:
                        rr = _rc(
                            data=sample_data,
                            config=baseline_chart,
                            dpi=self.config.render_dpi,
                        )
                        if rr.success and rr.data:
                            import hashlib

                            img_hash = hashlib.md5(
                                f"{epoch}_{len(prompts_with_metadata)}".encode(),
                                usedforsecurity=False,
                            ).hexdigest()[:8]
                            tmpdir = (
                                Path(self.config.output_dir) / "dual_grpo_tmp_images"
                            )
                            tmpdir.mkdir(parents=True, exist_ok=True)
                            img_path = str(tmpdir / f"chart_{img_hash}.png")
                            with open(img_path, "wb") as f:
                                f.write(rr.data)
                            image_path = img_path
                    except Exception as e:
                        logger.debug(f"[v15] dual-grpo baseline render failed: {e}")

                baseline_config_dict = (
                    baseline_chart.to_dict()
                    if hasattr(baseline_chart, "to_dict")
                    else None
                )

                n_data_points = len(sample_data)
                y_field_local: Optional[str] = baseline_chart.y_field
                data_stats: Dict[str, Any] = {}
                try:
                    numeric_cols = sample_data.select_dtypes(
                        include="number"
                    ).columns.tolist()
                    for col in numeric_cols:
                        data_stats[col] = {
                            "min": round(float(sample_data[col].min()), 4),
                            "max": round(float(sample_data[col].max()), 4),
                            "mean": round(float(sample_data[col].mean()), 4),
                            "std": round(float(sample_data[col].std()), 4),
                        }
                    if y_field_local and y_field_local in data_stats:
                        data_stats = {y_field_local: data_stats[y_field_local]}
                except Exception as stats_err:
                    logger.debug(f"[v15] dual-grpo data_stats failed: {stats_err}")
                    data_stats = {}

                # v25-oracle coverage fix (2026-06-02): richer oracle context
                # (filtered data_stats above is unchanged for the SFT prompt).
                try:
                    from src.evaluation.input_relative_severity import (
                        build_data_stats_from_df,
                    )

                    data_stats_full = build_data_stats_from_df(
                        sample_data,
                        x_field=getattr(baseline_chart, "x_field", None),
                        y_field=y_field_local,
                        chart_type=chart_type,
                    )
                except Exception as full_err:
                    logger.debug(f"[v15] dual-grpo data_stats_full failed: {full_err}")
                    data_stats_full = {}

                # Fix 3 (2026-06-02): real sample_data for Blue/Red parity render.
                sample_data_records = _serialise_sample_data(sample_data)

                prompts_with_metadata.append(
                    {
                        "prompt_text": prompt_text,
                        "image_path": image_path,
                        "scenario_id": (
                            f"ep{epoch}_p{len(prompts_with_metadata)}_{chart_type}"
                        ),
                        "input_chart_type": chart_type,
                        "fixed_baseline": None,
                        "ia_weight": 0.0,
                        "ia_clamp": 0.3,
                        "detection_threshold": 0.4,
                        # Step D: combo-mode routing + per-chart-type usable vocabulary.
                        # Freeform ignores these keys (build_chat_messages branches on
                        # red_action_space == "combo").
                        "red_action_space": _red_action_space,
                        "usable_manipulators": _usable_manips,
                        "red_learnability_detection_threshold": float(
                            getattr(
                                self.config, "red_learnability_detection_threshold", 0.4
                            )
                        ),
                        "baseline_config_dict": baseline_config_dict,
                        "baseline_image_path": image_path,
                        "n_data_points": n_data_points,
                        "data_stats": data_stats,
                        "data_stats_full": data_stats_full,
                        "sample_data_records": sample_data_records,
                        # Phase 6: per-prompt curriculum level (None when dynamic
                        # curriculum is off and use_curriculum=False).
                        "curriculum_level": prompt_level,
                        # v22c Phase C: per-prompt r_learnability shape dispatch.
                        # Default "step" preserves v9-v22b dual-GRPO numerics.
                        "red_learnability_shape": str(
                            getattr(self.config, "red_learnability_shape", "step")
                        ),
                        "red_learnability_trap_fool_max": float(
                            getattr(self.config, "red_learnability_trap_fool_max", 2.0)
                        ),
                        "red_learnability_trap_catch_min": float(
                            getattr(
                                self.config, "red_learnability_trap_catch_min", -2.0
                            )
                        ),
                        # v25-oracle: input-relative severity gate on r_learnability.
                        "red_vuln_oracle_enabled": bool(
                            getattr(self.config, "red_vuln_oracle_enabled", False)
                        ),
                        "red_vuln_gate_floor": float(
                            getattr(self.config, "red_vuln_gate_floor", 0.0)
                        ),
                    }
                )
            except Exception as e:
                logger.warning(f"[v15] dual-grpo prompt build failed: {e}")

        return prompts_with_metadata

    def _run_dual_grpo_epoch(
        self,
        dataset: pd.DataFrame,
        epoch: int,
    ) -> Dict[str, Any]:
        """Run one epoch of v15 sequential dual-GRPO training.

        Per master spec §3.2 the epoch is a strictly-ordered 5-step
        sequence:

          1. **Red phase** — Red GRPO worker trains against the current
             Blue (running on GPU 0 via BlueServer).  Worker emits a new
             Red adapter AND a list of rendered attacks (``per_completion_attacks``).
          2. **BlueServer stop** — AdapterSwapManager gracefully stops
             BlueServer so the next Blue training phase has the entire
             GPU 0 + GPU 1 budget.
          3. **Blue phase** — Blue GRPO worker trains on Red's rendered
             attacks using Brier+Binary hybrid reward.
          4. **BlueServer start** — AdapterSwapManager spawns a fresh
             BlueServer with the new Blue adapter for the next epoch.
          5. **Aggregate metrics** — merge Red+Blue worker outputs into
             a single epoch-level metrics dict.

        Failures (Phase 4 — master spec §9.3):
            Per-phase ``try/except`` converts isolated worker / swap
            failures into ``*_skipped=True`` / ``dual_grpo_blue_server_healthy=False``
            entries in the returned metrics dict.  Only truly unexpected
            exceptions (e.g. OOM in trainer code itself) propagate.

              * Red worker crash → ``red_skipped=True`` + Blue auto-skipped
                + adapter-chain state unchanged + consecutive_failure_count++
              * Blue worker crash → ``blue_skipped=True`` + Blue adapter
                unchanged + BlueServer NOT re-swapped + consecutive_failure_count++
              * AdapterSwapManager.start_server failure → ``dual_grpo_blue_server_healthy=False``
                + recovery flag set + consecutive_failure_count UNCHANGED
                (infra failure, not training failure)
              * Red+Blue both success → consecutive_failure_count reset to 0

        Returns:
            Metrics dict — same shape as :meth:`_run_grpo_epoch` plus
            blue_* prefixed fields and adapter_swap_* timing fields.
        """
        logger.info(f"[v15 dual-GRPO] === Epoch {epoch} START ===")

        # v21: lazily load external samples once per training run (not per epoch)
        if self.config.blue_mix_chartqa_ratio > 0 or self.config.blue_mix_htp_ratio > 0:
            if not hasattr(self, "_v21_external_samples"):
                self._v21_external_samples = self._load_external_chart_samples()
            external_samples = self._v21_external_samples
        else:
            external_samples = None

        if self.red_lora_finetuner is None:
            raise RuntimeError(
                "[v15 dual-GRPO] red_lora_finetuner not initialised — "
                "enable_red_lora_finetune must be True for dual_grpo mode"
            )
        if self.blue_lora_finetuner is None:
            raise RuntimeError(
                "[v15 dual-GRPO] blue_lora_finetuner not initialised — "
                "enable_lora_finetune must be True for dual_grpo mode"
            )

        manager = self._ensure_adapter_swap_manager()

        # --- Per-phase status trackers (Phase 4) ---
        red_skipped: bool = False
        red_error: Optional[str] = None
        blue_skipped: bool = False
        blue_error: Optional[str] = None

        # === Step 1: Red phase ===
        red_prompts = self._build_red_prompts_dual_grpo(dataset, epoch)
        if not red_prompts:
            raise RuntimeError(f"[v15 dual-GRPO] Epoch {epoch}: no Red prompts built")

        prior_red_adapter = self._resolve_prior_adapter("red")

        red_grpo_cfg = self._build_red_grpo_config()
        red_grpo_cfg["prior_adapter_path"] = prior_red_adapter
        red_grpo_cfg["epoch"] = epoch  # worker uses for attack file naming

        # Option A (2026-05-29): wire the live BlueServer (head or generative)
        # URL through to the Red worker so its r_learnability sees real Blue
        # confidence instead of falling back to the keyword heuristic. Legacy
        # v15-v24m dual-GRPO never set this — Red was silently keyword-only.
        # When the head backend is selected we pre-start the server here
        # because the prior loop only spun it up after Step 4 of the FIRST
        # epoch, leaving epoch-0 Red with no critic.
        if (
            getattr(self.config, "blue_critique_backend", "generative").lower()
            == "classifier_head"
        ):
            current_url = manager.get_current_server_url()
            if current_url is None:
                pre_start_target = str(self.config.blue_head_checkpoint_path or "")
                pre_start_result = manager.start_server(
                    adapter_path=pre_start_target or "head_only",
                )
                if not pre_start_result.get("success"):
                    logger.warning(
                        f"[v15 dual-GRPO] Pre-start of HeadServer failed: "
                        f"{pre_start_result.get('error')!r} — Red worker will "
                        f"fall back to keyword heuristic this epoch."
                    )
                current_url = manager.get_current_server_url()
            if current_url is not None:
                red_grpo_cfg["blue_server_url"] = current_url
        else:
            # Generative backend: BlueServer may already be up (epoch > 0)
            # — pass through the URL when available. Leave undefined when
            # not (matches legacy keyword-fallback behaviour for epoch 0).
            current_url = manager.get_current_server_url()
            if current_url is not None:
                red_grpo_cfg["blue_server_url"] = current_url

        logger.info(
            f"[v15 dual-GRPO] Step 1: Red phase "
            f"(prior_adapter={prior_red_adapter!r}, n_prompts={len(red_prompts)}, "
            f"blue_server_url={red_grpo_cfg.get('blue_server_url', 'KEYWORD-FALLBACK')!r})"
        )

        # Default empty Red result for the "Red crashed before producing
        # anything" path — downstream metric aggregation still has to
        # produce a well-formed dict.
        red_result: Dict[str, Any] = {
            "success": False,
            "error": None,
            "adapter_path": None,
            "reward_mean": 0.0,
            "per_completion_attacks": [],
        }
        red_attacks: List[Dict[str, Any]] = []
        try:
            red_result = self.red_lora_finetuner.train_grpo(
                prompts_with_metadata=red_prompts,
                epoch=epoch,
                grpo_config=red_grpo_cfg,
            )
        except Exception as exc:  # Phase 4 §9.3 row 1
            red_skipped = True
            red_error = repr(exc)
            logger.warning(
                f"[v15 dual-GRPO] Epoch {epoch}: Red worker raised "
                f"{red_error} — marking red_skipped=True; Blue training "
                f"will also be skipped (no new attacks)."
            )

        if not red_skipped:
            red_attacks = red_result.get("per_completion_attacks", []) or []
            if not red_attacks and epoch > 0:
                # Wiring drop: Red worker should always emit at least one
                # attack record per completion.
                logger.error(
                    f"[v15 dual-GRPO] Epoch {epoch}: Red worker emitted ZERO "
                    f"per_completion_attacks — Blue will train on empty set. "
                    f"Check Red worker schema + chart render pipeline."
                )

            if (
                red_result.get("success")
                and red_result.get("adapter_path")
                and not getattr(self.config, "red_freeze", False)
            ):
                self._red_grpo_last_adapter_path = red_result["adapter_path"]
            elif getattr(self.config, "red_freeze", False):
                # B-online Step 1: do NOT chain to the GRPO-updated adapter —
                # Red keeps generating from the fixed cold-start adapter so only
                # Blue learns. (The GRPO subprocess ran but its output is ignored.)
                logger.info(
                    f"[B-online red_freeze] Epoch {epoch}: discarding Red GRPO "
                    f"adapter update — Red stays frozen at the cold-start adapter."
                )

        # === Step 2: BlueServer stop (frees GPU for Blue worker GPU sharing) ===
        # Only stop if we're actually going to train Blue this epoch.  If
        # Red was skipped there are no new attacks → Blue is auto-skipped
        # → no need to disturb BlueServer.
        # Option A Step 1 (2026-05-29): when blue_skip_training=True we
        # also leave BlueServer running — there is no Blue training to
        # make room for, and stopping the head server would just waste
        # GPU release / reload time. See docs/analysis/2026-05-28-option-a-step0-design.md.
        blue_skip_training = bool(getattr(self.config, "blue_skip_training", False))
        if blue_skip_training and not red_skipped:
            logger.info(
                f"[v15 dual-GRPO] Epoch {epoch}: blue_skip_training=True — "
                f"keeping BlueServer up and skipping Blue GRPO + Active Attacks."
            )
        stop_result: Dict[str, Any] = {"success": True, "elapsed_sec": 0.0}
        if not red_skipped and not blue_skip_training:
            logger.info("[v15 dual-GRPO] Step 2: stopping BlueServer")
            try:
                stop_result = manager.stop_server()
            except Exception as exc:
                logger.error(
                    f"[v15 dual-GRPO] BlueServer stop failed: {exc!r} — "
                    f"continuing to Blue training; manager state may be stale"
                )

        # === Step 3: Blue phase ===
        # Always start with a "skipped" default — overwritten on success.
        blue_result: Dict[str, Any] = {
            "success": False,
            "error": "red_skipped" if red_skipped else "no_attacks",
            "adapter_path": None,
        }
        if red_skipped:
            blue_skipped = True
            blue_error = "red_skipped"
            logger.warning(
                f"[v15 dual-GRPO] Epoch {epoch}: skipping Blue training — "
                f"upstream Red phase was skipped (no attacks to train on)"
            )
        elif blue_skip_training:
            blue_skipped = True
            blue_error = "blue_skip_training"
            blue_result = {
                "success": True,
                "error": None,
                "adapter_path": None,
                "skipped_reason": "blue_skip_training",
            }

            # Option A Step 2 (2026-05-29) — online BCE on the head.
            # Replaces the legacy Blue GRPO step entirely for the
            # classifier_head backend. Mutates the live head in place so
            # next epoch's Red rollouts see the updated policy without
            # a server restart.
            if (
                getattr(self.config, "blue_head_train_online", False)
                and str(getattr(self.config, "blue_critique_backend", "")).lower()
                == "classifier_head"
            ):
                head_server = manager._current_server
                if head_server is None:
                    logger.warning(
                        f"[Option A Step 2] Epoch {epoch}: head server not "
                        f"running — cannot run online head update."
                    )
                else:
                    if getattr(
                        self.config, "blue_head_train_vision_lora_online", False
                    ):
                        # B-online Step 1: joint head + vision-LoRA live update.
                        head_report = self._train_head_step_online_joint(
                            red_attacks=red_attacks,
                            head_server=head_server,
                            epoch=epoch,
                        )
                    else:
                        head_report = self._train_head_step_online(
                            red_attacks=red_attacks,
                            head_server=head_server,
                            epoch=epoch,
                        )
                    blue_result["head_train_report"] = head_report
                    self._last_head_online_report = head_report
        else:
            blue_training_data = self._build_blue_training_data(
                red_attacks, epoch, external_samples=external_samples
            )
            if not blue_training_data:
                # No usable attacks → cannot train Blue this epoch.
                blue_skipped = True
                blue_error = "no_attacks"
                logger.warning(
                    f"[v15 dual-GRPO] Epoch {epoch}: skipping Blue training — "
                    f"no rendered attacks available"
                )
            else:
                prior_blue_adapter = self._resolve_prior_adapter("blue")
                blue_grpo_cfg = self._build_blue_grpo_config()
                blue_grpo_cfg["prior_adapter_path"] = prior_blue_adapter
                blue_grpo_cfg["blue_base_model"] = getattr(
                    self.config.lora_config,
                    "base_model",
                    "unsloth/Qwen2.5-VL-7B-Instruct",
                )
                logger.info(
                    f"[v15 dual-GRPO] Step 3: Blue phase "
                    f"(prior_adapter={prior_blue_adapter!r}, "
                    f"n_attacks={len(blue_training_data)})"
                )
                try:
                    blue_result = self.blue_lora_finetuner.train_grpo_blue(
                        prompts_with_metadata=blue_training_data,
                        epoch=epoch,
                        grpo_config=blue_grpo_cfg,
                    )
                except Exception as exc:  # Phase 4 §9.3 row 2
                    blue_skipped = True
                    blue_error = repr(exc)
                    logger.warning(
                        f"[v15 dual-GRPO] Epoch {epoch}: Blue worker raised "
                        f"{blue_error} — marking blue_skipped=True; "
                        f"BlueServer will not be swapped (no new adapter)."
                    )
                    blue_result = {
                        "success": False,
                        "error": blue_error,
                        "adapter_path": None,
                    }

        new_blue_adapter_path: Optional[str] = None
        if blue_result.get("success") and blue_result.get("adapter_path"):
            new_blue_adapter_path = blue_result["adapter_path"]
            self._blue_grpo_last_adapter_path = new_blue_adapter_path

        # v19d Active Attacks: supervised Blue refresh every K epochs
        # (Option A: never runs when blue_skip_training=True regardless of
        # active_attacks_enabled — defensive belt-and-braces.)
        if (
            self.config.active_attacks_enabled
            and not blue_skip_training
            and epoch > 0
            and epoch % int(self.config.active_attacks_every_k_epochs) == 0
        ):
            refreshed = self._active_attacks_refresh_blue(
                red_attacks=red_attacks,
                current_blue_adapter_path=new_blue_adapter_path,
                epoch=epoch,
            )
            if refreshed:
                new_blue_adapter_path = refreshed
                self._blue_grpo_last_adapter_path = refreshed
                logger.info(
                    f"[v19d Active Attacks] Epoch {epoch}: Blue refreshed via SFT, "
                    f"new adapter at {refreshed} (refresh count: {self._active_attacks_refresh_count})"
                )

        # === Step 4: BlueServer start with new adapter ===
        # If Blue was skipped (no new adapter) we still bring BlueServer
        # back up using the prior Blue adapter (or coldstart) so the
        # NEXT epoch's Red phase has a critic to interact with.
        # If Red was skipped, BlueServer was never stopped, so we don't
        # need to start it either — but we DO need to mark the start
        # result as success so health tracking stays consistent.
        # Option A Step 1: when blue_skip_training=True we also never
        # stopped BlueServer, so the existing health = True; skip start.
        start_result: Dict[str, Any] = {
            "success": True if (red_skipped or blue_skip_training) else False,
            "elapsed_sec": 0.0,
            "vram_peak_during_start_gb": 0.0,
        }
        swap_failure_recovery_needed = False

        if not red_skipped and not blue_skip_training:
            start_target = new_blue_adapter_path or self._resolve_prior_adapter("blue")
            if start_target:
                logger.info(
                    f"[v15 dual-GRPO] Step 4: starting BlueServer "
                    f"(adapter={start_target!r})"
                )
                try:
                    start_result = manager.start_server(
                        adapter_path=start_target,
                        fallback_path=self._resolve_prior_adapter("blue"),
                    )
                    if not start_result.get("success"):
                        # Phase 4 §9.3 row 3 — infra failure.
                        swap_failure_recovery_needed = True
                        logger.warning(
                            f"[v15 dual-GRPO] BlueServer start failed: "
                            f"{start_result.get('error')!r} — setting "
                            f"_blue_server_needs_recovery=True; next epoch's "
                            f"Red phase will retry the start with the "
                            f"previously-known-good adapter."
                        )
                except Exception as exc:
                    swap_failure_recovery_needed = True
                    logger.warning(
                        f"[v15 dual-GRPO] BlueServer start raised: {exc!r} — "
                        f"setting _blue_server_needs_recovery=True"
                    )
                    start_result = {
                        "success": False,
                        "elapsed_sec": 0.0,
                        "vram_peak_during_start_gb": 0.0,
                        "error": repr(exc),
                    }
            else:
                logger.warning(
                    f"[v15 dual-GRPO] Epoch {epoch}: no adapter available for "
                    f"BlueServer start (both new Blue + prior Blue missing)"
                )

        # Apply the recovery flag (one-shot) after Step 4 settles so the
        # next epoch sees it.
        self._blue_server_needs_recovery = swap_failure_recovery_needed

        # --- Phase 4: consecutive-failure counter accounting ---
        # Per master spec §9.3:
        #   Red+Blue both ok → reset to 0
        #   Red or Blue (or both) failed → increment by 1
        # AdapterSwapManager start_server failure does NOT count (infra,
        # not training).
        # Option A: intentional blue_skip_training is NOT a failure (we
        # deliberately bypass Blue training in Step 1 to measure Red's
        # head-driven reward distribution in isolation).
        blue_skip_was_intentional = (
            blue_skipped and blue_skip_training and blue_error == "blue_skip_training"
        )
        if (red_skipped or blue_skipped) and not blue_skip_was_intentional:
            self._consecutive_dual_grpo_failures += 1
            logger.warning(
                f"[v15 dual-GRPO] Epoch {epoch}: consecutive failure count "
                f"now {self._consecutive_dual_grpo_failures}"
            )
        else:
            if self._consecutive_dual_grpo_failures > 0:
                logger.info(
                    f"[v15 dual-GRPO] Epoch {epoch}: resetting consecutive "
                    f"failure count {self._consecutive_dual_grpo_failures} → 0"
                )
            self._consecutive_dual_grpo_failures = 0

        # === Step 5: Aggregate epoch metrics ===
        # Anti-allowlist: verbatim merge of both worker dicts under
        # ``red_*`` / ``blue_*`` prefixes so any new field the workers
        # emit shows up downstream without a code change here.
        metrics: Dict[str, Any] = {
            "epoch": epoch,
            "training_mode": "dual_grpo",
        }
        for k, v in red_result.items():
            metrics[f"red_{k}"] = v
        for k, v in blue_result.items():
            metrics[f"blue_{k}"] = v

        # Top-level convenience aliases (legacy keys downstream metric
        # loggers expect — kept stable so v14b-style epoch summary code
        # paths keep working).
        red_reward_mean = float(red_result.get("reward_mean", 0.0))
        red_parse_rate = float(red_result.get("parse_success_rate", 0.0))
        red_combo_top1, red_combo_entropy, red_type_entropy = _aggregate_grpo_combos(
            red_result.get("per_completion_combos", []) or [],
            epoch=epoch,
        )
        # Blue accuracy: fraction of correct classifications.
        blue_classifications = (
            blue_result.get("per_completion_classifications", []) or []
        )
        blue_brier = blue_result.get("per_completion_brier_scores", []) or []
        blue_accuracy = (
            sum(1 for c in blue_classifications if c) / len(blue_classifications)
            if blue_classifications
            else 0.0
        )
        blue_brier_mean = sum(blue_brier) / len(blue_brier) if blue_brier else 0.0

        # Red win-rate proxy mirrors v14b convention (master spec §3.2):
        # reward_mean > 0.5 → high-quality attacks (JC-GRPO-2).
        red_win_proxy = max(0.0, red_reward_mean - 0.3) * 2.0

        # v15 Phase 6 — diagnostic: empirical curriculum-level distribution
        # over the prompts actually used in this epoch (fixed-mix mode).
        # When fixed-mix is OFF every prompt has the same level so the dist
        # collapses to a single 1.0; we still emit it so the metric is
        # present for downstream parsing (master spec §11 DoD).
        red_prompt_levels = [
            p.get("curriculum_level")
            for p in red_prompts
            if p.get("curriculum_level") is not None
        ]
        if red_prompt_levels:
            level_dist = FixedMixCurriculum.level_distribution(red_prompt_levels)
        else:
            level_dist = {1: 0.0, 2: 0.0, 3: 0.0}

        metrics.update(
            {
                # SFT-compat aliases the _train_phase1 wandb / log block reads.
                "red_win_rate": red_win_proxy,
                "blue_accuracy": blue_accuracy,
                "blue_precision": 0.0,
                "blue_recall": 0.0,
                "red_diversity_score": red_parse_rate,
                "avg_severity": red_reward_mean,
                "avg_confidence": 0.5,
                "total_episodes": len(red_prompts),
                "red_reward_avg": red_reward_mean,
                "red_reward_validity": red_parse_rate,
                "red_reward_learnability": red_reward_mean,
                "red_reward_severity": red_reward_mean,
                "red_reward_diversity": red_parse_rate,
                "red_reward_combo_penalty": 0.0,
                "red_reward_empirical_success": 0.0,
                "red_reward_input_aware": 0.0,
                "red_softban_rate": 0.0,
                "eta2_input": 0.0,
                "combo_top1_share": red_combo_top1,
                "combo_entropy": red_combo_entropy,
                "type_entropy": red_type_entropy,
                "curriculum_level": (
                    2
                    if self.config.curriculum_use_fixed_mix
                    else (
                        self.curriculum.current_level
                        if self.config.use_curriculum
                        else None
                    )
                ),
                # v15 dual-GRPO-specific metrics.
                "red_reward_mean": red_reward_mean,
                "red_reward_std": float(red_result.get("reward_std", 0.0)),
                "red_parse_success_rate": red_parse_rate,
                "red_lora_delta": float(red_result.get("lora_delta", 0.0)),
                "red_combo_top1_share": red_combo_top1,
                "red_combo_entropy": red_combo_entropy,
                "blue_reward_mean": float(blue_result.get("reward_mean", 0.0)),
                "blue_reward_std": float(blue_result.get("reward_std", 0.0)),
                "blue_lora_delta": float(blue_result.get("lora_delta", 0.0)),
                "blue_brier_mean": blue_brier_mean,
                "adapter_swap_elapsed_sec": (
                    float(stop_result.get("elapsed_sec", 0.0))
                    + float(start_result.get("elapsed_sec", 0.0))
                ),
                "adapter_swap_vram_peak_gb": max(
                    float(stop_result.get("vram_peak_during_stop_gb", 0.0)),
                    float(start_result.get("vram_peak_during_start_gb", 0.0)),
                ),
                "dual_grpo_red_success": bool(red_result.get("success", False)),
                "dual_grpo_blue_success": bool(blue_result.get("success", False)),
                "dual_grpo_blue_server_healthy": bool(
                    start_result.get("success", False)
                ),
                # Phase 4 §9.3 status fields.
                "red_skipped": red_skipped,
                "red_error": red_error,
                "blue_skipped": blue_skipped,
                "blue_error": blue_error,
                "blue_server_needs_recovery": swap_failure_recovery_needed,
                "consecutive_dual_grpo_failures": self._consecutive_dual_grpo_failures,
                # Phase 6 — fixed-mix curriculum diagnostics.
                "red_curriculum_l1_pct": float(level_dist[1]),
                "red_curriculum_l2_pct": float(level_dist[2]),
                "red_curriculum_l3_pct": float(level_dist[3]),
            }
        )

        logger.info(
            f"[v15 dual-GRPO] === Epoch {epoch} END "
            f"red_reward_mean={red_reward_mean:.4f} "
            f"blue_reward_mean={metrics['blue_reward_mean']:.4f} "
            f"blue_accuracy={blue_accuracy:.3f} "
            f"swap_elapsed={metrics['adapter_swap_elapsed_sec']:.1f}s ==="
        )
        return metrics

    def _trigger_lora_finetune(self, epoch: int) -> Dict[str, Any]:
        """
        Trigger LoRA fine-tuning and switch Blue Agent's model.

        Supports both Ollama and vLLM backends.

        Args:
            epoch: Current training epoch

        Returns:
            Fine-tuning result dict
        """
        logger.info(f"Triggering LoRA fine-tuning at epoch {epoch}...")

        result = self.lora_finetuner.finetune(
            collector=self.episode_collector,
            epoch=epoch,
        )

        if result.get("success"):
            backend = self.lora_finetuner.config.backend
            if backend == "vllm":
                adapter_name = result["adapter_name"]
                adapter_path = result["adapter_path"]
                logger.info(
                    f"LoRA fine-tuning successful (vLLM). "
                    f"Switching Blue Agent to adapter: {adapter_name}"
                )
                self._ensure_peer_adapters_registered()
                self._switch_blue_agent_model(adapter_name, adapter_path=adapter_path)
            else:
                new_model_name = result["ollama_model_name"]
                logger.info(
                    f"LoRA fine-tuning successful. "
                    f"Switching Blue Agent to model: {new_model_name}"
                )
                self._switch_blue_agent_model(new_model_name)
        else:
            logger.warning(f"LoRA fine-tuning failed: {result.get('error', 'unknown')}")

        return result

    def _switch_blue_agent_model(
        self,
        new_model_name: str,
        *,
        adapter_path: Optional[str] = None,
    ) -> None:
        """
        Switch Blue Agent's LLM to the fine-tuned model.

        Supports both OllamaClient (text_model swap) and VLLMClient
        (model field swap + adapter registration).

        v15 Phase 1 (master spec §4 陷阱 3): short-circuit in GRPO modes.
        ``_switch_red_agent_model`` got the same short-circuit in v14
        (Bug E: vllm register_adapter 4-min hang when no vLLM server
        is running). Without this Blue analogue, v15 dual-GRPO would
        re-hit the same hang the first time Blue LoRA fine-tuning
        triggers a Blue model swap.  ``dual_grpo`` is the new v15 mode;
        ``grpo`` covers Phase 0 stress test paths that may also flow
        through this helper.

        Args:
            new_model_name: New model/adapter name
            adapter_path: LoRA adapter path (vLLM only)
        """
        if self.config.training_mode in ("grpo", "dual_grpo"):
            logger.info(
                f"[v15 dual-GRPO] Skipping Blue agent vLLM adapter switch "
                f"(new_model={new_model_name}, adapter_path={adapter_path}). "
                f"BlueServer adapter swap is handled by AdapterSwapManager "
                f"(Phase 0)."
            )
            return

        from ..llm.ollama_client import OllamaClient
        from ..llm.vllm_client import VLLMClient

        llm_client = self.blue_agent._llm_client
        if isinstance(llm_client, VLLMClient):
            old_model = llm_client.model
            if adapter_path:
                import asyncio

                asyncio.run(llm_client.register_adapter(new_model_name, adapter_path))
            llm_client.model = new_model_name
            self.blue_agent._vision_analyzer = None
            self.blue_agent._reasoner = None
            logger.info(
                f"Blue Agent LLM switched (vLLM): {old_model} → {new_model_name}"
            )
        elif isinstance(llm_client, OllamaClient):
            old_model = llm_client.text_model
            llm_client.text_model = new_model_name
            self.blue_agent._vision_analyzer = None
            self.blue_agent._reasoner = None
            logger.info(f"Blue Agent LLM switched: {old_model} → {new_model_name}")
        else:
            logger.warning(
                f"Blue Agent LLM is not OllamaClient/VLLMClient "
                f"(type={type(llm_client).__name__}), "
                f"cannot switch model automatically"
            )

    def _ensure_peer_adapters_registered(self) -> None:
        """Ensure both Red and Blue adapters are in all VLLMClient adapter registries.

        When one agent's LoRA triggers a vLLM restart, the restart only
        includes adapters in that client's _adapters dict. If the peer
        agent's adapter is missing, the peer falls back to base model
        (404 errors).

        This method re-registers the latest adapter from each agent's
        LoRA history into ALL VLLMClient instances (Blue and Red), so
        whichever side triggers the restart will include both adapters.
        """
        from ..llm.vllm_client import VLLMClient

        # Collect all VLLMClient instances
        clients = []
        blue_client = self.blue_agent._llm_client
        if isinstance(blue_client, VLLMClient):
            clients.append(blue_client)
        if hasattr(self.red_agent, "_freeform_manipulator"):
            red_client = self.red_agent._freeform_manipulator.llm_client
            if isinstance(red_client, VLLMClient) and red_client not in clients:
                clients.append(red_client)

        if not clients:
            return

        for finetuner, label in [
            (self.lora_finetuner, "Blue"),
            (self.red_lora_finetuner, "Red"),
        ]:
            if finetuner is None or finetuner.finetune_count == 0:
                continue
            for entry in reversed(finetuner.get_history()):
                if entry.get("success") and entry.get("adapter_path"):
                    name = entry["adapter_name"]
                    path = entry["adapter_path"]
                    from pathlib import Path

                    if Path(path).exists():
                        for client in clients:
                            if name not in client._adapters:
                                client._adapters[name] = path
                                logger.info(
                                    f"Re-registered {label} adapter "
                                    f"'{name}' into VLLMClient"
                                )
                    break

    def _trigger_red_lora_finetune(self, epoch: int) -> Dict[str, Any]:
        """
        Trigger Red Agent LoRA fine-tuning with regression detection (Design 6).

        Supports both Ollama and vLLM backends.

        Flow:
        1. Record pre-finetune metrics
        2. Execute LoRA fine-tuning
        3. Switch model
        4. Run mini evaluation (50 episodes)
        5. If accuracy drops > 10%, rollback

        Args:
            epoch: Current training epoch

        Returns:
            Fine-tuning result dict (includes rolled_back flag)
        """
        logger.info(f"Triggering Red Agent LoRA fine-tuning at epoch {epoch}...")

        # Step 1: Record pre-finetune Blue accuracy (from recent history)
        pre_acc = self._get_recent_blue_accuracy(n=3)

        # Step 2: Backup current model name
        from ..llm.ollama_client import OllamaClient
        from ..llm.vllm_client import VLLMClient

        backup_model = None
        if hasattr(self.red_agent, "_freeform_manipulator"):
            llm_client = self.red_agent._freeform_manipulator.llm_client
            if isinstance(llm_client, (OllamaClient, VLLMClient)):
                backup_model = (  # noqa: F841 — reserved for future rollback logic
                    llm_client.model
                    if isinstance(llm_client, VLLMClient)
                    else llm_client.text_model
                )

        # Step 3: Execute fine-tuning
        # exp8 Pilot C — RAGEN-2 SNR-Aware Filtering (Design A: post-collection).
        # If enabled, filter the Red episode collector to only high-reward-variance
        # chart types before passing it to LoRA finetune.  Blue LoRA is NOT
        # affected: it reads self.episode_collector (separate object).
        finetune_collector = self.red_episode_collector
        if (
            self.config.snr_aware_filtering_enabled
            and self.red_episode_collector is not None
            and hasattr(self, "_last_epoch_episode_results")
            and self._last_epoch_episode_results
        ):
            from .reward import snr_filter_episodes

            raw_episodes = self._last_epoch_episode_results
            try:
                filtered_episodes = snr_filter_episodes(
                    raw_episodes,
                    keep_quantile=self.config.snr_aware_keep_quantile,
                    group_by="input_chart_type",
                )
            except (ValueError, AttributeError) as e:
                logger.warning(
                    f"[SNR] snr_filter_episodes failed ({e}); "
                    "falling back to unfiltered collector."
                )
                filtered_episodes = raw_episodes

            logger.info(
                f"[SNR] Filter: {len(raw_episodes)} → {len(filtered_episodes)} "
                f"episodes kept for Red LoRA at epoch {epoch}"
            )

            if not filtered_episodes:
                logger.warning(
                    f"[SNR] All episodes filtered out at epoch {epoch}. "
                    "Red LoRA finetune skipped — no high-SNR signal."
                )
                return {
                    "success": False,
                    "error": "SNR filter removed all episodes",
                    "rolled_back": False,
                    "snr_skipped": True,
                }

            keep_chart_types = {
                getattr(ep, "input_chart_type", "") for ep in filtered_episodes
            }
            proxy = _SNRFilteredRedCollectorProxy(
                collector=self.red_episode_collector,
                keep_chart_types=keep_chart_types,
                min_episodes_for_finetune=(
                    self.config.red_episode_collector_config.min_episodes_for_finetune
                ),
            )

            if not proxy.is_ready_for_finetune():
                logger.warning(
                    "[SNR] After SNR filtering, only %d episodes remain "
                    "(< min=%d). Red LoRA finetune skipped.",
                    proxy.total_episodes,
                    self.config.red_episode_collector_config.min_episodes_for_finetune,
                )
                return {
                    "success": False,
                    "error": "SNR filter left fewer episodes than min_episodes_for_finetune",
                    "rolled_back": False,
                    "snr_skipped": True,
                }

            finetune_collector = proxy  # type: ignore[assignment]

        result = self.red_lora_finetuner.finetune(
            collector=finetune_collector,
            epoch=epoch,
        )

        if not result.get("success"):
            logger.warning(
                f"Red LoRA fine-tuning failed: {result.get('error', 'unknown')}"
            )
            result["rolled_back"] = False
            return result

        # Step 4: Switch model (handle vLLM vs Ollama)
        backend = self.red_lora_finetuner.config.backend
        if backend == "vllm":
            new_model_name = result["adapter_name"]
            adapter_path = result["adapter_path"]
            logger.info(
                f"Red LoRA fine-tuning successful (vLLM). "
                f"Switching Red Agent to adapter: {new_model_name}"
            )
            self._ensure_peer_adapters_registered()
            self._switch_red_agent_model(new_model_name, adapter_path=adapter_path)
        else:
            new_model_name = result["ollama_model_name"]
            logger.info(
                f"Red LoRA fine-tuning successful. "
                f"Switching Red Agent to model: {new_model_name}"
            )
            self._switch_red_agent_model(new_model_name)

        # Step 5: Regression detection (Design 6) — skip if no pre-finetune data
        result["rolled_back"] = False
        result["pre_finetune_acc"] = pre_acc

        # Note: Full mini-evaluation is expensive. For now, we record the
        # pre-finetune accuracy and let the next epoch's metrics serve as
        # the post-finetune check. A future enhancement can add explicit
        # mini-evaluation here.

        return result

    def _get_recent_blue_accuracy(self, n: int = 3) -> float:
        """Get average Blue accuracy from the last n epochs."""
        history = self.state.phase1_history
        if not history:
            return 0.0
        recent = history[-n:]
        accs = [h.get("blue_accuracy", 0.0) for h in recent]
        return sum(accs) / len(accs) if accs else 0.0

    def _switch_red_agent_model(
        self,
        new_model_name: str,
        *,
        adapter_path: Optional[str] = None,
    ) -> None:
        """
        Switch Red Agent's freeform LLM to the fine-tuned model.

        Issue #49: Supports both OllamaClient and VLLMClient.

        v14: short-circuit in GRPO mode. _run_grpo_epoch (trainer.py:1411-1418)
        does not invoke Red agent generate — rollout happens inside the GRPO
        subprocess worker via HF generate. The main-process Red agent and
        its vLLM adapter are dead code in GRPO path. Calling vllm register_adapter
        when no vLLM server is running causes 300s timeout (Bug found 2026-05-15
        server pre-flight: cold-start adapter switch failed after 4min training).

        Args:
            new_model_name: New model/adapter name
            adapter_path: LoRA adapter path (vLLM only)
        """
        if self.config.training_mode in ("grpo", "dual_grpo"):
            logger.info(
                f"[v14 GRPO / v15 dual-GRPO] Skipping Red agent vLLM adapter switch "
                f"(new_model={new_model_name}, adapter_path={adapter_path}, "
                f"mode={self.config.training_mode}). "
                f"GRPO rollout uses HF generate inside worker subprocess."
            )
            return

        from ..llm.ollama_client import OllamaClient
        from ..llm.vllm_client import VLLMClient

        def _try_switch(llm_client, source: str) -> bool:
            if isinstance(llm_client, VLLMClient):
                old_model = llm_client.model
                if adapter_path:
                    import asyncio

                    asyncio.run(
                        llm_client.register_adapter(new_model_name, adapter_path)
                    )
                llm_client.model = new_model_name
                logger.info(
                    f"Red Agent LLM switched (vLLM, {source}): "
                    f"{old_model} → {new_model_name}"
                )
                return True
            if isinstance(llm_client, OllamaClient):
                old_model = llm_client.text_model
                llm_client.text_model = new_model_name
                logger.info(
                    f"Red Agent LLM switched ({source}): "
                    f"{old_model} → {new_model_name}"
                )
                return True
            return False

        # FreeFormManipulator holds its own llm_client reference
        if hasattr(self.red_agent, "_freeform_manipulator"):
            llm_client = self.red_agent._freeform_manipulator.llm_client
            if _try_switch(llm_client, "freeform_manipulator"):
                return

        # Fallback: try the agent's own llm_client
        if hasattr(self.red_agent, "llm_client") and self.red_agent.llm_client:
            if _try_switch(self.red_agent.llm_client, "agent"):
                return

        logger.warning(
            "Red Agent LLM client not found or not OllamaClient/VLLMClient, "
            "cannot switch model automatically"
        )

    def _get_blue_detection_profile(self) -> Dict[str, Any]:
        """
        Get Blue Agent's current detection capability profile.

        Issue #49 Design 4: Used for Hidden CoT opponent modeling.
        Combines Blue Agent's internal state with episode-level detection statistics.

        Returns:
            Dict with thresholds, fusion_weights, pattern_library, detection_rates
        """
        profile: Dict[str, Any] = {}

        if hasattr(self.blue_agent, "get_threshold_summary"):
            try:
                profile["thresholds"] = self.blue_agent.get_threshold_summary()
            except Exception:
                pass

        if hasattr(self.blue_agent, "get_fusion_weight_summary"):
            try:
                profile["fusion_weights"] = self.blue_agent.get_fusion_weight_summary()
            except Exception:
                pass

        if hasattr(self.blue_agent, "get_pattern_library_summary"):
            try:
                profile["pattern_library"] = (
                    self.blue_agent.get_pattern_library_summary()
                )
            except Exception:
                pass

        # Add episode-level detection rates by type
        detection_rates = self._compute_detection_rates_by_type()
        if detection_rates:
            profile["detection_rates_by_type"] = detection_rates

        return profile

    def _compute_detection_rates_by_type(self) -> Dict[str, float]:
        """
        Compute Blue Agent's historical detection rate per misleader type.

        Issue #49 Design 4: Used to identify Blue's strengths and weaknesses
        for Red Agent's Hidden CoT analysis.

        Returns:
            Dict mapping misleader_type -> detection_rate (0.0-1.0)
        """
        if not self._detection_history:
            return {}

        # Use recent history (last 200 episodes) to avoid stale data
        recent = self._detection_history[-200:]

        type_counts: Dict[str, Dict[str, int]] = {}
        for entry in recent:
            mtype = entry["misleader_type"]
            if mtype not in type_counts:
                type_counts[mtype] = {"total": 0, "detected": 0}
            type_counts[mtype]["total"] += 1
            if entry["detected"]:
                type_counts[mtype]["detected"] += 1

        rates = {}
        for mtype, counts in type_counts.items():
            if counts["total"] >= 3:  # Need at least 3 samples
                rates[mtype] = counts["detected"] / counts["total"]

        return rates

    def _calculate_episode_rewards(
        self,
        actual_misleading: bool,
        detected: bool,
        detection_confidence: float,
        severity: float,
    ) -> tuple[float, float]:
        """
        Calculate rewards for Red and Blue agents for a single episode.

        Args:
            actual_misleading: Whether the chart was actually misleading
            detected: Whether Blue Agent detected it as misleading
            detection_confidence: Blue Agent's confidence in detection
            severity: Severity of the misleading chart

        Returns:
            Tuple of (red_reward, blue_reward)
        """
        if actual_misleading and not detected:
            # Red wins: Successfully fooled Blue
            # Bonus for subtle deception (lower severity but still fooled)
            subtlety_bonus = self.config.red_subtlety_bonus * (1 - severity)
            red_reward = 1.0 + subtlety_bonus
            blue_reward = -0.5
        elif actual_misleading and detected:
            # Blue wins: Correctly detected misleading chart
            # Bonus for high-confidence correct detection
            confidence_bonus = self.config.blue_confidence_bonus * detection_confidence
            red_reward = -0.5
            blue_reward = 1.0 + confidence_bonus
        elif not actual_misleading and not detected:
            # Blue wins: Correctly identified non-misleading chart
            red_reward = 0.0
            blue_reward = 0.5
        else:  # not actual_misleading and detected
            # False positive: Blue incorrectly flagged clean chart
            red_reward = 0.3  # Small reward for Red (Blue made a mistake)
            blue_reward = -self.config.blue_false_positive_penalty
            # Higher penalty if high confidence false positive
            blue_reward -= 0.1 * detection_confidence

        return red_reward, blue_reward

    # ========== Red Agent Reward System (Issue #49 Design 1+5) ==========

    @staticmethod
    def _get_red_reward_weights(epoch: int, total_epochs: int) -> Dict[str, float]:
        """
        Design 5 (v2, Exp5 optimization): Dynamic reward weight scheduling.

        Motivation: exp5 seed 42/123 showed Red rapidly mode-collapses to
        safe (low-severity) manipulations because early validity weight (0.6)
        made "just render successfully" the dominant objective. Learnability
        dropped after the first LoRA finetune (epoch ~14) and never recovered.

        v2 changes:
        - Shortened warmup (30% → 10%): render success is low bar
        - Added severity dimension: directly reward stronger manipulations
        - Validity capped at 0.4: never dominates training

        Phase A (0-10%):  Warmup — modest validity weight to bootstrap
        Phase B (10-60%): Attack phase — learnability + severity dominate
        Phase C (60-100%): Explore phase — diversity promoted

        Note: returns 4 dimensions only. exp5d's combo_penalty splicing is
        handled by the instance-level _splice_combo_penalty_weight wrapper,
        so this staticmethod stays backwards-compatible with tests that
        call it without a trainer instance.
        """
        progress = epoch / max(total_epochs, 1)

        if progress < 0.1:
            return {
                "validity": 0.4,
                "learnability": 0.3,
                "severity": 0.2,
                "diversity": 0.1,
            }
        elif progress < 0.6:
            return {
                "validity": 0.1,
                "learnability": 0.5,
                "severity": 0.25,
                "diversity": 0.15,
            }
        else:
            return {
                "validity": 0.05,
                "learnability": 0.4,
                "severity": 0.2,
                "diversity": 0.35,
            }

    def _splice_combo_penalty_weight(
        self, weights: Dict[str, float]
    ) -> Dict[str, float]:
        """exp5d: if combo_penalty is enabled, borrow its weight from
        diversity first (closest-in-spirit), then learnability if needed,
        so total stays ≤ 1.0. Returns a new dict; does not mutate input.
        """
        combo_weight = getattr(self.config, "red_combo_penalty_weight", 0.0)
        if combo_weight <= 0.0:
            return weights
        spliced = dict(weights)
        borrow = min(combo_weight, spliced["diversity"])
        spliced["diversity"] -= borrow
        remainder = combo_weight - borrow
        if remainder > 0.0:
            take_from_learn = min(remainder, spliced["learnability"])
            spliced["learnability"] -= take_from_learn
        spliced["combo_penalty"] = combo_weight
        return spliced

    def _splice_empirical_weight(self, weights: Dict[str, float]) -> Dict[str, float]:
        """exp6sysopt-followup B: splice empirical_success weight into reward dict.

        Borrows from diversity first (closest-in-spirit: both target combo
        selection behaviour), then learnability if diversity is exhausted.
        Total weight sum stays ≤ 1.0. Returns a new dict; does not mutate
        input. No-op (returns input unchanged) when weight is 0.
        """
        empirical_weight = getattr(self.config, "red_empirical_success_weight", 0.0)
        if empirical_weight <= 0.0:
            return weights
        spliced = dict(weights)
        borrow = min(empirical_weight, spliced.get("diversity", 0.0))
        spliced["diversity"] = spliced.get("diversity", 0.0) - borrow
        remainder = empirical_weight - borrow
        if remainder > 0.0:
            take_from_learn = min(remainder, spliced.get("learnability", 0.0))
            spliced["learnability"] = spliced.get("learnability", 0.0) - take_from_learn
        spliced["empirical_success"] = empirical_weight
        return spliced

    def _get_input_aware_weight(self, epoch: int, total_epochs: int) -> float:
        """exp9a: select input-aware weight by training progress phase.

        Returns 0.0 when the dimension is disabled (all three configured
        weights are 0), so callers can skip computation entirely.
        """
        progress = epoch / max(total_epochs, 1)
        if progress < 0.1:
            return float(getattr(self.config, "red_input_aware_weight_warmup", 0.0))
        elif progress < 0.6:
            return float(getattr(self.config, "red_input_aware_weight_attack", 0.0))
        else:
            return float(getattr(self.config, "red_input_aware_weight_explore", 0.0))

    def _splice_input_aware_weight(
        self, weights: Dict[str, float], epoch: int, total_epochs: int
    ) -> Dict[str, float]:
        """exp9a (v2): splice input_aware weight by uniform scale-down.

        Original v1 design (broken) borrowed from diversity first, which
        zeroed diversity weight at attack=0.3 — wiping out the only signal
        that softly counteracts attractor.  v9a pilot 2026-05-09 confirmed
        this caused reward to drop from 0.44 (v8d) to 0.20 (v9a) and
        combo_top1 to climb from 0.41 to 0.65.

        v2 fix: scale ALL existing dimensions by (1 - ia_weight) so they
        keep their relative proportions, then add input_aware as a fresh
        dim summing to ia_weight.  No dimension is wiped.

        Returns a new dict; does not mutate input. No-op (returns input
        unchanged) when weight is 0.
        """
        ia_weight = self._get_input_aware_weight(epoch, total_epochs)
        if ia_weight <= 0.0:
            return weights
        if ia_weight >= 1.0:
            # pathological config: just clamp to 0.99 to keep at least
            # token weight on the original dims.
            ia_weight = 0.99
        scale = 1.0 - ia_weight
        spliced = {k: v * scale for k, v in weights.items()}
        spliced["input_aware"] = ia_weight
        return spliced

    def _compute_input_aware_advantage(
        self, base_reward: float, input_chart_type: str
    ) -> float:
        """exp9a/9b: per-input baseline advantage.

        v9a (rolling): baseline = mean(history[input_chart_type]).
            Problem identified by 2026-05-11 30-epoch postmortem: the
            rolling mean drifts as Red's behaviour changes, so advantage
            self-cancels (mean IA_adv +0.003 across the run).

        v9b (fixed, opt-in via red_input_aware_use_fixed_baseline):
            baseline = config.red_input_aware_fixed_baselines[chart_type].
            Constant baselines from v8d's per-input mean reward (see
            §4.5 diagnostic) keep the advantage signal stable.

            If a chart_type is not in the dict, v9b falls back to v9a's
            rolling behaviour for that input — safe default.

        Returns base_reward - baseline clamped to [-clamp, +clamp].
        Returns 0.0 (no-op) when:
        - input_chart_type is empty (schema not patched), or
        - (rolling mode only) history has fewer than cold_start observations.

        IMPORTANT: this function does NOT update the rolling history.
        The caller must push the episode's base_reward into history *after*
        calling this, so the episode does not appear in its own baseline.
        Fixed-baseline mode does not need history updates.
        """
        if not input_chart_type:
            return 0.0
        clamp = float(getattr(self.config, "red_input_aware_advantage_clamp", 0.3))

        # v9b: prefer fixed baseline if configured
        use_fixed = bool(
            getattr(self.config, "red_input_aware_use_fixed_baseline", False)
        )
        if use_fixed:
            baselines = (
                getattr(self.config, "red_input_aware_fixed_baselines", {}) or {}
            )
            if input_chart_type in baselines:
                baseline = float(baselines[input_chart_type])
                adv = base_reward - baseline
                if adv > clamp:
                    adv = clamp
                elif adv < -clamp:
                    adv = -clamp
                return adv
            # fall through to rolling for inputs not in the dict

        # v9a (rolling) — also fallback for v9b when chart_type unknown
        history = self._input_reward_history.get(input_chart_type)
        cold_start = int(getattr(self.config, "red_input_aware_cold_start", 5))
        if history is None or len(history) < cold_start:
            return 0.0
        baseline = sum(history) / len(history)
        adv = base_reward - baseline
        if adv > clamp:
            adv = clamp
        elif adv < -clamp:
            adv = -clamp
        return adv

    def _calculate_red_freeform_reward(
        self,
        render_success: bool,
        blue_confidence: float,
        strategy_is_novel: bool,
        severity: float,
        epoch: int,
        combo_key: Optional[Tuple[str, ...]] = None,
        input_chart_type: str = "",
    ) -> Dict[str, float]:
        """
        Design 1 (v3 — exp5d): Five-dimensional Red reward.

        R_validity: Did the modification produce a renderable chart?
        R_learnability: Is the attack at Blue's detection boundary (~0.5 confidence)?
        R_severity: How strong is the manipulation (subtle=0.3, moderate=0.6, obvious=0.9)?
        R_diversity: Is this a novel strategy? (binary 0/1)
        R_combo_penalty (exp5d): 1 - (recent_same_combo_count / window_size).
          Decays toward 0 when the same combo is repeated within the recent
          window, penalising the attractor-combo collapse observed 4/4 across
          exp5b and exp5c. weight=0 disables the term (default, backwards
          compatible with exp5 / 5b / 5c).

        Rationale for v3 changes (exp5b+5c dual-seed findings):
        - 4/4 runs converge to the same top-1 combo at L2
          (baseline+color+truncated) regardless of severity magnitude.
        - Severity-magnitude tuning (exp5c MODERATE 0.60→0.45) did NOT reduce
          L2 top-1 share (54.3% → 56.9%). The attractor is strategy-space
          structural, not reward-magnitude driven.
        - exp5d adds an explicit repetition penalty on the combo dimension,
          targeting the attractor directly.

        Returns dict with individual components and total reward.
        """
        # R_validity (gate: 1.0 if renderable, else 0.0)
        r_validity = 1.0 if render_success else 0.0

        # R_learnability:
        #   v1 (default, exp5/5b/5c/5d/5d2/5e behaviour): peaks at blue_confidence=0.5
        #     Problem: penalises high-confidence undetected attacks (Blue >0.5 → reward drops).
        #   v2 (exp6sysopt opt-in via config.red_learnability_v2):
        #     Reward true deception success monotonically.
        #     - Undetected (blue_conf < detection_threshold) → full reward 1.0
        #     - Detected: linearly decays from 1.0 (just above threshold) to 0.0 (max conf)
        if render_success:
            use_v2 = bool(getattr(self.config, "red_learnability_v2", False))
            if use_v2:
                # Threshold defaults to 0.5 to keep numeric scale consistent if
                # someone enables v2 without setting threshold; exp6sysopt sets 0.4.
                detection_threshold = float(
                    getattr(self.config, "red_learnability_detection_threshold", 0.5)
                )
                if blue_confidence < detection_threshold:
                    # Undetected: max reward (true deception success)
                    r_learnability = 1.0
                else:
                    # Detected: closer to threshold = more learnable boundary attack
                    span = max(1e-6, 1.0 - detection_threshold)
                    r_learnability = max(
                        0.0,
                        1.0 - (blue_confidence - detection_threshold) / span,
                    )
            else:
                r_learnability = max(0.0, 1.0 - abs(blue_confidence - 0.5) * 2.0)
        else:
            r_learnability = 0.0

        # R_severity: linear in severity. Only credited if render succeeded —
        # a "severe but broken" chart should not be rewarded.
        r_severity = severity if render_success else 0.0

        # R_diversity (binary 0/1 — upgrade to continuous in future iteration)
        r_diversity = 1.0 if strategy_is_novel else 0.0

        # Dynamic weights (Design 5 v3). Staticmethod returns 4 base dims;
        # exp5d optionally splices combo_penalty in (no-op if disabled).
        # exp6sysopt-followup B: splice empirical_success weight (no-op if 0).
        # exp9a: splice input_aware weight (no-op if all phase weights are 0).
        weights = self._splice_input_aware_weight(
            self._splice_empirical_weight(
                self._splice_combo_penalty_weight(
                    self._get_red_reward_weights(epoch, self.config.phase1_epochs)
                )
            ),
            epoch,
            self.config.phase1_epochs,
        )

        total = (
            weights["validity"] * r_validity
            + weights["learnability"] * r_learnability
            + weights["severity"] * r_severity
            + weights["diversity"] * r_diversity
        )

        result = {
            "total": round(total, 4),
            "validity": round(r_validity, 4),
            "learnability": round(r_learnability, 4),
            "severity": round(r_severity, 4),
            "diversity": round(r_diversity, 4),
            "weights": weights,
        }

        # R_combo_penalty (exp5d): only include when enabled, so callers
        # that assert the exp5b 4-dim schema still match exactly.
        if "combo_penalty" in weights:
            r_combo_penalty = self._compute_combo_penalty(
                combo_key if render_success else None
            )
            total += weights["combo_penalty"] * r_combo_penalty
            result["combo_penalty"] = round(r_combo_penalty, 4)
            result["total"] = round(total, 4)

        # R_empirical_success (exp6sysopt-followup B): only include when enabled.
        # _compute_empirical_success is called HERE (before the episode appends
        # to history) so this episode's outcome does not count toward its own
        # reward — same ordering contract as _compute_combo_penalty.
        if "empirical_success" in weights:
            r_empirical = self._compute_empirical_success(
                combo_key if render_success else None
            )
            total += weights["empirical_success"] * r_empirical
            result["empirical_success"] = round(r_empirical, 4)
            result["total"] = round(total, 4)

        # R_input_aware (exp9a): per-input rolling baseline advantage.
        # Same ordering contract: advantage is computed from history that
        # does NOT yet include this episode, then this episode's base reward
        # (the 4-dim total before input_aware) is pushed into history.
        # Only credited if render succeeded — broken charts have no
        # meaningful per-input baseline.
        if "input_aware" in weights:
            base_reward_for_history = total  # pre-input_aware reward
            if render_success:
                r_input_aware = self._compute_input_aware_advantage(
                    base_reward=base_reward_for_history,
                    input_chart_type=input_chart_type,
                )
            else:
                r_input_aware = 0.0
            total += weights["input_aware"] * r_input_aware
            result["input_aware"] = round(r_input_aware, 4)
            result["total"] = round(total, 4)
            # Update per-input history AFTER advantage is computed so this
            # episode does not appear in its own baseline (consistent with
            # combo_penalty / empirical_success / curiosity ordering).
            if render_success and input_chart_type:
                self._input_reward_history[input_chart_type].append(
                    base_reward_for_history
                )

        # ---- exp8 Pilot A: GAPO frequency penalty ----
        # Applied additively on top of the existing reward.  Gated by weight>0
        # so it is zero-cost when disabled (backwards compat with all prior runs).
        gapo_weight = float(getattr(self.config, "gapo_frequency_penalty_weight", 0.0))
        if gapo_weight > 0.0 and render_success and combo_key is not None:
            from .reward import combo_frequency_penalty  # local import avoids circular

            gapo_window = int(getattr(self.config, "gapo_frequency_window", 100))
            gapo_threshold = float(
                getattr(self.config, "gapo_frequency_threshold", 0.4)
            )
            r_gapo = combo_frequency_penalty(
                combo_key=combo_key,
                history=self._gapo_history,
                weight=gapo_weight,
                window_size=gapo_window,
                threshold=gapo_threshold,
            )
            # Update sliding window AFTER computing penalty (this episode not in own reward)
            self._gapo_history.append(combo_key)
            total += r_gapo
            result["gapo_penalty"] = round(r_gapo, 4)
            result["total"] = round(total, 4)

        # ---- exp8 Pilot B: Count-based curiosity intrinsic reward ----
        # Gated by coef>0 so it is zero-cost when disabled (backwards compat).
        curiosity_coef = float(getattr(self.config, "curiosity_bonus_coef", 0.0))
        if curiosity_coef > 0.0 and render_success and combo_key is not None:
            from .reward import (  # local import avoids circular
                count_based_curiosity_bonus,
            )

            r_curiosity = count_based_curiosity_bonus(
                combo_key=combo_key,
                global_counts=self._curiosity_counts,
                coef=curiosity_coef,
            )
            # Update global counter AFTER computing bonus (same ordering contract)
            self._curiosity_counts[combo_key] = (
                self._curiosity_counts.get(combo_key, 0) + 1
            )
            total += r_curiosity
            result["curiosity_bonus"] = round(r_curiosity, 4)
            result["total"] = round(total, 4)

        return result

    def _compute_combo_penalty(self, combo_key: Optional[Tuple[str, ...]]) -> float:
        """exp5d/5e: score current combo against the recent-combo rolling window.

        Returns 1.0 if the weight is disabled (no tracking maintained), or
        when the combo has not been seen in the window. Returns 0.0 when
        every slot of a full window holds the same combo.

        Formula: penalty = (1 - same/N) ** power
          power = 1.0 (default) → linear, exp5d formula.
          power = 2.0 (exp5e)   → superlinear; n/N=0.5 maps to 0.25 instead
                                   of 0.5, doubling the penalty in the
                                   collapsed-attractor region.

        Must be called AFTER the combo_key is chosen for the current
        episode but BEFORE appending it to the history, so that the
        episode's own combo does not count toward its own penalty.

        Defensive defaults: works on mock configs (SimpleNamespace) used
        in existing tests by falling back when attributes are missing.
        """
        combo_weight = getattr(self.config, "red_combo_penalty_weight", 0.0)
        if combo_weight <= 0.0:
            return 1.0
        if combo_key is None:
            # Non-renderable or missing combo: treat as novel to avoid
            # penalising episodes where Red failed to produce an attack.
            return 1.0
        history = getattr(self, "_recent_combo_history", None)
        if history is None:
            return 1.0
        window = list(history)
        if not window:
            return 1.0
        same = sum(1 for k in window if k == combo_key)
        novelty_fraction = 1.0 - (same / len(window))
        # exp5e: optional superlinear shaping. power=1.0 keeps exp5d behaviour.
        power = getattr(self.config, "red_combo_penalty_power", 1.0)
        if power == 1.0:
            return novelty_fraction
        # Clamp negative-zero edge cases from float arithmetic; novelty_fraction
        # is in [0, 1] by construction.
        return max(0.0, novelty_fraction) ** power

    def _compute_empirical_success(self, combo_key: Optional[Tuple[str, ...]]) -> float:
        """exp6sysopt-followup B: mean success rate of this combo in recent history.

        "Success" for Red means: render_success AND NOT blue_detected.
        This must be called BEFORE appending the current episode's outcome
        to _combo_success_history, so a combo's own episode never counts
        toward its own reward (same ordering contract as _compute_combo_penalty).

        Cold start: returns neutral 0.5 if combo has fewer than
        cold_start_min observations, so a single lucky episode does not
        immediately inflate R_empirical to 1.0.

        Returns 0.5 (neutral) if:
        - weight is disabled (≤ 0.0)
        - combo_key is None (non-renderable episode)
        - history not allocated (weight was 0 at init)
        - fewer than cold_start_min observations exist for this combo
        """
        weight = getattr(self.config, "red_empirical_success_weight", 0.0)
        if weight <= 0.0 or combo_key is None:
            return 0.5
        history = getattr(self, "_combo_success_history", None)
        if history is None:
            return 0.5
        obs = history.get(combo_key)
        cold_start = getattr(self.config, "red_empirical_success_cold_start", 5)
        if obs is None or len(obs) < cold_start:
            return 0.5
        return float(sum(obs)) / len(obs)

    def _severity_to_float(self, severity: Severity) -> float:
        """Convert Severity enum to float via the global mapping.

        Delegates to src.training.severity_config so exp5c (and future
        ablations) can override MODERATE from its yaml config without
        touching code.
        """
        from src.training.severity_config import severity_to_float

        return severity_to_float(severity)

    def _train_phase2(
        self, dataset: pd.DataFrame, validation_data: Optional[pd.DataFrame]
    ) -> Dict[str, Any]:
        """
        Phase 2: Train Generator with evolved Blue Agent as Critic.

        Generator learns to create high-quality, non-misleading visualizations
        through iterative refinement based on Critic feedback.
        """
        results = {
            "epochs": [],
            "generation_quality": [],
            "critic_approval_rate": [],
            "avg_iterations": [],
        }

        for epoch in range(self.config.phase2_epochs):
            self.state.current_epoch = epoch

            epoch_results = self._run_phase2_epoch(dataset)

            # Record metrics
            results["epochs"].append(epoch)
            results["generation_quality"].append(epoch_results["avg_quality"])
            results["critic_approval_rate"].append(epoch_results["approval_rate"])
            results["avg_iterations"].append(epoch_results["avg_iterations"])

            self.state.phase2_history.append(epoch_results)

            # Log to file
            self.log_manager.log_epoch(epoch, epoch_results)

            # Log to wandb
            if self.wandb_logger:
                self.wandb_logger.log(
                    {
                        "phase2/epoch": epoch,
                        "phase2/avg_quality": epoch_results["avg_quality"],
                        "phase2/approval_rate": epoch_results["approval_rate"],
                        "phase2/avg_iterations": epoch_results["avg_iterations"],
                    },
                    step=self.state.current_step,
                )

            # Logging
            logger.info(
                f"Phase 2 Epoch {epoch}: "
                f"Quality={epoch_results['avg_quality']:.3f}, "
                f"Approval Rate={epoch_results['approval_rate']:.3f}, "
                f"Avg Iterations={epoch_results['avg_iterations']:.2f}"
            )

            # Callbacks
            for callback in self.callbacks:
                callback("phase2_epoch", epoch, epoch_results)

            # Evaluation
            if epoch % self.config.eval_frequency == 0 and validation_data is not None:
                val_metrics = self._evaluate_phase2(validation_data)
                logger.info(f"Validation: Quality={val_metrics['avg_quality']:.3f}")

            # Checkpoint
            if epoch % self.config.checkpoint_frequency == 0:
                self._save_checkpoint(f"phase2_epoch_{epoch}")

        return results

    def _run_phase2_epoch(self, dataset: pd.DataFrame) -> Dict[str, Any]:
        """Run one epoch of Phase 2 training."""
        total_quality = 0.0
        approved_count = 0
        total_iterations = 0
        total_episodes = 0

        # Sample requirements for generation
        requirements = self._generate_requirements()

        for requirement in requirements[: self.config.phase2_episodes_per_epoch]:
            self.state.current_step += 1

            # Sample data
            sample_data = dataset.sample(min(100, len(dataset)))

            # Generate visualization
            try:
                result = self.generator.generate(
                    data=sample_data,
                    requirement=requirement,
                )
            except Exception as e:
                logger.warning(f"Generator failed: {e}")
                continue

            # Calculate multi-dimensional reward
            reward = self.reward_calculator.calculate(
                chart_config=result.config,
                data=sample_data,
                critique=result.final_critique,
            )

            # Update generator
            self.generator.update(reward["total"], reward)

            # Track metrics
            total_quality += reward["total"]
            if result.final_critique and result.final_critique.is_good:
                approved_count += 1
            total_iterations += result.iterations
            total_episodes += 1

        # Calculate averages
        avg_quality = total_quality / total_episodes if total_episodes > 0 else 0
        approval_rate = approved_count / total_episodes if total_episodes > 0 else 0
        avg_iterations = total_iterations / total_episodes if total_episodes > 0 else 0

        return {
            "avg_quality": avg_quality,
            "approval_rate": approval_rate,
            "avg_iterations": avg_iterations,
            "total_episodes": total_episodes,
        }

    def _get_misviz_pool(self):
        """Lazily load the Misviz real-data pool (Step D, red_data_source=misviz_pool).

        Uses the cached index at data/processed/misviz_pool_index.jsonl (built by
        experiments/red_combo/build_and_audit_data_pool.py). No cost when the
        toy-generator source is used.
        """
        if self._misviz_pool is None:
            from src.data.data_pool import MisvizDataPool

            pool = MisvizDataPool(clean_only=True)
            pool.load_index()
            if not pool.index:
                raise RuntimeError(
                    "MisvizDataPool index is empty — run "
                    "experiments/red_combo/build_and_audit_data_pool.py first."
                )
            self._misviz_pool = pool
        return self._misviz_pool

    def _create_baseline_chart(self, data: pd.DataFrame) -> ChartConfig:
        """
        Create a baseline (correct, non-misleading) chart for the data.

        Randomises chart type, field selection, and axis configuration so that
        negative-sample prompts are structurally diverse — preventing the SFT
        model from learning shortcuts based on prompt format alone.
        """
        numeric_cols = list(data.select_dtypes(include=["number"]).columns)
        cat_cols = list(data.select_dtypes(include=["object", "category"]).columns)
        date_cols = list(data.select_dtypes(include=["datetime"]).columns)

        # Choose chart type based on available columns
        candidate_types = []
        if cat_cols and numeric_cols:
            candidate_types.extend(["bar", "grouped_bar", "box"])
        if numeric_cols and date_cols:
            candidate_types.extend(["line", "area"])
        if len(numeric_cols) >= 2:
            candidate_types.extend(["scatter"])
        if cat_cols:
            candidate_types.extend(["pie"])
        if numeric_cols:
            candidate_types.extend(["histogram"])
        if not candidate_types:
            candidate_types = ["bar"]

        chart_type = random.choice(candidate_types)

        # Select fields based on chart type
        x_field = None
        y_field = None

        if chart_type in ("bar", "grouped_bar", "box"):
            x_field = random.choice(cat_cols) if cat_cols else None
            y_field = random.choice(numeric_cols) if numeric_cols else None
        elif chart_type in ("line", "area"):
            x_field = (
                random.choice(date_cols)
                if date_cols
                else (random.choice(cat_cols) if cat_cols else None)
            )
            y_field = random.choice(numeric_cols) if numeric_cols else None
        elif chart_type == "scatter":
            chosen = random.sample(numeric_cols, min(2, len(numeric_cols)))
            x_field = chosen[0]
            y_field = chosen[1] if len(chosen) > 1 else chosen[0]
        elif chart_type in ("pie", "donut"):
            x_field = random.choice(cat_cols) if cat_cols else None
            y_field = random.choice(numeric_cols) if numeric_cols else None
        elif chart_type == "histogram":
            y_field = random.choice(numeric_cols) if numeric_cols else None

        # Build a legitimate Y-axis config (non-misleading)
        y_axis = AxisConfig()
        if y_field and y_field in data.columns:
            col = data[y_field]
            if pd.api.types.is_numeric_dtype(col):
                data_min, data_max = float(col.min()), float(col.max())
                # Non-misleading: start from 0 (or slightly below min for
                # scatter) and extend to a sensible max
                if chart_type in ("scatter", "line", "area"):
                    # Acceptable to not start from 0
                    margin = (data_max - data_min) * 0.1
                    y_axis.min_value = round(data_min - margin, 1)
                    y_axis.max_value = round(data_max + margin, 1)
                else:
                    y_axis.min_value = 0.0
                    y_axis.max_value = round(data_max * 1.1, 1)

        # Randomise color field sometimes
        color_field = None
        if cat_cols and random.random() < 0.3:
            color_field = random.choice(cat_cols)

        # Randomise title sometimes
        title = None
        if random.random() < 0.4 and y_field:
            title_templates = [
                f"{y_field} 分佈",
                f"{y_field} Overview",
                f"Distribution of {y_field}",
            ]
            if x_field:
                title_templates.append(f"{y_field} by {x_field}")
            title = random.choice(title_templates)

        # Randomise aspect ratio within reasonable bounds
        aspect_ratio = round(random.choice([1.0, 1.2, 1.33, 1.5, 1.78]), 2)

        config = ChartConfig(
            chart_type=chart_type,
            title=title,
            x_field=x_field,
            y_field=y_field,
            y_axis=y_axis,
            color_field=color_field,
            aspect_ratio=aspect_ratio,
        )

        return config

    def _generate_requirements(self) -> List[str]:
        """Generate diverse visualization requirements for training."""
        # Template-based requirement generation
        templates = [
            "Show the distribution of {field}",
            "Compare {field1} across different {field2}",
            "Display the trend of {field} over time",
            "Visualize the correlation between {field1} and {field2}",
            "Show the composition of {field}",
            "Create a {chart_type} chart for {field}",
        ]

        # In practice, this would be more sophisticated
        return [
            t.format(
                field="value", field1="value1", field2="category", chart_type="bar"
            )
            for t in templates
        ] * 20

    def _evaluate_phase1(self, validation_data: pd.DataFrame) -> Dict[str, float]:
        """Evaluate Phase 1 on validation data."""
        correct = 0
        total = 0

        for _ in range(20):  # Sample 20 evaluation episodes
            sample = validation_data.sample(min(50, len(validation_data)))

            try:
                # Generate misleading chart
                misleading = self.red_agent.generate_misleading_chart(
                    sample,
                    self._create_baseline_chart(sample),
                    target_severity=Severity.MODERATE,
                )

                # Render chart
                render_result = render_chart(
                    sample, misleading.config, dpi=self.config.render_dpi
                )
                if not render_result.success:
                    continue

                # Convert bytes to PIL Image
                chart_image = Image.open(io.BytesIO(render_result.data))

                # Detect (mode controlled by config)
                detection = self._call_blue_detect(
                    chart_image=chart_image,
                    chart_config=misleading.config,
                    data=sample,
                )

                severity = self._severity_to_float(misleading.severity)
                if (severity > 0.1) == detection.is_misleading:
                    correct += 1
                total += 1
            except Exception as e:
                logger.warning(f"Evaluation episode failed: {e}")
                continue

        return {"blue_accuracy": correct / total if total > 0 else 0}

    def _evaluate_phase2(self, validation_data: pd.DataFrame) -> Dict[str, float]:
        """Evaluate Phase 2 on validation data."""
        total_quality = 0.0
        count = 0

        requirements = ["Show distribution of values", "Compare categories"]

        for req in requirements:
            sample = validation_data.sample(min(50, len(validation_data)))

            try:
                result = self.generator.generate(sample, req)

                reward = self.reward_calculator.calculate(
                    result.config, sample, result.final_critique
                )

                total_quality += reward["total"]
                count += 1
            except Exception as e:
                logger.warning(f"Phase 2 evaluation failed: {e}")
                continue

        return {"avg_quality": total_quality / count if count > 0 else 0}

    def _final_evaluation(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Run final comprehensive evaluation."""
        return {
            "phase1_final": self._evaluate_phase1(data),
            "phase2_final": self._evaluate_phase2(data),
            "red_agent_metrics": self.red_agent.get_metrics(),
            "blue_agent_metrics": self.blue_agent.get_metrics(),
            "timestamp": datetime.now().isoformat(),
        }

    def _check_early_stopping(
        self, current_metric: float, red_win_rate: float = 0.0
    ) -> bool:
        """Check if early stopping criteria is met.

        Issue #49 Phase 1: monitors both Blue accuracy and Red win rate.
        Training continues as long as either side is still improving,
        preventing premature stopping in adversarial deadlocks.
        """
        blue_improving = current_metric > self.state.best_metric + self.config.min_delta

        # Track Red win rate best value
        if not hasattr(self.state, "best_red_wr"):
            self.state.best_red_wr = 0.0
        red_improving = red_win_rate > self.state.best_red_wr + 0.01

        if blue_improving:
            self.state.best_metric = current_metric
            self.state.best_epoch = self.state.current_epoch

        if red_improving:
            self.state.best_red_wr = red_win_rate

        # Either side improving → don't stop
        if blue_improving or red_improving:
            self.state.patience_counter = 0
            return False

        self.state.patience_counter += 1
        return self.state.patience_counter >= self.config.patience

    def _save_checkpoint(self, name: str) -> None:
        """Save training checkpoint."""
        checkpoint_path = self.config.checkpoint_dir / name

        # Save agent checkpoints
        self.red_agent.save_checkpoint(checkpoint_path / "red_agent")
        self.blue_agent.save_checkpoint(checkpoint_path / "blue_agent")
        self.generator.save_checkpoint(checkpoint_path / "generator")

        # Save training state
        state_path = checkpoint_path / "training_state.json"
        state_path.parent.mkdir(parents=True, exist_ok=True)
        with open(state_path, "w") as f:
            json.dump(self.state.to_dict(), f, indent=2)

        # Save curriculum state
        curriculum_path = checkpoint_path / "curriculum_state.json"
        with open(curriculum_path, "w") as f:
            json.dump(self.curriculum.get_curriculum_summary(), f, indent=2)

        logger.info(f"Checkpoint saved: {name}")

    def _save_final_models(self) -> None:
        """Save final trained models."""
        final_path = self.config.output_dir / "final_models"

        self.red_agent.save_checkpoint(final_path / "red_agent")
        self.blue_agent.save_checkpoint(final_path / "blue_agent")
        self.generator.save_checkpoint(final_path / "generator")

        # Save final training summary
        summary_path = final_path / "training_summary.json"
        with open(summary_path, "w") as f:
            json.dump(
                {
                    "final_state": self.state.to_dict(),
                    "phase1_history_length": len(self.state.phase1_history),
                    "phase2_history_length": len(self.state.phase2_history),
                    "timestamp": datetime.now().isoformat(),
                },
                f,
                indent=2,
            )

        logger.info(f"Final models saved to {final_path}")

    def load_checkpoint(self, checkpoint_name: str) -> None:
        """Load a training checkpoint."""
        checkpoint_path = self.config.checkpoint_dir / checkpoint_name

        # Load agents
        self.red_agent.load_checkpoint(checkpoint_path / "red_agent")
        self.blue_agent.load_checkpoint(checkpoint_path / "blue_agent")
        self.generator.load_checkpoint(checkpoint_path / "generator")

        # Load training state
        state_path = checkpoint_path / "training_state.json"
        if state_path.exists():
            with open(state_path, "r") as f:
                state_dict = json.load(f)
            self.state.current_phase = state_dict["current_phase"]
            self.state.current_epoch = state_dict["current_epoch"]
            self.state.current_step = state_dict["current_step"]
            self.state.best_metric = state_dict["best_metric"]

        logger.info(f"Checkpoint loaded: {checkpoint_name}")
