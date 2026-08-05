"""GRPO worker result schema.

v15 Phase 1 — bug-prevention scaffolding.

This module defines a single dataclass schema for the JSON result file that
GRPO subprocess workers (Red and, in v15 Phase 2, Blue) write to disk and that
``LoRAFineTuner.train_grpo`` reads back into ``trainer.py`` outer loop.

Background (v14 教訓):
    ``train_grpo`` previously assembled the trainer-facing result dict from a
    hardcoded allowlist (``result.update({"key1": sub_result.get("key1"), ...})``).
    That pattern bit v14 twice — Bug F (real Blue HTTP fields not forwarded)
    and Bug M follow-up (``per_completion_combos`` written to disk but never
    reaching the trainer aggregator).

v15 prevention (per master spec section 4 — 陷阱 2):
    All worker output goes through ``GRPOWorkerResult``.  Worker constructs
    the dataclass, dumps via ``to_dict()``.  Trainer loads via ``from_dict()``
    which warns on unknown keys via loguru — making schema drift obvious
    instead of silent.

    Adding a new diagnostic field?  Add it to this dataclass with a sensible
    default.  Worker writes it via ``GRPOWorkerResult(... new_field=...)``;
    trainer receives it via ``result["new_field"]`` after the round-trip.

Schema versioning:
    ``schema_version`` defaults to ``"v15.0"`` so that future readers can
    detect cross-version mismatches; bump when making a breaking change.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, List, Optional

from loguru import logger

# ---------------------------------------------------------------------------
# Schema version constant (bump on breaking schema changes)
# ---------------------------------------------------------------------------
SCHEMA_VERSION: str = "v15.0"


@dataclass
class GRPOWorkerResult:
    """Schema for ``grpo_result.json``.

    All GRPO worker outputs (Red v14+, Blue v15 Phase 2) go through this.

    Fields are grouped:
      * Common / status     — success, error, schema_version, traceback
      * Training metrics    — adapter_path, train_runtime, training_loss,
                              lora_delta, vram_peak_gb
      * Reward signal       — reward_mean, reward_std, parse_success_rate
      * Per-completion data — combos / predictions / attacks / brier_scores
      * v14 Red worker compat — model_name, num_prompts, max_steps,
                                group_size, reward_mode, parse_stats,
                                step_rewards, grpo_beta, blue_mode,
                                blue_real_critiques, blue_fallback_critiques,
                                per_completion_fields

    The v14 Red worker compat fields are inherited verbatim so that v14b
    Red workers can be re-wired through this schema with zero downstream
    warnings.
    """

    # --- Common / status ---
    success: bool = False
    error: Optional[str] = None
    schema_version: str = SCHEMA_VERSION
    traceback: Optional[str] = None

    # --- Training metrics ---
    adapter_path: Optional[str] = None
    train_runtime: float = 0.0
    training_loss: float = 0.0
    lora_delta: float = 0.0
    vram_peak_gb: float = 0.0

    # --- Reward signal ---
    reward_mean: float = 0.0
    reward_std: float = 0.0
    parse_success_rate: float = 0.0

    # --- Per-completion data ---
    # Red only — sorted MisleaderType.value lists per completion (Bug M).
    per_completion_combos: List[List[str]] = field(default_factory=list)
    # Blue only — predicted-label dicts per completion (Phase 2).
    per_completion_predictions: List[Dict[str, Any]] = field(default_factory=list)
    # Red only — rendered attack metadata for Blue training (Phase 2).
    per_completion_attacks: List[Dict[str, Any]] = field(default_factory=list)
    # Blue only — per-completion Brier scores (Phase 2).
    per_completion_brier_scores: List[float] = field(default_factory=list)
    # Blue only — per-completion classification correctness (Phase 2).
    # ``True`` iff Blue's ``is_misleading`` matched ``ground_truth_label``.
    per_completion_classifications: List[bool] = field(default_factory=list)

    # --- v14 Red worker compat (kept verbatim to avoid allowlist drift warnings) ---
    model_name: Optional[str] = None
    num_prompts: int = 0
    max_steps: int = 0
    group_size: int = 0
    reward_mode: Optional[str] = None  # "simplified" | "full"
    parse_stats: Dict[str, Any] = field(default_factory=dict)
    step_rewards: List[Dict[str, Any]] = field(default_factory=list)
    grpo_beta: float = 0.0
    blue_mode: Optional[str] = None  # "real" | "keyword"
    blue_real_critiques: int = 0
    blue_fallback_critiques: int = 0
    per_completion_fields: List[List[str]] = field(default_factory=list)

    # --- v16.2 Red anti-empty modifications diagnostics (master-spec §2.4) ---
    # Echoed by the Red GRPO worker so trainer-side aggregation can audit
    # whether the v15 empty-mods exploit was broken without parsing the
    # whole step_rewards / per_completion_attacks payload. Additive only —
    # absence is fine (schema default 0.0 / 0).
    red_mod_count_weight: float = 0.0
    red_mod_count_empty: int = 0
    red_mod_count_single: int = 0
    red_mod_count_multi: int = 0

    # --- v17 DIVER diversity-incentivized exploration diagnostics ---
    # Echoed by the Red GRPO worker so trainer-side aggregation can audit
    # the DIVER bonus distribution per epoch without recomputing it from
    # combos. Additive only — when ``red_diver_weight == 0.0`` the worker
    # MUST skip DIVER computation entirely (v16 backward compat) and all
    # diagnostics stay at their zero defaults.
    red_diver_weight: float = 0.0
    red_diver_bonus_mean: float = 0.0
    red_diver_pairwise_jaccard_mean: float = 0.0
    red_diver_n_gated_in: int = 0
    red_diver_n_gated_out: int = 0

    # --- v20 degenerate-image filter diagnostics ---
    # Counts of rendered Red attacks classified by image-content type. The
    # filter (src.training.lora_subprocess_worker_grpo_red._check_image_degeneration)
    # categorises each rendered chart by colored-pixel count.  Whether the
    # filter is INSPECTION-ONLY (counts but does not modify rewards) or
    # PUNITIVE (applies degenerate_penalty + optionally drops the rollout
    # from Blue's training set) is controlled by ``red_degenerate_penalty``.
    # When penalty == 0.0 all counts still populate, allowing per-epoch
    # post-hoc audit of Red's chart-rendering health without altering training.
    red_degenerate_penalty: float = 0.0
    red_degenerate_skip_blue: bool = True
    red_degenerate_n_no_data: int = 0
    red_degenerate_n_sparse_data: int = 0
    red_degenerate_n_normal: int = 0
    red_degenerate_n_check_failed: int = 0
    red_degenerate_penalty_sum: float = 0.0

    # --- v18.1 NGRPO + SPIRAL RAE diagnostics ---
    # Surfaced from ``NGRPOTrainer.get_v18_diagnostics()`` so the trainer
    # aggregator can audit advantage-arithmetic mode per epoch.  Default
    # values (use_ngrpo=False, use_spiral_rae=False) mean the trainer was
    # vanilla GRPOTrainer for that run.  Both Red and Blue workers may
    # populate these (one per role).
    use_ngrpo: bool = False
    use_spiral_rae: bool = False
    ngrpo_r_max: float = 1.0
    rae_alpha: float = 0.9
    rae_role_id: Optional[str] = None  # "red" | "blue" | None (disabled)
    rae_baseline_initial: float = 0.0
    rae_baseline_final: float = 0.0
    rae_n_updates: int = 0
    ngrpo_n_advantage_recomputes: int = 0
    ngrpo_advantage_sum_negative_groups: int = 0
    ngrpo_last_advantage_mode: Optional[str] = None
    ngrpo_last_advantage_sum: Optional[float] = None
    ngrpo_last_advantage_std: Optional[float] = None

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "GRPOWorkerResult":
        """Construct from a plain dict.

        Unknown keys trigger a loguru warning and are dropped.  Known keys
        are forwarded verbatim.  This is the single safe entry point used by
        ``lora_finetuner.train_grpo`` (and any future Blue worker bridge) to
        ingest worker output without silently swallowing schema drift.
        """
        if not isinstance(d, dict):
            raise TypeError(
                f"GRPOWorkerResult.from_dict expects dict, got {type(d).__name__}"
            )
        known_keys = {f.name for f in fields(cls)}
        unknown = set(d.keys()) - known_keys
        if unknown:
            logger.warning(
                f"GRPOWorkerResult.from_dict: unknown keys dropped "
                f"(schema drift?): {sorted(unknown)}"
            )
        filtered = {k: v for k, v in d.items() if k in known_keys}
        return cls(**filtered)

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to a plain dict (JSON-safe).

        Worker uses ``json.dump(result.to_dict(), f)`` so the round-trip
        through disk preserves every field.
        """
        return asdict(self)
