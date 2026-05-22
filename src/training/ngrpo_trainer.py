"""v18.1 NGRPOTrainer — thin wrapper around TRL GRPOTrainer.

Design: AVOID copying TRL's 200-line ``_generate_and_score_completions``
method.  Instead:

    1.  Override ``_calculate_rewards`` to STORE the raw weighted rewards
        as ``self._last_raw_rewards`` (side effect — TRL's behavior
        unchanged because we still return ``rewards_per_func``).

    2.  Override ``_generate_and_score_completions`` to (a) call super()
        for the standard advantage computation, then (b) REPLACE
        ``output["advantages"]`` with NGRPO+RAE advantages computed from
        the stored raw rewards.

This wrap pattern is robust to TRL minor-version changes as long as:
    - ``_calculate_rewards(inputs, prompts, completions, completion_ids_list)``
      signature stable
    - ``_generate_and_score_completions(...)`` returns a dict with key
      ``"advantages"``

Both are stable across TRL 0.18 - 0.24 per inspection.

Single-process (single GPU) assumption: advantage tensor returned by
super() has the same length as our saved raw rewards.  Multi-process /
DDP would require slicing — out of scope for v18 (our training is
single-GPU LoRA finetune).

Diagnostics surfaced via ``trainer.get_v18_diagnostics()`` for the worker
to write into ``grpo_result.json``.

References:
    NGRPO       arXiv:2509.18851 (eq 5-6)
    SPIRAL RAE  arXiv:2506.24119 (Algorithm 1)
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import torch

from src.training.ngrpo_advantage import (
    compute_combined_advantages,
    update_rae_baseline,
)
from src.training.rae_baseline_store import load_baseline, save_baseline


# Sentinel — TRL GRPOTrainer is imported lazily to keep this module
# importable in test environments without TRL.  Wrapper class is built
# lazily inside the factory function.
_NGRPOTrainerClass: Any = None


def get_ngrpo_trainer_class() -> Any:
    """Return the NGRPOTrainer class, building it lazily.

    Built on first call so that ``import src.training.ngrpo_trainer`` works
    in test environments without TRL.  Subsequent calls return the cached
    class.
    """
    global _NGRPOTrainerClass
    if _NGRPOTrainerClass is not None:
        return _NGRPOTrainerClass

    from trl import GRPOTrainer  # heavy import — defer to call time

    class NGRPOTrainer(GRPOTrainer):
        """TRL GRPOTrainer with optional NGRPO Advantage Calibration + SPIRAL RAE.

        Behaviour:
            * ``use_ngrpo=False, use_spiral_rae=False`` → identical to
              vanilla GRPOTrainer (verified by the smoke test).
            * ``use_ngrpo=True``  → advantages from eq 5-6 (NGRPO).
            * ``use_spiral_rae=True``  → advantages from eq 2 (RAE,
              role-baseline subtraction, no std).
            * both True → NGRPO calibration then subtract role baseline
              (see ``compute_combined_advantages`` for stacking semantics).

        Baseline persistence: when ``use_spiral_rae=True`` and
        ``rae_baseline_path`` is provided, the per-role EMA baseline is
        loaded at init from ``rae_baseline_path`` and written back after
        every ``_generate_and_score_completions`` call.  This survives
        cross-epoch subprocess boundaries in our dual-GRPO setup.
        """

        def __init__(
            self,
            *args,
            use_ngrpo: bool = False,
            ngrpo_r_max: float = 1.0,
            use_spiral_rae: bool = False,
            rae_alpha: float = 0.9,
            rae_baseline_path: Optional[str] = None,
            role_id: str = "red",
            use_gopo: bool = False,
            **kwargs,
        ) -> None:
            super().__init__(*args, **kwargs)

            # --- v19e GenerationConfig anti-clobber patch -----------------
            # transformers >= 4.50 introduced a "use_model_defaults" merge:
            # any field in our custom GenerationConfig that equals the global
            # default (temperature=1.0, top_p=1.0, top_k=None, repetition_penalty=1.0)
            # is silently OVERWRITTEN by the model's bundled generation_config.json
            # values inside model.generate().  For Qwen2.5-VL-* that bundled
            # config ships near-greedy values (temperature=1e-06, top_k=1)
            # which collapsed our G=8 rollouts to near-duplicates and made
            # all GRPO advantages degenerate ~0 since v9.  Forensic + repro
            # confirmed in /tmp/trl_gen_diag.py on 2026-05-18.
            #
            # Fix: bump each field that equals the global default by a
            # bit-equivalent epsilon so the merger treats it as user-set
            # and leaves it alone.  Sampling distribution is unchanged
            # (1.0000001 vs 1.0 differs by 1 ulp; 0.9999999 vs 1.0 same).
            # top_k=None → 0 is identical semantics (both disable top-k).
            try:
                gc = self.generation_config
                if gc is not None:
                    if float(getattr(gc, "temperature", 1.0)) == 1.0:
                        gc.temperature = 1.0000001
                    if getattr(gc, "top_p", None) == 1.0:
                        gc.top_p = 0.9999999
                    if getattr(gc, "top_k", None) is None:
                        gc.top_k = 0
                    if float(getattr(gc, "repetition_penalty", 1.0)) == 1.0:
                        gc.repetition_penalty = 1.0000001
            except Exception:
                # Defensive: never crash training over this fix.
                pass

            self.use_ngrpo = bool(use_ngrpo)
            self.ngrpo_r_max = float(ngrpo_r_max)
            self.use_spiral_rae = bool(use_spiral_rae)
            self.use_gopo = bool(use_gopo)
            self.rae_alpha = float(rae_alpha)
            self.rae_baseline_path = (
                str(rae_baseline_path) if rae_baseline_path else None
            )
            if role_id not in ("red", "blue"):
                raise ValueError(
                    f"role_id must be 'red' or 'blue'; got {role_id!r}"
                )
            self.role_id = role_id

            # RAE state (loaded from disk; cold-start = 0.0).
            if self.use_spiral_rae and self.rae_baseline_path:
                self._rae_baseline = load_baseline(
                    self.rae_baseline_path, self.role_id
                )
            else:
                self._rae_baseline = 0.0
            self._rae_baseline_initial = self._rae_baseline

            # Storage for raw rewards stashed by _calculate_rewards.
            self._last_raw_rewards: Optional[torch.Tensor] = None

            # Cumulative diagnostics across all calls in this run.
            self._v18_diag = {
                "use_ngrpo": self.use_ngrpo,
                "use_spiral_rae": self.use_spiral_rae,
                "ngrpo_r_max": self.ngrpo_r_max,
                "rae_alpha": self.rae_alpha,
                "role_id": self.role_id,
                "rae_baseline_initial": self._rae_baseline_initial,
                "rae_baseline_final": self._rae_baseline,
                "rae_n_updates": 0,
                "n_advantage_recomputes": 0,
                "advantage_sum_negative_groups": 0,
                "last_mode": None,
                "last_advantage_sum": None,
                "last_advantage_std": None,
            }

        # -----------------------------------------------------------------
        # Hook 1 — intercept raw rewards for post-hoc advantage rewrite
        # -----------------------------------------------------------------
        def _calculate_rewards(
            self, inputs, prompts, completions, completion_ids_list
        ):
            rewards_per_func = super()._calculate_rewards(
                inputs, prompts, completions, completion_ids_list
            )
            if self.use_ngrpo or self.use_spiral_rae or self.use_gopo:
                # Mirror TRL grpo_trainer.py:1486 — weighted sum across
                # reward functions.  For our workers there is exactly one
                # reward func so this collapses to the function's output.
                try:
                    weights = self.reward_weights.to(rewards_per_func.device)
                    weighted = (
                        rewards_per_func * weights.unsqueeze(0)
                    ).nansum(dim=1)
                    self._last_raw_rewards = weighted.detach().clone()
                except Exception:
                    # Defensive — if TRL's internal layout changes, fall back
                    # to summing along the last dim (best-effort) and keep
                    # vanilla GRPO behaviour rather than crashing training.
                    self._last_raw_rewards = (
                        rewards_per_func.nansum(dim=-1).detach().clone()
                    )
            return rewards_per_func

        # -----------------------------------------------------------------
        # Hook 2 — replace advantages with NGRPO+RAE values
        # -----------------------------------------------------------------
        def _generate_and_score_completions(self, generation_batch):
            output = super()._generate_and_score_completions(generation_batch)

            # Fast path: both flags off → trainer is bit-identical to GRPO.
            if not (self.use_ngrpo or self.use_spiral_rae or self.use_gopo):
                return output

            if self._last_raw_rewards is None:
                # Defensive — should not happen; super() must have called
                # _calculate_rewards which writes _last_raw_rewards.
                return output

            advantages_orig = output.get("advantages")
            if advantages_orig is None:
                return output

            rewards = self._last_raw_rewards
            N = rewards.shape[0]
            G = self.num_generations
            if N % G != 0:
                # TRL layout mismatch — fall back to original advantages.
                return output

            # Multi-process slicing check.  In our single-GPU setup
            # advantages_orig.shape == rewards.shape; on multi-GPU TRL
            # slices ``advantages`` to the local process at grpo_trainer.py:
            # 1517 but ``rewards`` we captured is FULL batch.  We only
            # replace when sizes match — preserves correctness under both
            # single-GPU (our case) and degrades gracefully under multi-GPU
            # (advantage replacement skipped, vanilla GRPO behaviour).
            if advantages_orig.numel() != rewards.numel():
                return output

            n_groups = N // G
            rew_grouped = rewards.view(n_groups, G).to(
                device=advantages_orig.device, dtype=torch.float32
            )

            new_adv, diag = compute_combined_advantages(
                rew_grouped,
                use_ngrpo=self.use_ngrpo,
                use_rae=self.use_spiral_rae,
                ngrpo_r_max=self.ngrpo_r_max,
                rae_baseline=self._rae_baseline,
                use_gopo=self.use_gopo,
            )

            # RAE: update baseline using BATCH-MEAN group reward as R(τ).
            if self.use_spiral_rae:
                batch_R = float(rew_grouped.mean().item())
                old_b = self._rae_baseline
                self._rae_baseline = update_rae_baseline(
                    old_b, batch_R, alpha=self.rae_alpha
                )
                self._v18_diag["rae_baseline_final"] = self._rae_baseline
                self._v18_diag["rae_n_updates"] += 1
                if self.rae_baseline_path:
                    try:
                        save_baseline(
                            self.rae_baseline_path,
                            self.role_id,
                            self._rae_baseline,
                            n_updates=self._v18_diag["rae_n_updates"],
                        )
                    except Exception:
                        # Persisting failures should not crash training —
                        # the baseline still lives in self._rae_baseline.
                        pass

            # Update aggregate diagnostics.
            self._v18_diag["n_advantage_recomputes"] += 1
            self._v18_diag["last_mode"] = diag["mode"]
            self._v18_diag["last_advantage_sum"] = diag["advantage_sum"]
            self._v18_diag["last_advantage_std"] = diag["advantage_std"]
            # NGRPO negative-bias check: how many groups had Σ A < 0.
            if self.use_ngrpo:
                neg = int((new_adv.sum(dim=1) < 0).sum().item())
                self._v18_diag["advantage_sum_negative_groups"] += neg

            # Reshape back to (N,) and cast to original dtype/device.
            output["advantages"] = (
                new_adv.view(N)
                .to(dtype=advantages_orig.dtype, device=advantages_orig.device)
            )
            return output

        # -----------------------------------------------------------------
        # Public accessor for the worker
        # -----------------------------------------------------------------
        def get_v18_diagnostics(self) -> dict:
            """Snapshot of NGRPO + RAE diagnostics for grpo_result.json."""
            return dict(self._v18_diag)

    _NGRPOTrainerClass = NGRPOTrainer
    return _NGRPOTrainerClass


def init_ngrpo_trainer(
    model: Any,
    args: Any,
    reward_funcs: list,
    train_dataset: Any,
    tokenizer: Any,
    *,
    use_ngrpo: bool = False,
    ngrpo_r_max: float = 1.0,
    use_spiral_rae: bool = False,
    rae_alpha: float = 0.9,
    rae_baseline_path: Optional[str] = None,
    role_id: str = "red",
    use_gopo: bool = False,
) -> Any:
    """Drop-in replacement for ``init_grpo_trainer`` in
    ``lora_subprocess_worker_grpo_common.py``.

    Tries TRL 0.24+ ``processing_class`` kwarg first, then legacy
    ``tokenizer`` kwarg.  Returns the constructed NGRPOTrainer instance.
    """
    NGRPOTrainer = get_ngrpo_trainer_class()
    trainer = None
    last_err: Optional[Exception] = None
    for init_kwargs in [
        {"processing_class": tokenizer},
        {"tokenizer": tokenizer},
    ]:
        try:
            trainer = NGRPOTrainer(
                model=model,
                args=args,
                reward_funcs=reward_funcs,
                train_dataset=train_dataset,
                use_ngrpo=use_ngrpo,
                ngrpo_r_max=ngrpo_r_max,
                use_spiral_rae=use_spiral_rae,
                rae_alpha=rae_alpha,
                rae_baseline_path=rae_baseline_path,
                role_id=role_id,
                use_gopo=use_gopo,
                **init_kwargs,
            )
            print(
                f"NGRPOTrainer initialised (kwarg={list(init_kwargs.keys())[0]}"
                f", use_ngrpo={use_ngrpo}, use_spiral_rae={use_spiral_rae}"
                f", use_gopo={use_gopo}, role={role_id})"
            )
            return trainer
        except TypeError as e:
            last_err = e
            print(
                f"NGRPOTrainer init failed with "
                f"{list(init_kwargs.keys())[0]}: {e}"
            )
    raise RuntimeError(
        f"NGRPOTrainer init failed with all parameter combinations: {last_err}"
    )
