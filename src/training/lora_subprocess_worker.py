#!/usr/bin/env python3
"""LoRA 訓練子進程 worker。

由 lora_finetuner.py 的 _finetune_in_subprocess() 啟動。
在獨立進程中執行，確保 CUDA_VISIBLE_DEVICES 在 import torch 前生效。

用法：python lora_subprocess_worker.py <params.json> <result.json>

Issue #49: GPU 隔離修復 — 主進程 PyTorch CUDA context 已綁定 GPU 0，
bitsandbytes 4-bit 量化會忽略 device_map，必須在全新子進程中
設定 CUDA_VISIBLE_DEVICES 才能真正隔離 GPU。

EPO: Entropy-regularized Policy Optimization (arXiv:2509.22576).
     當 epo_entropy_coef > 0 時，使用 EPOSFTTrainer 替代標準 SFTTrainer。
     EPOSFTTrainer 在 SFT loss 上加入 entropy bonus：
         loss = sft_loss - epo_entropy_coef * H(pi_theta)
     以防止 policy entropy collapse（Phase 1 根本原因診斷 2026-05-03）。
"""

import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

# Unsloth 2024.11+ breaking change: SFTTrainer no longer returns logits
# from compute_loss unless UNSLOTH_RETURN_LOGITS=1 is set BEFORE the unsloth
# import. EPO needs raw logits to compute entropy bonus. The launcher
# (lora_finetuner._finetune_in_subprocess) sets EPO_ENABLED=1 in subprocess
# env when epo_entropy_coef > 0, and we propagate that to UNSLOTH_RETURN_LOGITS
# at module load — well before main() does `from unsloth import ...`.
if os.environ.get("EPO_ENABLED") == "1":
    os.environ["UNSLOTH_RETURN_LOGITS"] = "1"


# ========== EPO Entropy Computation ==========


def compute_token_entropy(
    logits,  # torch.Tensor [B, T, V]  (any dtype; cast to fp32 internally)
    labels,  # torch.Tensor [B, T]  (-100 = padding/ignored)
) -> Tuple[Any, int]:
    """計算 token-level Shannon entropy，對有效 label 位置做 weighted mean。

    使用 next-token prediction shift：
        logits[:, :-1, :] vs labels[:, 1:]

    所有運算在 fp32 進行，避免 bf16 下 log_softmax 溢位（NaN/Inf）。

    Args:
        logits: raw logits，shape [B, T, V]，可為 bf16/fp16/fp32
        labels: label tensor，shape [B, T]，-100 表示 ignore

    Returns:
        (entropy_mean, valid_token_count)
        entropy_mean: scalar tensor（已 detach 供 logging）
        valid_token_count: int，有效 token 數目
    """
    import torch  # noqa: F401 — used below; lazy import for unit-test compat
    import torch.nn.functional as F  # noqa: F401 — used below

    # Shift for next-token prediction
    shift_logits = logits[:, :-1, :].float()   # fp32 cast 避免 bf16 NaN
    shift_labels = labels[:, 1:]

    # Valid mask: 1 where label != -100
    valid_mask = (shift_labels != -100).float()  # [B, T-1]

    # Log-softmax → probabilities
    log_probs = F.log_softmax(shift_logits, dim=-1)  # [B, T-1, V]
    probs = log_probs.exp()                           # [B, T-1, V]

    # Shannon entropy per token: H = -sum(p * log_p)
    # log_probs 中 p=0 的項 → p * log_p = 0（torch 自動處理 0 * -inf = nan 的情況）
    token_entropy = -(probs * log_probs).sum(dim=-1)  # [B, T-1]

    # Weighted mean over valid tokens
    valid_count = valid_mask.sum()
    if valid_count.item() < 1:
        return token_entropy.mean().detach(), 0

    entropy_mean = (token_entropy * valid_mask).sum() / valid_count.clamp(min=1)

    return entropy_mean.detach(), int(valid_count.item())


# ========== EPOSFTTrainer ==========


def build_epo_trainer_class():
    """動態建立 EPOSFTTrainer class（延遲 import TRL 以支援 unit test）。

    Returns:
        EPOSFTTrainer class（繼承自 SFTTrainer）
    """
    from trl import SFTTrainer
    import torch  # noqa: F401 — used inside EPOSFTTrainer.compute_loss
    import torch.nn.functional as F  # noqa: F401 — used inside EPOSFTTrainer.compute_loss

    class EPOSFTTrainer(SFTTrainer):
        """SFTTrainer subclass，override compute_loss 以加入 EPO entropy bonus。

        SFT-to-PPO Adaptation (Novel Contribution):
            EPO 原論文 (arXiv:2509.22576) 在 PPO loss 上加 entropy bonus，
            每個 token 是被 sampled 的。本實作是 SFT-based LoRA finetune
            （teacher-forcing），token 是被監督的。
            在 GT-token 位置 SFT gradient 鼓勵 peakiness、entropy gradient
            鼓勵 flatness，兩個訊號衝突。Net effect 為 GT logit 仍升，但
            非 GT logit 升得更高，留下足夠 mass 讓 vLLM inference 時能
            sample 到非 attractor token。

        Args:
            epo_entropy_coef: Beta coefficient for entropy bonus (>0)
            epo_min_entropy_threshold: 若 > 0，當 H >= threshold 時跳過 EPO
                bonus（policy entropy 已足夠高、不需再加壓）
        """

        def __init__(
            self,
            *args,
            epo_entropy_coef: float = 0.05,
            epo_min_entropy_threshold: float = 0.0,
            **kwargs,
        ):
            super().__init__(*args, **kwargs)
            self._epo_coef = epo_entropy_coef
            self._epo_min_threshold = epo_min_entropy_threshold
            # Accumulators for post-training entropy logging
            self._entropy_sum: float = 0.0
            self._entropy_token_count: int = 0

        def compute_loss(
            self,
            model,
            inputs,
            return_outputs: bool = False,
            **kwargs,
        ):
            """Override compute_loss to add entropy bonus.

            EPO loss = SFT_loss - epo_coef * H(pi_theta)

            Note: entropy term is NOT detached — it must influence gradients.
            Only the logging scalar (entropy_mean) is detached.
            """
            # Belt-and-suspenders re-assert: even after the post-get_peft_model
            # re-assertion, eval/predict paths in unsloth (rl.py:254,
            # vision.py:1542) can re-clear UNSLOTH_RETURN_LOGITS=0 mid-training.
            # Setting it here every step is cheap and ensures forward() sees "1".
            os.environ["UNSLOTH_RETURN_LOGITS"] = "1"

            # 取得 SFT loss + model outputs
            sft_loss, outputs = super().compute_loss(
                model, inputs, return_outputs=True, **kwargs
            )

            # 取得 logits（可能為 bf16）
            logits = outputs.logits  # [B, T, V]
            labels = inputs.get("labels")  # [B, T]

            if labels is not None and logits is not None:
                # Shift for next-token prediction
                shift_logits = logits[:, :-1, :].float()  # fp32 避免 bf16 NaN
                shift_labels = labels[:, 1:]
                valid_mask = (shift_labels != -100).float()

                log_probs = torch.nn.functional.log_softmax(
                    shift_logits, dim=-1
                )
                probs = log_probs.exp()
                token_entropy = -(probs * log_probs).sum(dim=-1)  # [B, T-1]

                valid_count = valid_mask.sum().clamp(min=1)
                # entropy_batch 不 detach — 影響 gradient
                entropy_batch = (token_entropy * valid_mask).sum() / valid_count

                # 套用 min_entropy_threshold（若 H 太低才加 bonus）
                if (
                    self._epo_min_threshold > 0.0
                    and entropy_batch.item() >= self._epo_min_threshold
                ):
                    total_loss = sft_loss
                else:
                    # EPO: loss = SFT_loss - coef * H (minus because maximize H)
                    total_loss = sft_loss - self._epo_coef * entropy_batch

                # Logging accumulator（detach 只用於記錄，不影響 gradient）
                self._entropy_sum += entropy_batch.detach().item() * valid_count.item()
                self._entropy_token_count += int(valid_count.item())
            else:
                total_loss = sft_loss

            if return_outputs:
                return total_loss, outputs
            return total_loss

        def get_entropy_mean(self) -> Optional[float]:
            """訓練結束後取得 token-weighted mean entropy。

            Returns:
                float entropy mean，或 None（未收集到任何 token）
            """
            if self._entropy_token_count == 0:
                return None
            return self._entropy_sum / self._entropy_token_count

    return EPOSFTTrainer


# ========== Main worker function ==========


def main():
    params_path = Path(sys.argv[1])
    result_path = Path(sys.argv[2])

    with open(params_path) as f:
        params = json.load(f)

    # 讀取 EPO 參數（預設 0.0 = disabled，向後相容）
    epo_coef: float = float(params.get("epo_entropy_coef", 0.0))
    epo_apply_to: str = str(params.get("epo_apply_to", "red"))
    epo_min_threshold: float = float(params.get("epo_min_entropy_threshold", 0.0))

    result: Dict[str, Any] = {"success": False}

    try:
        # 此時 CUDA_VISIBLE_DEVICES 已由父進程設定，import torch 時生效
        import torch

        print(f"CUDA devices visible: {torch.cuda.device_count()}")
        if torch.cuda.device_count() > 0:
            print(f"Using GPU: {torch.cuda.get_device_name(0)}")
            print(
                f"GPU memory: "
                f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB"
            )
        else:
            raise RuntimeError("No CUDA devices visible in subprocess")

        from unsloth import FastLanguageModel
        from trl import SFTConfig, SFTTrainer
        from datasets import load_dataset

        # Step 1: Load model（子進程中只看到 1 張 GPU = cuda:0）
        print(f"Loading model: {params['base_model']}")
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=params["base_model"],
            max_seq_length=params["max_seq_length"],
            dtype=None,
            load_in_4bit=True,
        )

        model = FastLanguageModel.get_peft_model(
            model,
            r=params["lora_r"],
            target_modules=params["target_modules"],
            lora_alpha=params["lora_alpha"],
            lora_dropout=params["lora_dropout"],
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=42,
        )

        # Re-assert UNSLOTH_RETURN_LOGITS=1: Unsloth's vision.for_training() is
        # invoked internally during model loading for VL models and resets the
        # env var to "0" (unsloth/models/vision.py:1542). Without this re-assert,
        # the model.forward() check in unsloth/models/llama.py:1521 reads "0"
        # and returns empty logits — EPO then fails with "Logits are empty".
        # See dev log 2026-05-04: post-model-load reset bug.
        if epo_coef > 0:
            os.environ["UNSLOTH_RETURN_LOGITS"] = "1"

        # Step 2: Load and format dataset
        print(f"Loading dataset: {params['data_path']}")
        dataset = load_dataset(
            "json",
            data_files=params["data_path"],
            split="train",
        )

        def format_chatml(example):
            text = tokenizer.apply_chat_template(
                example["messages"],
                tokenize=False,
                add_generation_prompt=False,
            )
            return {"text": text}

        dataset = dataset.map(format_chatml)
        print(f"Dataset size: {len(dataset)} samples")

        # Step 3: Train
        output_dir = str(
            Path(params["output_dir"]) / params["run_id"]
        )

        sft_config = SFTConfig(
            output_dir=output_dir,
            num_train_epochs=params["num_train_epochs"],
            per_device_train_batch_size=params["per_device_train_batch_size"],
            gradient_accumulation_steps=params["gradient_accumulation_steps"],
            learning_rate=params["learning_rate"],
            warmup_steps=params.get("warmup_steps", 10),
            fp16=params.get("fp16", False),
            bf16=params.get("bf16", True),
            logging_steps=10,
            save_strategy="no",
            report_to="none",
            seed=42,
            max_seq_length=params["max_seq_length"],
            dataset_text_field="text",
            packing=False,
        )

        # Trainer 選擇：epo_coef > 0 使用 EPOSFTTrainer，否則使用標準 SFTTrainer
        entropy_mean: Optional[float] = None
        if epo_coef > 0:
            print(
                f"EPO enabled: coef={epo_coef}, apply_to={epo_apply_to}, "
                f"min_threshold={epo_min_threshold}"
            )
            EPOSFTTrainer = build_epo_trainer_class()
            trainer = EPOSFTTrainer(
                model=model,
                tokenizer=tokenizer,
                train_dataset=dataset,
                args=sft_config,
                epo_entropy_coef=epo_coef,
                epo_min_entropy_threshold=epo_min_threshold,
            )
        else:
            print("EPO disabled (epo_entropy_coef=0), using stock SFTTrainer")
            trainer = SFTTrainer(
                model=model,
                tokenizer=tokenizer,
                train_dataset=dataset,
                args=sft_config,
            )

        print("Starting SFT training...")
        train_result = trainer.train()
        training_loss = train_result.training_loss
        train_runtime = train_result.metrics.get("train_runtime", 0)
        print(
            f"SFT completed: loss={training_loss:.4f}, "
            f"runtime={train_runtime:.1f}s"
        )

        # 收集 EPO entropy 統計（僅 EPOSFTTrainer）
        epo_warning: Optional[str] = None
        if epo_coef > 0 and hasattr(trainer, "get_entropy_mean"):
            entropy_mean = trainer.get_entropy_mean()
            print(f"EPO entropy_mean: {entropy_mean}")

            # Early-stop warning：entropy > 0.9 * log(V) 時警告
            if entropy_mean is not None:
                # VL processors (e.g. Qwen2_5_VLProcessor) lack .vocab_size;
                # fall back to model.config.vocab_size, then to len(tokenizer).
                vocab_size = (
                    getattr(tokenizer, "vocab_size", None)
                    or getattr(getattr(model, "config", None), "vocab_size", None)
                    or len(tokenizer)
                )
                log_V = math.log(vocab_size)
                threshold = 0.9 * log_V
                if entropy_mean > threshold:
                    epo_warning = (
                        f"entropy too high, suggest reduce coef; "
                        f"entropy_mean={entropy_mean:.3f} > "
                        f"0.9*log(V)={threshold:.3f}"
                    )
                    print(
                        f"[EPO] WARNING: {epo_warning}",
                        file=sys.stderr,
                    )
                    # 同時 log 建議的新 coef
                    suggested_coef = epo_coef / 2
                    print(
                        f"[EPO] entropy_mean={entropy_mean:.3f} > "
                        f"0.9*log(V)={threshold:.3f}; "
                        f"consider reducing epo_entropy_coef from "
                        f"{epo_coef} to {suggested_coef}",
                        file=sys.stderr,
                    )

        # Step 4: Save adapter weights
        adapter_path = Path(params["output_dir"]) / params["run_id"] / "lora_adapter"
        adapter_path.mkdir(parents=True, exist_ok=True)

        model.save_pretrained(str(adapter_path))
        tokenizer.save_pretrained(str(adapter_path))
        print(f"Adapter saved to: {adapter_path}")

        result = {
            "success": True,
            "training_loss": training_loss,
            "train_runtime": train_runtime,
            "adapter_path": str(adapter_path),
            # EPO metrics (None when disabled → JSON null)
            "entropy_mean": entropy_mean,
            "epo_entropy_coef": epo_coef,
        }
        if epo_warning:
            result["epo_warning"] = epo_warning

    except Exception as e:
        import traceback

        result = {
            "success": False,
            "error": str(e),
            "traceback": traceback.format_exc(),
        }
        print(f"ERROR: {e}", file=sys.stderr)

    # Write result
    result_path.parent.mkdir(parents=True, exist_ok=True)
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"Result written to {result_path}")
    print(f"Success: {result['success']}")
    sys.exit(0 if result["success"] else 1)


if __name__ == "__main__":
    main()
