#!/usr/bin/env python3
"""LoRA 訓練子進程 worker。

由 lora_finetuner.py 的 _finetune_in_subprocess() 啟動。
在獨立進程中執行，確保 CUDA_VISIBLE_DEVICES 在 import torch 前生效。

用法：python lora_subprocess_worker.py <params.json> <result.json>

Issue #49: GPU 隔離修復 — 主進程 PyTorch CUDA context 已綁定 GPU 0，
bitsandbytes 4-bit 量化會忽略 device_map，必須在全新子進程中
設定 CUDA_VISIBLE_DEVICES 才能真正隔離 GPU。
"""

import json
import sys
from pathlib import Path


def main():
    params_path = Path(sys.argv[1])
    result_path = Path(sys.argv[2])

    with open(params_path) as f:
        params = json.load(f)

    result = {"success": False}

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
        }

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
