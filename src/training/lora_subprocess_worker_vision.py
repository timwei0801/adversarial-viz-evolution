#!/usr/bin/env python3
"""LoRA training subprocess worker for Vision-Language models.

Uses Unsloth FastVisionModel (instead of FastLanguageModel) to fine-tune
Qwen2.5-VL with LoRA applied to both vision encoder and language model.

Spawned by lora_finetuner.py._finetune_in_subprocess() when
LoRAConfig.use_vision_model=True.

Key differences from lora_subprocess_worker.py (text-only):
    - Uses FastVisionModel.from_pretrained / .get_peft_model
    - Supports finetune_vision_layers / finetune_language_layers flags
    - Dataset format: multimodal messages with {"type": "image"} entries
    - Uses UnslothVisionDataCollator for image+text batching
    - target_modules handled by Unsloth (regex), not passed explicitly

Usage: python lora_subprocess_worker_vision.py <params.json> <result.json>

Issue #49 Phase 2: VL-7B adversarial training with vision encoder LoRA.
"""

import json
import os
import sys
from pathlib import Path

# Unsloth 2024.11+ breaking change: see lora_subprocess_worker.py for context.
# Defensive: vision worker does not currently use EPO (apply_to='red' uses the
# text worker), but mirror the env-var bridge so future EPO-on-Blue works.
if os.environ.get("EPO_ENABLED") == "1":
    os.environ["UNSLOTH_RETURN_LOGITS"] = "1"


def main():
    params_path = Path(sys.argv[1])
    result_path = Path(sys.argv[2])

    with open(params_path) as f:
        params = json.load(f)

    result = {"success": False}

    try:
        # CUDA_VISIBLE_DEVICES is already set by parent process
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

        from PIL import Image
        from trl import SFTConfig, SFTTrainer
        from unsloth import FastVisionModel
        from unsloth.trainer import UnslothVisionDataCollator

        # Step 1: Load vision model
        print(f"Loading vision model: {params['base_model']}")
        model, tokenizer = FastVisionModel.from_pretrained(
            model_name=params["base_model"],
            load_in_4bit=True,
            use_gradient_checkpointing="unsloth",
        )

        # Step 2: Apply LoRA with vision layer control
        finetune_vision = params.get("finetune_vision_layers", True)
        finetune_language = params.get("finetune_language_layers", True)
        finetune_attention = params.get("finetune_attention_modules", True)
        finetune_mlp = params.get("finetune_mlp_modules", True)

        print(
            f"Applying LoRA: r={params['lora_r']}, alpha={params['lora_alpha']}, "
            f"vision={finetune_vision}, language={finetune_language}, "
            f"attention={finetune_attention}, mlp={finetune_mlp}"
        )

        model = FastVisionModel.get_peft_model(
            model,
            finetune_vision_layers=finetune_vision,
            finetune_language_layers=finetune_language,
            finetune_attention_modules=finetune_attention,
            finetune_mlp_modules=finetune_mlp,
            r=params["lora_r"],
            lora_alpha=params["lora_alpha"],
            lora_dropout=params.get("lora_dropout", 0.0),
            bias="none",
            random_state=42,
        )

        # Step 3: Load and format dataset
        # Each line in JSONL has:
        #   "messages": [...] (ChatML text format)
        #   "chart_image_path": "/path/to/chart.png" (optional)
        #
        # For vision training, we rebuild messages with image content.
        print(f"Loading dataset: {params['data_path']}")
        samples = []
        skipped = 0

        with open(params["data_path"]) as f:
            for line in f:
                entry = json.loads(line)
                image_path = entry.get("chart_image_path")

                if not image_path or not Path(image_path).exists():
                    # No image available — use text-only format
                    # (FastVisionModel handles mixed text/vision batches)
                    skipped += 1
                    continue

                # Load image and cap resolution to avoid token overflow
                # (matches vLLM's --mm-processor-kwargs max_pixels=1048576 ≈ 1024x1024)
                img = Image.open(image_path).convert("RGB")
                max_side = 1024
                if max(img.size) > max_side:
                    img.thumbnail((max_side, max_side), Image.LANCZOS)

                # Rebuild messages in Unsloth vision format:
                # user: [image, text], assistant: [text]
                original_messages = entry["messages"]

                # Extract system prompt, user text, assistant text
                system_content = ""
                user_text = ""
                assistant_text = ""
                for msg in original_messages:
                    if msg["role"] == "system":
                        system_content = msg["content"]
                    elif msg["role"] == "user":
                        user_text = msg["content"]
                    elif msg["role"] == "assistant":
                        assistant_text = msg["content"]

                vision_messages = {
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image", "image": img},
                                {"type": "text", "text": user_text},
                            ],
                        },
                        {
                            "role": "assistant",
                            "content": [
                                {"type": "text", "text": assistant_text},
                            ],
                        },
                    ]
                }

                # Add system prompt if present
                if system_content:
                    vision_messages["messages"].insert(
                        0,
                        {
                            "role": "system",
                            "content": [
                                {"type": "text", "text": system_content},
                            ],
                        },
                    )

                samples.append(vision_messages)

        print(
            f"Dataset: {len(samples)} vision samples loaded, "
            f"{skipped} skipped (no image)"
        )

        if len(samples) == 0:
            raise RuntimeError(
                "No vision training samples available. "
                "Ensure episode_collector saved chart images."
            )

        FastVisionModel.for_training(model)

        # Re-assert UNSLOTH_RETURN_LOGITS=1: FastVisionModel.for_training()
        # explicitly sets the env var to "0" (unsloth/models/vision.py:1542).
        # If EPO is enabled, we must override that reset so model.forward()
        # returns logits during compute_loss. Vision worker doesn't currently
        # use EPOSFTTrainer (apply_to='red' uses the text worker), but if
        # EPO_ENABLED was passed in env we honor it for future EPO-on-Blue.
        if os.environ.get("EPO_ENABLED") == "1":
            os.environ["UNSLOTH_RETURN_LOGITS"] = "1"

        # Step 4: Train
        output_dir = str(Path(params["output_dir"]) / params["run_id"])

        print("Starting vision SFT training...")
        trainer = SFTTrainer(
            model=model,
            tokenizer=tokenizer,
            data_collator=UnslothVisionDataCollator(model, tokenizer),
            train_dataset=samples,
            args=SFTConfig(
                output_dir=output_dir,
                num_train_epochs=params["num_train_epochs"],
                per_device_train_batch_size=params.get(
                    "per_device_train_batch_size", 2
                ),
                gradient_accumulation_steps=params.get(
                    "gradient_accumulation_steps", 4
                ),
                learning_rate=params["learning_rate"],
                warmup_steps=params.get("warmup_steps", 10),
                fp16=params.get("fp16", False),
                bf16=params.get("bf16", True),
                logging_steps=10,
                save_strategy="no",
                report_to="none",
                seed=42,
                max_seq_length=params.get("max_seq_length", 2048),
                remove_unused_columns=False,
                dataset_text_field="",
                dataset_kwargs={"skip_prepare_dataset": True},
                dataset_num_proc=1,
            ),
        )

        train_result = trainer.train()
        training_loss = train_result.training_loss
        train_runtime = train_result.metrics.get("train_runtime", 0)
        print(
            f"Vision SFT completed: loss={training_loss:.4f}, "
            f"runtime={train_runtime:.1f}s"
        )

        # Step 5: Save adapter weights
        adapter_path = Path(params["output_dir"]) / params["run_id"] / "lora_adapter"
        adapter_path.mkdir(parents=True, exist_ok=True)

        model.save_pretrained(str(adapter_path))
        tokenizer.save_pretrained(str(adapter_path))
        print(f"Vision LoRA adapter saved to: {adapter_path}")

        result = {
            "success": True,
            "training_loss": training_loss,
            "train_runtime": train_runtime,
            "adapter_path": str(adapter_path),
            "vision_samples": len(samples),
            "skipped_samples": skipped,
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
