"""
LoRA Fine-tuner for Blue Agent

Uses Unsloth + TRL SFTTrainer to fine-tune the Blue Agent's LLM backbone
(qwen2.5:14b) using adversarial training episodes.

Pipeline:
1. Collect episodes → ChatML JSONL
2. Unsloth LoRA fine-tune
3. Merge LoRA weights → save full model
4. Convert to GGUF format
5. Register with Ollama via `ollama create`
6. Blue Agent switches to fine-tuned model

Issue #46: Blue Agent LoRA 微調學習機制
"""

import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from loguru import logger

from .episode_collector import EpisodeCollector


@dataclass
class LoRAConfig:
    """Configuration for LoRA fine-tuning."""

    # Base model
    base_model: str = "unsloth/Qwen2.5-14B-Instruct-bnb-4bit"

    # LoRA hyperparameters
    lora_r: int = 16
    lora_alpha: int = 16
    lora_dropout: float = 0.0
    target_modules: List[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )

    # Training hyperparameters
    learning_rate: float = 2e-4
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    warmup_steps: int = 10
    max_seq_length: int = 2048
    fp16: bool = False
    bf16: bool = True

    # Output settings
    output_dir: Path = field(default_factory=lambda: Path("outputs/lora_checkpoints"))
    gguf_output_dir: Path = field(default_factory=lambda: Path("outputs/gguf_models"))

    # Ollama settings
    ollama_model_name: str = "blue-agent-evolved"
    ollama_base_url: str = "http://localhost:11434"

    # Fine-tune trigger settings
    finetune_every_n_epochs: int = 10
    min_episodes_for_finetune: int = 100

    # GGUF quantization
    gguf_quantization: str = "q4_k_m"  # Good balance of quality and size


class LoRAFineTuner:
    """
    Manages LoRA fine-tuning lifecycle for Blue Agent.

    Handles the full pipeline from episode collection to Ollama model loading.
    """

    def __init__(self, config: Optional[LoRAConfig] = None):
        self.config = config or LoRAConfig()
        self._finetune_count = 0
        self._model = None
        self._tokenizer = None

        # Track fine-tuning history
        self._history: List[Dict[str, Any]] = []

        # Ensure output directories exist
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        self.config.gguf_output_dir.mkdir(parents=True, exist_ok=True)

    @property
    def finetune_count(self) -> int:
        return self._finetune_count

    @property
    def current_model_name(self) -> str:
        """Get the current Ollama model name (versioned)."""
        if self._finetune_count == 0:
            return "qwen2.5:14b"  # Original model
        return f"{self.config.ollama_model_name}:v{self._finetune_count}"

    def should_finetune(self, epoch: int, collector: EpisodeCollector) -> bool:
        """
        Check if fine-tuning should be triggered.

        Args:
            epoch: Current training epoch
            collector: Episode collector with training data

        Returns:
            True if fine-tuning should be triggered
        """
        # Check epoch interval
        if (epoch + 1) % self.config.finetune_every_n_epochs != 0:
            return False

        # Check if we have enough data
        if not collector.is_ready_for_finetune():
            logger.info(
                f"Epoch {epoch}: Not enough episodes for fine-tuning "
                f"({collector.total_episodes} < {self.config.min_episodes_for_finetune})"
            )
            return False

        return True

    def finetune(
        self,
        collector: EpisodeCollector,
        epoch: int,
    ) -> Dict[str, Any]:
        """
        Execute the full LoRA fine-tuning pipeline.

        Steps:
        1. Save training data as JSONL
        2. Load base model with Unsloth
        3. Fine-tune with SFT
        4. Merge LoRA → save merged model
        5. Convert to GGUF
        6. Register with Ollama

        Args:
            collector: Episode collector with training data
            epoch: Current training epoch

        Returns:
            Dict with fine-tuning results and metrics
        """
        self._finetune_count += 1
        run_id = f"finetune_v{self._finetune_count}_epoch{epoch}"

        logger.info(
            f"=== Starting LoRA Fine-tuning #{self._finetune_count} "
            f"at epoch {epoch} ==="
        )
        logger.info(f"Episodes: {collector.get_stats()}")

        result: Dict[str, Any] = {
            "run_id": run_id,
            "finetune_count": self._finetune_count,
            "epoch": epoch,
            "episodes_stats": collector.get_stats(),
        }

        try:
            # Step 1: Save training data
            data_path = self.config.output_dir / run_id / "training_data.jsonl"
            data_path.parent.mkdir(parents=True, exist_ok=True)
            collector.save_jsonl(data_path)
            result["data_path"] = str(data_path)
            result["num_samples"] = collector.total_episodes

            # Step 2: Load model with Unsloth
            logger.info("Step 2: Loading base model with Unsloth...")
            model, tokenizer = self._load_model()

            # Step 3: Fine-tune
            logger.info("Step 3: Fine-tuning with SFT...")
            train_result = self._run_sft(model, tokenizer, data_path, run_id)
            result["training_loss"] = train_result.get("training_loss")
            result["train_runtime"] = train_result.get("train_runtime")

            # Step 4: Merge and save
            logger.info("Step 4: Merging LoRA weights...")
            merged_path = self._merge_and_save(model, tokenizer, run_id)
            result["merged_path"] = str(merged_path)

            # Step 5: Convert to GGUF
            logger.info("Step 5: Converting to GGUF...")
            gguf_path = self._convert_to_gguf(model, tokenizer, run_id)
            result["gguf_path"] = str(gguf_path)

            # Step 6: Register with Ollama
            logger.info("Step 6: Registering with Ollama...")
            model_name = self._register_ollama(gguf_path)
            result["ollama_model_name"] = model_name

            result["success"] = True
            logger.info(
                f"=== LoRA Fine-tuning #{self._finetune_count} completed: "
                f"{model_name} ==="
            )

        except Exception as e:
            logger.error(f"LoRA fine-tuning failed: {e}")
            result["success"] = False
            result["error"] = str(e)
            # Rollback: decrement count so we retry next time
            self._finetune_count -= 1

        finally:
            # Free GPU memory
            self._cleanup_model()

        self._history.append(result)
        return result

    def _load_model(self):
        """Load the base model with Unsloth for LoRA fine-tuning."""
        from unsloth import FastLanguageModel

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=self.config.base_model,
            max_seq_length=self.config.max_seq_length,
            dtype=None,  # Auto-detect
            load_in_4bit=True,
        )

        # Apply LoRA
        model = FastLanguageModel.get_peft_model(
            model,
            r=self.config.lora_r,
            target_modules=self.config.target_modules,
            lora_alpha=self.config.lora_alpha,
            lora_dropout=self.config.lora_dropout,
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=42,
        )

        self._model = model
        self._tokenizer = tokenizer
        return model, tokenizer

    def _run_sft(
        self,
        model,
        tokenizer,
        data_path: Path,
        run_id: str,
    ) -> Dict[str, Any]:
        """Run SFT training using TRL SFTTrainer."""
        from transformers import TrainingArguments
        from trl import SFTTrainer

        from datasets import load_dataset

        # Load dataset
        dataset = load_dataset("json", data_files=str(data_path), split="train")

        # Format for ChatML using tokenizer's apply_chat_template
        def format_chatml(example):
            text = tokenizer.apply_chat_template(
                example["messages"],
                tokenize=False,
                add_generation_prompt=False,
            )
            return {"text": text}

        dataset = dataset.map(format_chatml)

        # Training arguments
        output_dir = self.config.output_dir / run_id
        training_args = TrainingArguments(
            output_dir=str(output_dir),
            num_train_epochs=self.config.num_train_epochs,
            per_device_train_batch_size=self.config.per_device_train_batch_size,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            learning_rate=self.config.learning_rate,
            warmup_steps=self.config.warmup_steps,
            fp16=self.config.fp16,
            bf16=self.config.bf16,
            logging_steps=10,
            save_strategy="no",  # We save manually after merge
            report_to="none",  # Don't conflict with wandb in trainer
            seed=42,
        )

        # Create trainer
        trainer = SFTTrainer(
            model=model,
            tokenizer=tokenizer,
            train_dataset=dataset,
            args=training_args,
            max_seq_length=self.config.max_seq_length,
            dataset_text_field="text",
            packing=False,
        )

        # Train
        train_result = trainer.train()

        metrics = {
            "training_loss": train_result.training_loss,
            "train_runtime": train_result.metrics.get("train_runtime", 0),
            "train_samples_per_second": train_result.metrics.get(
                "train_samples_per_second", 0
            ),
        }

        logger.info(
            f"SFT training completed: loss={metrics['training_loss']:.4f}, "
            f"runtime={metrics['train_runtime']:.1f}s"
        )
        return metrics

    def _merge_and_save(self, model, tokenizer, run_id: str) -> Path:
        """Merge LoRA weights into base model and save."""
        merged_path = self.config.output_dir / run_id / "merged_model"
        merged_path.mkdir(parents=True, exist_ok=True)

        # Save merged model (16-bit for GGUF conversion)
        model.save_pretrained_merged(
            str(merged_path),
            tokenizer,
            save_method="merged_16bit",
        )

        logger.info(f"Merged model saved to {merged_path}")
        return merged_path

    def _convert_to_gguf(self, model, tokenizer, run_id: str) -> Path:
        """Convert merged model to GGUF format using Unsloth."""
        gguf_path = self.config.gguf_output_dir / run_id
        gguf_path.mkdir(parents=True, exist_ok=True)

        # Unsloth's built-in GGUF conversion
        model.save_pretrained_gguf(
            str(gguf_path),
            tokenizer,
            quantization_method=self.config.gguf_quantization,
        )

        # Find the generated GGUF file
        gguf_files = list(gguf_path.glob("*.gguf"))
        if not gguf_files:
            raise FileNotFoundError(f"No GGUF file found in {gguf_path}")

        gguf_file = gguf_files[0]
        logger.info(f"GGUF model saved: {gguf_file}")
        return gguf_file

    def _register_ollama(self, gguf_path: Path) -> str:
        """
        Register the GGUF model with Ollama.

        Creates a Modelfile and runs `ollama create`.
        """
        model_name = f"{self.config.ollama_model_name}:v{self._finetune_count}"

        # Create Modelfile
        modelfile_content = (
            f"FROM {gguf_path}\n"
            f"PARAMETER temperature 0.3\n"
            f"PARAMETER num_ctx {self.config.max_seq_length}\n"
            f"PARAMETER stop <|im_end|>\n"
            f"PARAMETER stop <|endoftext|>\n"
        )

        # Write Modelfile to temp location
        modelfile_path = gguf_path.parent / "Modelfile"
        modelfile_path.write_text(modelfile_content)

        # Run ollama create
        cmd = ["ollama", "create", model_name, "-f", str(modelfile_path)]
        logger.info(f"Running: {' '.join(cmd)}")

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=600,  # 10 min timeout
        )

        if result.returncode != 0:
            raise RuntimeError(
                f"ollama create failed: {result.stderr}\n{result.stdout}"
            )

        logger.info(f"Ollama model registered: {model_name}")
        return model_name

    def _cleanup_model(self) -> None:
        """Free GPU memory by deleting loaded model."""
        if self._model is not None:
            del self._model
            self._model = None
        if self._tokenizer is not None:
            del self._tokenizer
            self._tokenizer = None

        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def get_history(self) -> List[Dict[str, Any]]:
        """Get fine-tuning history."""
        return self._history.copy()

    def get_summary(self) -> Dict[str, Any]:
        """Get summary of all fine-tuning runs."""
        return {
            "total_finetune_runs": self._finetune_count,
            "current_model": self.current_model_name,
            "history": [
                {
                    "run_id": h.get("run_id"),
                    "success": h.get("success"),
                    "training_loss": h.get("training_loss"),
                    "num_samples": h.get("num_samples"),
                    "ollama_model_name": h.get("ollama_model_name"),
                }
                for h in self._history
            ],
        }
