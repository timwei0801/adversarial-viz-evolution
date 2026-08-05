"""
LoRA Fine-tuner for Agent LLM Backbone

Uses Unsloth + TRL SFTTrainer to fine-tune agent LLM backbones
(qwen2.5:14b) using adversarial training episodes.

Pipeline:
1. Collect episodes → ChatML JSONL
2. Unsloth LoRA fine-tune
3. Merge LoRA weights → save full model
4. Convert to GGUF format
5. Register with Ollama via `ollama create`
6. Agent switches to fine-tuned model

Issue #46: Blue Agent LoRA 微調學習機制
Issue #49: Red Agent LoRA 微調學習機制
"""

import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, runtime_checkable

from loguru import logger


@runtime_checkable
class EpisodeCollectorProtocol(Protocol):
    """Protocol for episode collectors compatible with LoRAFineTuner.

    Both EpisodeCollector (Blue) and RedEpisodeCollector implement this.
    """

    @property
    def total_episodes(self) -> int: ...
    def is_ready_for_finetune(self) -> bool: ...
    def get_stats(self) -> Dict[str, Any]: ...
    def save_jsonl(self, output_path: Optional[Path] = None) -> Path: ...


@dataclass
class LoRAConfig:
    """Configuration for LoRA fine-tuning."""

    # Backend: "ollama" (legacy GGUF pipeline) or "vllm" (direct adapter)
    backend: str = "vllm"

    # Base model
    base_model: str = "unsloth/Qwen2.5-14B-Instruct-bnb-4bit"

    # LoRA hyperparameters (Design 6: conservative defaults to reduce overfitting)
    lora_r: int = 8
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

    # Training hyperparameters (Design 6: conservative defaults)
    learning_rate: float = 1e-4
    num_train_epochs: int = 2
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    warmup_steps: int = 10
    max_seq_length: int = 2048
    fp16: bool = False
    bf16: bool = True

    # Output settings
    output_dir: Path = field(default_factory=lambda: Path("outputs/lora_checkpoints"))
    gguf_output_dir: Path = field(default_factory=lambda: Path("outputs/gguf_models"))

    # Ollama settings (used when backend="ollama")
    ollama_model_name: str = "blue-agent-evolved"
    ollama_base_url: str = "http://localhost:11434"

    # vLLM adapter name (used when backend="vllm")
    vllm_adapter_name: str = "blue-agent-evolved"

    # Fine-tune trigger settings
    finetune_every_n_epochs: int = 10
    min_episodes_for_finetune: int = 100

    # GPU device for LoRA training (default GPU 1, GPU 0 reserved for vLLM server)
    training_device: str = "1"

    # GGUF quantization (ignored when backend="vllm")
    gguf_quantization: str = "q4_k_m"

    # Vision model support (VL-7B: uses FastVisionModel instead of FastLanguageModel)
    use_vision_model: bool = False
    finetune_vision_layers: bool = True
    finetune_language_layers: bool = True
    finetune_attention_modules: bool = True
    finetune_mlp_modules: bool = True

    # EPO: Entropy-regularized Policy Optimization (arXiv:2509.22576).
    # Passed through to lora_subprocess_worker.py via params JSON.
    # Default 0.0 disables EPO — backwards compatible with all prior runs.
    # Cold-start SFT always uses coef=0 (enforced in coldstart_finetune).
    epo_entropy_coef: float = 0.0
    epo_apply_to: str = "red"
    epo_min_entropy_threshold: float = 0.0


class LoRAFineTuner:
    """
    Manages LoRA fine-tuning lifecycle for agent LLM backbones.

    Handles the full pipeline from episode collection to Ollama model loading.
    Used by both Blue Agent (#46) and Red Agent (#49).
    """

    def __init__(self, config: Optional[LoRAConfig] = None):
        self.config = config or LoRAConfig()
        self._finetune_count = 0
        self._model = None
        self._tokenizer = None

        # v14 Bug D root-cause fix (2026-05-15): persist cold-start adapter path
        # for GRPO outer loop to read (avoids path reconstruction-by-convention).
        # None until coldstart_finetune() succeeds.
        self.coldstart_adapter_path: Optional[str] = None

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
        """Get the current model identifier (versioned).

        For vLLM backend, returns the adapter name used in API model field.
        For Ollama backend, returns the Ollama model name.
        """
        if self._finetune_count == 0:
            if self.config.backend == "vllm":
                return "Qwen/Qwen2.5-14B-Instruct"  # Base model
            return "qwen2.5:14b"  # Original Ollama model
        if self.config.backend == "vllm":
            return f"{self.config.vllm_adapter_name}-v{self._finetune_count}"
        return f"{self.config.ollama_model_name}:v{self._finetune_count}"

    def should_finetune(self, epoch: int, collector: EpisodeCollectorProtocol) -> bool:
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
        collector: EpisodeCollectorProtocol,
        epoch: int,
    ) -> Dict[str, Any]:
        """
        Execute the full LoRA fine-tuning pipeline.

        For vLLM backend: runs training in a subprocess to ensure GPU isolation
        (CUDA_VISIBLE_DEVICES must be set before import torch).

        For Ollama backend: runs in-process (legacy pipeline).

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

            if self.config.backend == "vllm":
                # vLLM pipeline: train in subprocess for GPU isolation
                sub_result = self._finetune_in_subprocess(data_path, run_id)

                if sub_result.get("success"):
                    result["training_loss"] = sub_result["training_loss"]
                    result["train_runtime"] = sub_result.get("train_runtime")
                    result["adapter_path"] = sub_result["adapter_path"]
                    result["adapter_name"] = self.current_model_name
                    result["success"] = True
                    # EPO metrics: entropy_mean is None when EPO disabled
                    result["entropy_mean"] = sub_result.get("entropy_mean")
                    result["epo_entropy_coef"] = sub_result.get("epo_entropy_coef", 0.0)
                    # EPO early-stop warning (from subprocess; parent logs it)
                    epo_warning = sub_result.get("epo_warning")
                    if epo_warning:
                        result["epo_warning"] = epo_warning
                        logger.warning(f"[EPO] {epo_warning}")
                    logger.info(
                        f"=== LoRA Fine-tuning #{self._finetune_count} completed "
                        f"(vLLM adapter): {self.current_model_name} ==="
                    )
                else:
                    raise RuntimeError(
                        sub_result.get("error", "Unknown subprocess error")
                    )
            else:
                # Ollama pipeline: run in-process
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
            # Free GPU memory (only needed for Ollama in-process path)
            self._cleanup_model()

        self._history.append(result)
        return result

    def coldstart_finetune(self, data_path: Path) -> Dict[str, Any]:
        """Cold-start SFT using pre-generated high-quality data.

        Called before adversarial training begins to give the agent
        a baseline capability. Uses the same subprocess GPU isolation
        as regular finetune().

        Issue #49 Phase 1: Red Agent bootstrap.

        Args:
            data_path: Path to pre-generated JSONL training data

        Returns:
            Dict with fine-tuning results
        """
        self._finetune_count += 1
        run_id = f"coldstart_v{self._finetune_count}"

        logger.info(
            f"=== Cold-start LoRA Fine-tuning #{self._finetune_count} "
            f"from {data_path} ==="
        )

        result: Dict[str, Any] = {
            "run_id": run_id,
            "is_coldstart": True,
            "data_path": str(data_path),
            "success": False,
        }

        try:
            # cold-start does not use EPO per design decision 2026-05-03.
            # Temporarily override coef to 0 so the subprocess worker takes
            # the stock SFTTrainer path regardless of LoRAConfig.epo_entropy_coef.
            original_coef = self.config.epo_entropy_coef
            self.config.epo_entropy_coef = 0.0
            try:
                sub_result = self._finetune_in_subprocess(data_path, run_id)
            finally:
                self.config.epo_entropy_coef = original_coef

            if sub_result.get("success"):
                result["training_loss"] = sub_result["training_loss"]
                result["train_runtime"] = sub_result.get("train_runtime")
                result["adapter_path"] = sub_result["adapter_path"]
                result["adapter_name"] = self.current_model_name
                result["success"] = True
                # v14 Bug D root-cause fix (2026-05-15): persist cold-start
                # adapter path on instance so GRPO outer loop reads ground truth
                # instead of reconstructing-by-convention with wrong getattr defaults.
                self.coldstart_adapter_path = sub_result["adapter_path"]
                logger.info(f"=== Cold-start completed: {self.current_model_name} ===")
            else:
                raise RuntimeError(sub_result.get("error", "Unknown subprocess error"))
        except Exception as e:
            logger.error(f"Cold-start fine-tuning failed: {e}")
            result["error"] = str(e)
            self._finetune_count -= 1
        finally:
            self._cleanup_model()

        self._history.append(result)
        return result

    def _finetune_in_subprocess(
        self,
        data_path: Path,
        run_id: str,
    ) -> Dict[str, Any]:
        """在獨立子進程中執行 LoRA 訓練，確保 GPU 隔離。

        主進程的 PyTorch CUDA context 已綁定 GPU 0（vLLM 推理），
        且 bitsandbytes 4-bit 量化會忽略 device_map。
        必須在全新子進程中設定 CUDA_VISIBLE_DEVICES 才能真正隔離。

        Args:
            data_path: Path to training data JSONL
            run_id: Fine-tuning run identifier

        Returns:
            Dict with training results from subprocess
        """
        # Prepare params for subprocess
        params = {
            "data_path": str(data_path),
            "run_id": run_id,
            "base_model": self.config.base_model,
            "max_seq_length": self.config.max_seq_length,
            "lora_r": self.config.lora_r,
            "lora_alpha": self.config.lora_alpha,
            "lora_dropout": self.config.lora_dropout,
            "target_modules": self.config.target_modules,
            "learning_rate": self.config.learning_rate,
            "num_train_epochs": self.config.num_train_epochs,
            "per_device_train_batch_size": self.config.per_device_train_batch_size,
            "gradient_accumulation_steps": self.config.gradient_accumulation_steps,
            "warmup_steps": self.config.warmup_steps,
            "fp16": self.config.fp16,
            "bf16": self.config.bf16,
            "output_dir": str(self.config.output_dir),
        }

        # Vision model params (used by lora_subprocess_worker_vision.py)
        if self.config.use_vision_model:
            params.update(
                {
                    "use_vision_model": True,
                    "finetune_vision_layers": self.config.finetune_vision_layers,
                    "finetune_language_layers": self.config.finetune_language_layers,
                    "finetune_attention_modules": self.config.finetune_attention_modules,
                    "finetune_mlp_modules": self.config.finetune_mlp_modules,
                }
            )

        # EPO params (arXiv:2509.22576): passed to subprocess worker.
        # Default 0.0 disables EPO entirely — no behaviour change for
        # existing callers that don't set these fields.
        params["epo_entropy_coef"] = self.config.epo_entropy_coef
        params["epo_apply_to"] = self.config.epo_apply_to
        params["epo_min_entropy_threshold"] = self.config.epo_min_entropy_threshold

        params_path = self.config.output_dir / run_id / "subprocess_params.json"
        result_path = self.config.output_dir / run_id / "subprocess_result.json"
        params_path.parent.mkdir(parents=True, exist_ok=True)

        with open(params_path, "w") as f:
            json.dump(params, f, indent=2)

        # Worker script path: vision worker for VL models, text worker for LLMs
        worker_name = (
            "lora_subprocess_worker_vision.py"
            if self.config.use_vision_model
            else "lora_subprocess_worker.py"
        )
        script_path = Path(__file__).parent / worker_name
        if not script_path.exists():
            raise FileNotFoundError(f"Worker script not found: {script_path}")

        # Stop vLLM server before training to free GPU memory.
        # When vLLM and training share the same GPU (e.g. exp5 VL-7B on GPU 1),
        # both cannot fit simultaneously. vLLM will be restarted by
        # register_adapter() after training completes.
        self._stop_vllm_for_training()

        # Launch subprocess with GPU isolation
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = self.config.training_device

        # Unsloth 2024.11+ ships with empty logits unless UNSLOTH_RETURN_LOGITS=1
        # is set before its import. EPO needs raw logits to compute entropy
        # bonus. The worker reads EPO_ENABLED at module load and forwards it
        # to UNSLOTH_RETURN_LOGITS — keep this in env (not just JSON params)
        # so it takes effect before any unsloth import inside the subprocess.
        if self.config.epo_entropy_coef > 0:
            env["EPO_ENABLED"] = "1"

        logger.info(
            f"Launching LoRA subprocess on GPU {self.config.training_device} "
            f"(worker: {script_path})"
        )

        # Tier 3.2 (2026-05-26): bumped from 3600 to 7200 for Blue cold-start
        # on 3000-record Misviz-synth SFT (~561 steps @ ~10s = 93 min).
        # v24g (2026-05-27): bumped 7200 → 14400 (4h) after v24f's 5000-record
        # × 2-epoch dual-format SFT (~624 steps with longer REASONING_PROMPT)
        # hit the 2h ceiling. Handoff §7.4 pre-authorised this bump.
        proc = subprocess.run(
            [sys.executable, str(script_path), str(params_path), str(result_path)],
            env=env,
            capture_output=True,
            text=True,
            timeout=14400,  # 4 hours max
        )

        # Log subprocess output
        if proc.stdout:
            for line in proc.stdout.strip().split("\n"):
                logger.info(f"[subprocess] {line}")
        if proc.stderr:
            for line in proc.stderr.strip().split("\n")[-10:]:
                logger.warning(f"[subprocess:stderr] {line}")

        # Read result
        if not result_path.exists():
            return {
                "success": False,
                "error": (
                    f"Subprocess exited with rc={proc.returncode} "
                    f"but no result file. stderr: {proc.stderr[-500:]}"
                ),
            }

        with open(result_path) as f:
            return json.load(f)

    def _stop_vllm_for_training(self) -> None:
        """Stop vLLM server to free GPU memory before LoRA training.

        When vLLM inference and LoRA training share the same GPU,
        both cannot fit simultaneously. This method kills the vLLM
        server and waits for GPU memory to be released.

        The server will be restarted by VLLMClient.register_adapter()
        after training completes and the new adapter is registered.
        """
        try:
            port = "8001"  # default vLLM port

            # Find vLLM server PIDs on the port
            result = subprocess.run(
                ["lsof", "-ti", f":{port}"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            pids = [p.strip() for p in result.stdout.strip().split("\n") if p.strip()]

            if not pids:
                logger.debug("No vLLM server found on port %s, skipping stop", port)
                return

            logger.info(
                f"Stopping vLLM server (port {port}) before LoRA training "
                f"to free GPU memory..."
            )

            # SIGTERM first
            for pid in pids:
                try:
                    os.kill(int(pid), signal.SIGTERM)
                except ProcessLookupError:
                    pass
            time.sleep(5)

            # SIGKILL stragglers
            for pid in pids:
                try:
                    os.kill(int(pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass

            # Also kill orphan EngineCore workers
            try:
                ps_result = subprocess.run(
                    ["pgrep", "-f", "vllm.entrypoints.openai.api_server"],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                for pid in ps_result.stdout.strip().split("\n"):
                    pid = pid.strip()
                    if pid:
                        try:
                            os.kill(int(pid), signal.SIGKILL)
                        except ProcessLookupError:
                            pass
            except Exception:
                pass

            # Wait for GPU memory to be released
            gpu_id = self.config.training_device
            for _ in range(20):  # max 60 seconds
                time.sleep(3)
                try:
                    gpu_result = subprocess.run(
                        [
                            "nvidia-smi",
                            "--query-gpu=memory.free",
                            "--format=csv,noheader,nounits",
                            "-i",
                            gpu_id,
                        ],
                        capture_output=True,
                        text=True,
                        timeout=10,
                    )
                    free_mb = int(gpu_result.stdout.strip())
                    if free_mb >= 25000:  # need ~25GB for training
                        logger.info(
                            f"GPU {gpu_id} has {free_mb} MiB free, "
                            f"ready for training"
                        )
                        return
                except Exception:
                    pass

            logger.warning("GPU memory may not be fully released, proceeding anyway")

        except Exception as e:
            logger.warning(f"Error stopping vLLM for training: {e}")

    def _load_model(self):
        """Load the base model with Unsloth for LoRA fine-tuning.

        Note: Only used by Ollama backend (in-process path).
        vLLM backend uses _finetune_in_subprocess() instead.
        """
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
        from datasets import load_dataset
        from trl import SFTConfig, SFTTrainer

        # Load dataset
        dataset = load_dataset(  # nosec B615 - local json file
            "json", data_files=str(data_path), split="train"
        )

        # Format for ChatML using tokenizer's apply_chat_template
        def format_chatml(example):
            text = tokenizer.apply_chat_template(
                example["messages"],
                tokenize=False,
                add_generation_prompt=False,
            )
            return {"text": text}

        dataset = dataset.map(format_chatml)

        # SFTConfig (TRL >= 0.24.0 uses SFTConfig instead of TrainingArguments)
        output_dir = self.config.output_dir / run_id
        sft_config = SFTConfig(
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
            max_seq_length=self.config.max_seq_length,
            dataset_text_field="text",
            packing=False,
        )

        # Create trainer
        trainer = SFTTrainer(
            model=model,
            tokenizer=tokenizer,
            train_dataset=dataset,
            args=sft_config,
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
        """Convert merged model to GGUF using llama.cpp directly (more reliable)."""
        gguf_path = self.config.gguf_output_dir / run_id
        gguf_path.mkdir(parents=True, exist_ok=True)

        # Use the merged model path from _merge_and_save
        merged_path = self.config.output_dir / run_id / "merged_model"
        if not merged_path.exists():
            raise FileNotFoundError(f"Merged model not found: {merged_path}")

        # Locate llama.cpp tools
        llama_cpp_dir = Path.home() / ".unsloth" / "llama.cpp"
        convert_script = llama_cpp_dir / "convert_hf_to_gguf.py"
        quantize_bin = llama_cpp_dir / "llama-quantize"

        if not convert_script.exists():
            raise FileNotFoundError(
                f"convert_hf_to_gguf.py not found: {convert_script}"
            )
        if not quantize_bin.exists():
            raise FileNotFoundError(f"llama-quantize not found: {quantize_bin}")

        # Step A: Convert HF to GGUF bf16
        bf16_file = gguf_path / "model-bf16.gguf"
        logger.info(f"Converting HF -> GGUF bf16: {merged_path} -> {bf16_file}")
        result = subprocess.run(
            [
                "python3",
                str(convert_script),
                str(merged_path),
                "--outfile",
                str(bf16_file),
                "--outtype",
                "bf16",
            ],
            capture_output=True,
            text=True,
            timeout=600,
        )
        if result.returncode != 0:
            raise RuntimeError(f"HF->GGUF conversion failed: {result.stderr[-500:]}")
        logger.info(f"bf16 GGUF created: {bf16_file}")

        # Step B: Quantize bf16 -> q4_k_m
        q4_file = gguf_path / "model-q4_k_m.gguf"
        logger.info(f"Quantizing bf16 -> {self.config.gguf_quantization}")
        result = subprocess.run(
            [
                str(quantize_bin),
                str(bf16_file),
                str(q4_file),
                self.config.gguf_quantization,
            ],
            capture_output=True,
            text=True,
            timeout=1200,
        )
        if result.returncode != 0:
            raise RuntimeError(f"Quantization failed: {result.stderr[-500:]}")
        logger.info(f"Quantized GGUF created: {q4_file}")

        # Clean up bf16 file to save disk space
        if bf16_file.exists() and q4_file.exists():
            bf16_file.unlink()
            logger.info("Cleaned up bf16 intermediate file")

        return q4_file

    def _register_ollama(self, gguf_path: Path) -> str:
        """
        Register the GGUF model with Ollama via HTTP API.

        Uses the blob upload + create API to bypass snap filesystem restrictions.
        Pipeline: upload GGUF as blob -> create model referencing blob digest.
        """
        import hashlib
        import json as json_mod

        import requests

        model_name = f"{self.config.ollama_model_name}:v{self._finetune_count}"
        gguf_abs_path = gguf_path.resolve()
        base_url = self.config.ollama_base_url

        # Step 1: Compute SHA256 digest of the GGUF file
        logger.info(f"Computing SHA256 digest for {gguf_abs_path}...")
        sha256 = hashlib.sha256()
        with open(gguf_abs_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192 * 1024), b""):
                sha256.update(chunk)
        digest = f"sha256:{sha256.hexdigest()}"
        logger.info(f"GGUF digest: {digest}")

        # Step 2: Check if blob already exists
        check_resp = requests.head(f"{base_url}/api/blobs/{digest}", timeout=30)
        if check_resp.status_code == 200:
            logger.info("Blob already exists in Ollama, skipping upload")
        else:
            # Step 3: Upload GGUF as blob (streaming)
            file_size = gguf_abs_path.stat().st_size
            logger.info(
                f"Uploading GGUF blob to Ollama " f"({file_size / (1024**3):.1f} GB)..."
            )
            with open(gguf_abs_path, "rb") as f:
                upload_resp = requests.post(
                    f"{base_url}/api/blobs/{digest}",
                    data=f,
                    headers={"Content-Type": "application/octet-stream"},
                    timeout=1800,  # 30 min for large files
                )
            if upload_resp.status_code not in (200, 201):
                raise RuntimeError(
                    f"Blob upload failed (HTTP {upload_resp.status_code}): "
                    f"{upload_resp.text}"
                )
            logger.info("Blob uploaded successfully")

        # Step 4: Create model using the blob digest
        create_payload = {
            "model": model_name,
            "files": {digest: digest},
            "parameters": {
                "temperature": 0.3,
                "num_ctx": self.config.max_seq_length,
                "stop": ["<|im_end|>", "<|endoftext|>"],
            },
        }
        logger.info(f"Creating Ollama model: {model_name}")
        create_resp = requests.post(
            f"{base_url}/api/create",
            json=create_payload,
            timeout=300,
            stream=True,
        )

        # Parse streaming response
        last_status = ""
        for line in create_resp.iter_lines():
            if line:
                status = json_mod.loads(line)
                if "error" in status:
                    raise RuntimeError(f"Ollama create failed: {status['error']}")
                last_status = status.get("status", "")

        if last_status != "success":
            raise RuntimeError(f"Ollama create unexpected status: {last_status}")

        logger.info(f"Ollama model registered: {model_name}")
        return model_name

    def _register_vllm_adapter(self, model, tokenizer, run_id: str) -> Path:
        """Save LoRA adapter weights for vLLM dynamic loading.

        Unlike the Ollama pipeline, vLLM can load LoRA adapters directly
        without merging or GGUF conversion. This preserves full FP16 precision
        and eliminates the quantization-induced JSON format degradation.

        Args:
            model: The fine-tuned model with LoRA weights
            tokenizer: The tokenizer
            run_id: Fine-tuning run identifier

        Returns:
            Path to the saved adapter directory
        """
        adapter_path = self.config.output_dir / run_id / "lora_adapter"
        adapter_path.mkdir(parents=True, exist_ok=True)

        # Save only the LoRA adapter weights (not the full merged model)
        model.save_pretrained(str(adapter_path))
        tokenizer.save_pretrained(str(adapter_path))

        logger.info(
            f"vLLM LoRA adapter saved: {adapter_path} "
            f"(adapter_name={self.current_model_name})"
        )
        return adapter_path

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

    # -----------------------------------------------------------------------
    # v14 GRPO mode: spawn GRPO subprocess worker
    # -----------------------------------------------------------------------

    def train_grpo(
        self,
        prompts_with_metadata: List[Dict[str, Any]],
        epoch: int,
        grpo_config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Execute GRPO training via subprocess worker.

        v14 addition. Compatible interface with finetune() — caller (trainer.py)
        reads the same result dict keys: success, adapter_path, training_loss,
        train_runtime.

        Does NOT use _finetune_count or trigger vLLM stop/start — GRPO runs
        HF generate rollout inside the worker (confirmed in smoke S3/S4).

        Args:
            prompts_with_metadata: List of prompt dicts produced by trainer.py
                outer loop. Each dict has:
                    prompt_text: str
                    image_path: str | None
                    scenario_id: str
                    input_chart_type: str
                    fixed_baseline: float | None
                    ia_weight: float
                    ia_clamp: float
                    detection_threshold: float
            epoch: Current training epoch (used for run_id naming)
            grpo_config: Optional dict with GRPO hyperparameters. If None,
                defaults from LoRAConfig are used (grpo_* prefixed fields).

        Returns:
            Dict with training results. Keys match finetune() output for
            downstream compatibility (trainer.py metric logging).
        """
        self._finetune_count += 1
        run_id = f"grpo_v{self._finetune_count}_epoch{epoch}"

        logger.info(
            f"=== Starting GRPO Training #{self._finetune_count} "
            f"at epoch {epoch} ({len(prompts_with_metadata)} prompts) ==="
        )

        result: Dict[str, Any] = {
            "run_id": run_id,
            "finetune_count": self._finetune_count,
            "epoch": epoch,
            "num_prompts": len(prompts_with_metadata),
            "training_mode": "grpo",
        }

        try:
            grpo_cfg = grpo_config or {}

            # v14 Bug D+F fix (2026-05-15): previous allowlist silently dropped
            # blue_server_url / grpo_use_real_blue / grpo_blue_server_timeout
            # AND prior_adapter_path. Result: worker ran with random LoRA every
            # epoch + keyword-heuristic Blue. Merge grpo_cfg directly instead.
            params: Dict[str, Any] = {
                "run_id": run_id,
                "base_model": self.config.base_model,
                "output_dir": str(self.config.output_dir),
                "lora_r": self.config.lora_r,
                "lora_alpha": self.config.lora_alpha,
                "lora_dropout": self.config.lora_dropout,
                "bf16": self.config.bf16,
                "seed": 42,
                "max_seq_length": self.config.max_seq_length,
                "prompts_with_metadata": prompts_with_metadata,
                # GRPO-specific params (typed defaults, can be overridden by grpo_cfg)
                "grpo_group_size": int(grpo_cfg.get("grpo_group_size", 8)),
                "grpo_max_steps": int(grpo_cfg.get("grpo_max_steps", 1)),
                "grpo_max_completion_length": int(
                    grpo_cfg.get("grpo_max_completion_length", 256)
                ),
                "grpo_temperature": float(grpo_cfg.get("grpo_temperature", 1.0)),
                "grpo_beta": float(grpo_cfg.get("grpo_beta", 0.04)),
                "grpo_simplified_reward": bool(
                    grpo_cfg.get("grpo_simplified_reward", False)
                ),
                "per_device_train_batch_size": int(
                    grpo_cfg.get("per_device_train_batch_size", 1)
                ),
                "gradient_accumulation_steps": int(
                    grpo_cfg.get("gradient_accumulation_steps", 1)
                ),
                "load_in_4bit": False,  # mini-pilot used bfloat16 (not 4bit)
            }
            # Merge any additional grpo_cfg fields not in the typed defaults
            # (e.g. blue_server_url, grpo_use_real_blue, grpo_blue_server_timeout,
            # prior_adapter_path). Worker reads via params.get(...) with own defaults.
            for k, v in grpo_cfg.items():
                if k not in params:
                    params[k] = v

            params_path = self.config.output_dir / run_id / "grpo_params.json"
            result_path = self.config.output_dir / run_id / "grpo_result.json"
            params_path.parent.mkdir(parents=True, exist_ok=True)

            # Serialize — prompts_with_metadata must be JSON-serializable
            with open(params_path, "w") as f:
                json.dump(params, f, indent=2)

            # Worker script
            script_path = Path(__file__).parent / "lora_subprocess_worker_grpo_red.py"
            if not script_path.exists():
                raise FileNotFoundError(f"GRPO worker script not found: {script_path}")

            # NOTE: GRPO uses HF generate — no vLLM server to stop.
            # The outer training loop's vLLM server (if any) stays alive.
            # This is intentional: GRPO worker runs on the same GPU via
            # CUDA_VISIBLE_DEVICES isolation.

            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = self.config.training_device

            logger.info(
                f"Launching GRPO worker on GPU {self.config.training_device} "
                f"(worker: {script_path.name})"
            )

            proc = subprocess.run(
                [
                    sys.executable,
                    str(script_path),
                    str(params_path),
                    str(result_path),
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=7200,  # 2 hour max for GRPO (longer than SFT)
            )

            if proc.stdout:
                for line in proc.stdout.strip().split("\n"):
                    logger.info(f"[grpo-worker] {line}")
            if proc.stderr:
                for line in proc.stderr.strip().split("\n")[-20:]:
                    logger.warning(f"[grpo-worker:stderr] {line}")

            if not result_path.exists():
                raise RuntimeError(
                    f"GRPO worker exited with rc={proc.returncode} "
                    f"but no result file. stderr: {proc.stderr[-500:]}"
                )

            with open(result_path) as f:
                raw_sub_result = json.load(f)

            # v15 Phase 1: route worker JSON through GRPOWorkerResult so
            # unknown keys raise a loguru warning (kills the allowlist-drop
            # antipattern — master spec §4 陷阱 2). The schema covers every
            # field the v14b Red worker writes, so a clean v14b run produces
            # zero warnings; only future schema drift fires.
            from .grpo_result_schema import GRPOWorkerResult

            sub_result_obj = GRPOWorkerResult.from_dict(raw_sub_result)
            sub_result = sub_result_obj.to_dict()

            if sub_result.get("success"):
                # Bug M follow-up (2026-05-15) + v15 Phase 1: copy verbatim
                # via the schema-validated dict, then overlay trainer-controlled
                # fields. Round-tripping through GRPOWorkerResult means every
                # diagnostic field the worker writes is forwarded, *and*
                # silently-added worker fields trigger a warning instead of
                # being swallowed.
                result.update(sub_result)
                result["success"] = True
                result["adapter_name"] = self.current_model_name
                logger.info(
                    f"=== GRPO Training #{self._finetune_count} completed "
                    f"(adapter: {result['adapter_path']}, "
                    f"reward_mean={result.get('reward_mean', 0):.4f}) ==="
                )
            else:
                raise RuntimeError(
                    sub_result.get("error") or "Unknown GRPO worker error"
                )

        except Exception as e:
            logger.error(f"GRPO training failed: {e}")
            result["success"] = False
            result["error"] = str(e)
            # Rollback count so next epoch retries
            self._finetune_count -= 1

        finally:
            self._cleanup_model()

        self._history.append(result)
        return result

    def train_grpo_blue(
        self,
        prompts_with_metadata: List[Dict[str, Any]],
        epoch: int,
        grpo_config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Execute Blue GRPO training via the v15 Phase 2 subprocess worker.

        Mirror of :meth:`train_grpo` (Red) — same JSON-on-disk contract via
        :class:`GRPOWorkerResult`.  Differences:

        * Worker module: ``lora_subprocess_worker_grpo_blue``
        * Param dict carries Blue-specific fields:
            ``blue_base_model``, ``blue_grpo_reward_alpha``,
            ``blue_grpo_reward_beta``, ``blue_grpo_temperature``,
            ``blue_grpo_beta``, ``blue_grpo_max_completion_length``,
            ``blue_grpo_group_size``, ``blue_grpo_learning_rate``,
            ``blue_grpo_warmup_ratio``, ``blue_grpo_max_steps``
        * ``prior_adapter_path`` is passed through verbatim from
          ``grpo_config`` (the caller — trainer's outer loop — is
          responsible for resolving it via ``_resolve_prior_adapter("blue")``).
        * Output namespace: ``outputs/.../blue_grpo_v{N}_epoch{N-1}/`` — same
          ``run_id`` shape as Red but ``blue_`` prefixed so the two never
          collide on disk.

        Args:
            prompts_with_metadata: List of attack metadata dicts, one per
                rendered Red attack.  Each dict must contain at least
                ``attack_image_path`` (str) and ``ground_truth_label``
                ("misleading" | "valid").  Schema documented in
                ``lora_subprocess_worker_grpo_blue.py`` (master spec §7.2).
            epoch: Current training epoch (used for run_id naming).
            grpo_config: Optional dict with Blue-side hyperparameters.  Any
                extra keys (e.g. ``prior_adapter_path``) are merged into
                params verbatim — worker reads via ``params.get(...)`` with
                its own defaults so unknown keys are harmless.

        Returns:
            Dict matching :meth:`train_grpo` shape — caller can pull
            ``adapter_path``, ``training_loss``, ``train_runtime``,
            ``reward_mean``, etc.  Round-tripped through
            :class:`GRPOWorkerResult` so schema drift triggers a loguru
            warning (no allowlist drop).
        """
        self._finetune_count += 1
        run_id = f"blue_grpo_v{self._finetune_count}_epoch{epoch}"

        logger.info(
            f"=== Starting Blue GRPO Training #{self._finetune_count} "
            f"at epoch {epoch} ({len(prompts_with_metadata)} prompts) ==="
        )

        result: Dict[str, Any] = {
            "run_id": run_id,
            "finetune_count": self._finetune_count,
            "epoch": epoch,
            "num_prompts": len(prompts_with_metadata),
            "training_mode": "grpo_blue",
        }

        try:
            grpo_cfg = grpo_config or {}

            # Typed defaults first (mirror Red's pattern).  Caller can
            # override via grpo_cfg keys; extra keys merged verbatim below.
            params: Dict[str, Any] = {
                "run_id": run_id,
                # Blue model — separate field from Red's ``base_model`` to
                # let a single LoRAFineTuner instance drive both agents
                # without ambiguity.  Worker also accepts the legacy
                # ``base_model`` key as a fallback if Blue field missing.
                "blue_base_model": grpo_cfg.get(
                    "blue_base_model",
                    getattr(
                        self.config,
                        "blue_base_model",
                        "unsloth/Qwen2.5-VL-7B-Instruct",
                    ),
                ),
                "output_dir": str(self.config.output_dir),
                "lora_r": self.config.lora_r,
                "lora_alpha": self.config.lora_alpha,
                "lora_dropout": self.config.lora_dropout,
                "bf16": self.config.bf16,
                "seed": 42,
                "max_seq_length": self.config.max_seq_length,
                "prompts_with_metadata": prompts_with_metadata,
                # Blue-specific GRPO hyperparameters (typed defaults match
                # master spec §6.2 + §7.2; can be overridden via grpo_cfg).
                "blue_grpo_group_size": int(grpo_cfg.get("blue_grpo_group_size", 8)),
                "blue_grpo_max_steps": int(grpo_cfg.get("blue_grpo_max_steps", 1)),
                "blue_grpo_max_completion_length": int(
                    grpo_cfg.get("blue_grpo_max_completion_length", 512)
                ),
                "blue_grpo_temperature": float(
                    grpo_cfg.get("blue_grpo_temperature", 0.7)
                ),
                "blue_grpo_beta": float(grpo_cfg.get("blue_grpo_beta", 0.10)),
                "blue_grpo_reward_alpha": float(
                    grpo_cfg.get("blue_grpo_reward_alpha", 0.6)
                ),
                "blue_grpo_reward_beta": float(
                    grpo_cfg.get("blue_grpo_reward_beta", 0.4)
                ),
                "blue_grpo_learning_rate": float(
                    grpo_cfg.get("blue_grpo_learning_rate", 5e-5)
                ),
                "blue_grpo_warmup_ratio": float(
                    grpo_cfg.get("blue_grpo_warmup_ratio", 0.0)
                ),
                "per_device_train_batch_size": int(
                    grpo_cfg.get("per_device_train_batch_size", 1)
                ),
                "gradient_accumulation_steps": int(
                    grpo_cfg.get("gradient_accumulation_steps", 1)
                ),
                "load_in_4bit": False,
            }
            # Merge any additional grpo_cfg fields not in the typed defaults
            # (e.g. ``prior_adapter_path``).  Worker reads via
            # ``params.get(...)`` with its own defaults — extra keys are
            # harmless.  Matches Red's anti-allowlist-drop pattern.
            for k, v in grpo_cfg.items():
                if k not in params:
                    params[k] = v

            params_path = self.config.output_dir / run_id / "grpo_params.json"
            result_path = self.config.output_dir / run_id / "grpo_result.json"
            params_path.parent.mkdir(parents=True, exist_ok=True)

            with open(params_path, "w") as f:
                json.dump(params, f, indent=2)

            script_path = Path(__file__).parent / "lora_subprocess_worker_grpo_blue.py"
            if not script_path.exists():
                raise FileNotFoundError(
                    f"Blue GRPO worker script not found: {script_path}"
                )

            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = self.config.training_device

            logger.info(
                f"Launching Blue GRPO worker on GPU "
                f"{self.config.training_device} (worker: {script_path.name})"
            )

            proc = subprocess.run(
                [
                    sys.executable,
                    str(script_path),
                    str(params_path),
                    str(result_path),
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=7200,
            )

            if proc.stdout:
                for line in proc.stdout.strip().split("\n"):
                    logger.info(f"[blue-grpo-worker] {line}")
            if proc.stderr:
                for line in proc.stderr.strip().split("\n")[-20:]:
                    logger.warning(f"[blue-grpo-worker:stderr] {line}")

            if not result_path.exists():
                raise RuntimeError(
                    f"Blue GRPO worker exited with rc={proc.returncode} "
                    f"but no result file. stderr: {proc.stderr[-500:]}"
                )

            with open(result_path) as f:
                raw_sub_result = json.load(f)

            # v15 Phase 1 invariant: route worker JSON through
            # GRPOWorkerResult so unknown keys warn instead of being
            # silently swallowed (master spec §4 trap 2).
            from .grpo_result_schema import GRPOWorkerResult

            sub_result_obj = GRPOWorkerResult.from_dict(raw_sub_result)
            sub_result = sub_result_obj.to_dict()

            if sub_result.get("success"):
                # Verbatim merge — no allowlist drop.  Trainer-controlled
                # fields (run_id, finetune_count, training_mode) are
                # overlaid AFTER the merge so they win on collision.
                result.update(sub_result)
                result["run_id"] = run_id
                result["finetune_count"] = self._finetune_count
                result["epoch"] = epoch
                result["training_mode"] = "grpo_blue"
                result["adapter_name"] = f"blue-agent-evolved-v{self._finetune_count}"
                logger.info(
                    f"=== Blue GRPO Training #{self._finetune_count} "
                    f"completed (adapter: {result['adapter_path']}, "
                    f"reward_mean={result.get('reward_mean', 0):.4f}) ==="
                )
            else:
                raise RuntimeError(
                    sub_result.get("error") or "Unknown Blue GRPO worker error"
                )

        except Exception as e:
            logger.error(f"Blue GRPO training failed: {e}")
            result["success"] = False
            result["error"] = str(e)
            # Rollback count so next epoch retries with the same run_id.
            self._finetune_count -= 1

        finally:
            self._cleanup_model()

        self._history.append(result)
        return result

    def get_history(self) -> List[Dict[str, Any]]:
        """Get fine-tuning history."""
        return self._history.copy()

    def get_summary(self) -> Dict[str, Any]:
        """Get summary of all fine-tuning runs.

        EPO fields (entropy_mean, epo_entropy_coef, epo_warning) are surfaced
        per-finetune for paper-level reproducibility — without them, smoke
        runs cannot verify EPO actually fired (run 4 incident, 2026-05-05).
        """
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
                    "adapter_name": h.get("adapter_name"),
                    "adapter_path": h.get("adapter_path"),
                    # EPO metrics — present for vLLM finetune rounds when
                    # epo_entropy_coef > 0; None for cold-start and non-EPO.
                    "entropy_mean": h.get("entropy_mean"),
                    "epo_entropy_coef": h.get("epo_entropy_coef"),
                    "epo_warning": h.get("epo_warning"),
                }
                for h in self._history
            ],
        }
