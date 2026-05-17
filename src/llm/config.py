"""LLM 設定模組

定義 LLM 相關的設定類別，支援從環境變數載入。
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings


class LLMProvider(str, Enum):
    """支援的 LLM 提供者"""

    OLLAMA = "ollama"
    ANTHROPIC = "anthropic"
    VLLM = "vllm"


class LLMSettings(BaseSettings):
    """LLM 設定，從環境變數載入"""

    # 主要設定
    provider: LLMProvider = Field(
        default=LLMProvider.OLLAMA,
        description="LLM 提供者選擇",
    )

    # Ollama 設定
    ollama_base_url: str = Field(
        default="http://localhost:11434",
        description="Ollama API 基礎 URL",
    )
    ollama_text_model: str = Field(
        default="qwen3:14b",
        description="Ollama 文字模型",
    )
    ollama_vision_model: str = Field(
        default="llava:13b",
        description="Ollama 視覺模型",
    )
    ollama_timeout: int = Field(
        default=120,
        description="Ollama 請求超時（秒）",
    )

    # vLLM 設定
    vllm_base_url: str = Field(
        default="http://localhost:8001",
        description="vLLM OpenAI-compatible API 基礎 URL",
    )
    vllm_model: str = Field(
        default="Qwen/Qwen2.5-14B-Instruct",
        description="vLLM 基礎模型名稱",
    )
    vllm_timeout: int = Field(
        default=120,
        description="vLLM 請求超時（秒）",
    )

    # vLLM server 啟動設定（用於 VLLMClient._restart_vllm_with_adapters）
    vllm_gpu_id: str = Field(
        default="0",
        description="CUDA_VISIBLE_DEVICES for vLLM server process",
    )
    vllm_gpu_memory_utilization: float = Field(
        default=0.85,
        ge=0.1,
        le=0.95,
        description="vLLM --gpu-memory-utilization",
    )
    vllm_max_model_len: Optional[int] = Field(
        default=None,
        description="vLLM --max-model-len (None = model default)",
    )
    vllm_min_gpu_free_mb: int = Field(
        default=50000,
        description="Minimum free GPU memory (MiB) before starting vLLM",
    )
    vllm_compat_patch_dir: Optional[str] = Field(
        default=None,
        description="Path to sitecustomize.py patch dir (injected via PYTHONPATH)",
    )
    vllm_mm_limit_per_prompt: Optional[str] = Field(
        default=None,
        description='vLLM --limit-mm-per-prompt JSON, e.g. {"image": 1}',
    )
    vllm_enable_tower_connector_lora: bool = Field(
        default=False,
        description="Enable vision encoder LoRA (vLLM PR #26674)",
    )

    # Anthropic 設定
    anthropic_api_key: Optional[str] = Field(
        default=None,
        description="Anthropic API 金鑰",
    )
    anthropic_model: str = Field(
        default="claude-sonnet-4-20250514",
        description="Anthropic 模型（預設 Sonnet 4，最強為 claude-opus-4-5-20251101）",
    )
    anthropic_max_tokens: int = Field(
        default=4096,
        description="Anthropic 最大回應 tokens",
    )

    # 通用設定
    default_temperature: float = Field(
        default=0.7,
        ge=0.0,
        le=2.0,
        description="預設生成溫度",
    )
    max_retries: int = Field(
        default=3,
        ge=1,
        le=10,
        description="API 失敗重試次數",
    )
    retry_delay: float = Field(
        default=1.0,
        ge=0.1,
        description="重試延遲（秒）",
    )

    model_config = {
        "env_prefix": "",
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }


@dataclass
class UsageStats:
    """API 使用量統計"""

    total_requests: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_images: int = 0
    failed_requests: int = 0

    # 按模型分類的統計
    requests_by_model: dict = field(default_factory=dict)
    tokens_by_model: dict = field(default_factory=dict)

    def record_request(
        self,
        model: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
        images: int = 0,
        success: bool = True,
    ) -> None:
        """記錄一次 API 請求"""
        self.total_requests += 1
        self.total_input_tokens += input_tokens
        self.total_output_tokens += output_tokens
        self.total_images += images

        if not success:
            self.failed_requests += 1

        # 按模型統計
        if model not in self.requests_by_model:
            self.requests_by_model[model] = 0
            self.tokens_by_model[model] = {"input": 0, "output": 0}

        self.requests_by_model[model] += 1
        self.tokens_by_model[model]["input"] += input_tokens
        self.tokens_by_model[model]["output"] += output_tokens

    def get_summary(self) -> dict:
        """取得使用量摘要"""
        return {
            "total_requests": self.total_requests,
            "failed_requests": self.failed_requests,
            "success_rate": (
                (self.total_requests - self.failed_requests) / self.total_requests
                if self.total_requests > 0
                else 0.0
            ),
            "total_tokens": {
                "input": self.total_input_tokens,
                "output": self.total_output_tokens,
                "total": self.total_input_tokens + self.total_output_tokens,
            },
            "total_images": self.total_images,
            "by_model": {
                model: {
                    "requests": self.requests_by_model[model],
                    "tokens": self.tokens_by_model[model],
                }
                for model in self.requests_by_model
            },
        }

    def reset(self) -> None:
        """重置統計"""
        self.total_requests = 0
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_images = 0
        self.failed_requests = 0
        self.requests_by_model = {}
        self.tokens_by_model = {}


# 全域設定實例
_settings: Optional[LLMSettings] = None


def get_llm_settings() -> LLMSettings:
    """取得 LLM 設定（單例模式）"""
    global _settings
    if _settings is None:
        _settings = LLMSettings()
    return _settings


def reload_settings() -> LLMSettings:
    """重新載入設定"""
    global _settings
    _settings = LLMSettings()
    return _settings
