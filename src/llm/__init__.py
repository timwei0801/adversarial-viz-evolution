"""LLM 整合模組

提供統一的 LLM API 介面，支援 Ollama 和 Anthropic。

使用方式：

    # 方式 1: 使用工廠函數（推薦）
    from src.llm import create_llm_client

    client = create_llm_client()  # 根據環境變數設定
    response = await client.generate("Hello, world!")

    # 方式 2: 直接使用特定客戶端
    from src.llm import OllamaClient, AnthropicClient

    ollama = OllamaClient()
    anthropic = AnthropicClient(api_key="...")

    # 方式 3: 同步版本
    from src.llm import create_llm_client_sync

    client = create_llm_client_sync()
    response = client.generate("Hello!")

    # 視覺分析
    response = await client.generate_with_vision(
        prompt="描述這張圖表",
        images=["chart.png"]
    )

    # JSON 輸出
    result = await client.generate_json(
        prompt="列出三個顏色",
        schema={"type": "array", "items": {"type": "string"}}
    )
"""

# 基礎類別
from .base import LLMInterface, LLMResponse, Message, MessageRole

# 設定
from .config import (
    LLMProvider,
    LLMSettings,
    UsageStats,
    get_llm_settings,
    reload_settings,
)

# 工廠函數
from .factory import (
    check_llm_availability,
    create_llm_client,
    create_llm_client_sync,
    get_default_client,
    reset_default_client,
)

# 客戶端
from .ollama_client import OllamaClient, OllamaClientSync
from .vllm_client import VLLMClient, VLLMClientSync

# Prompt 模板
from .prompts import PromptTemplate

# 延遲導入 Anthropic（可能未安裝）
try:
    from .anthropic_client import AnthropicClient, AnthropicClientSync
except ImportError:
    AnthropicClient = None
    AnthropicClientSync = None


__all__ = [
    # 基礎類別
    "LLMInterface",
    "LLMResponse",
    "Message",
    "MessageRole",
    # 設定
    "LLMProvider",
    "LLMSettings",
    "UsageStats",
    "get_llm_settings",
    "reload_settings",
    # 客戶端
    "OllamaClient",
    "OllamaClientSync",
    "VLLMClient",
    "VLLMClientSync",
    "AnthropicClient",
    "AnthropicClientSync",
    # 工廠
    "create_llm_client",
    "create_llm_client_sync",
    "get_default_client",
    "reset_default_client",
    "check_llm_availability",
    # Prompt
    "PromptTemplate",
]
