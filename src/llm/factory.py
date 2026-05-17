"""LLM 工廠模組

根據設定建立對應的 LLM 客戶端。
"""

from typing import Optional

from loguru import logger

from .base import LLMInterface
from .config import LLMProvider, LLMSettings, get_llm_settings


def create_llm_client(
    provider: Optional[LLMProvider] = None,
    settings: Optional[LLMSettings] = None,
    **kwargs,
) -> LLMInterface:
    """建立 LLM 客戶端

    根據提供者類型建立對應的客戶端實例。

    Args:
        provider: LLM 提供者（可選，從設定讀取）
        settings: LLM 設定（可選，使用全域設定）
        **kwargs: 傳遞給客戶端的額外參數

    Returns:
        LLMInterface 實例

    Raises:
        ValueError: 不支援的提供者
        ImportError: 缺少必要的套件
    """
    if settings is None:
        settings = get_llm_settings()

    if provider is None:
        provider = settings.provider

    logger.info(f"Creating LLM client for provider: {provider.value}")

    if provider == LLMProvider.OLLAMA:
        from .ollama_client import OllamaClient

        return OllamaClient(
            base_url=kwargs.get("base_url", settings.ollama_base_url),
            text_model=kwargs.get("text_model", settings.ollama_text_model),
            vision_model=kwargs.get("vision_model", settings.ollama_vision_model),
            timeout=kwargs.get("timeout", settings.ollama_timeout),
        )

    elif provider == LLMProvider.VLLM:
        from .vllm_client import VLLMClient

        return VLLMClient(
            base_url=kwargs.get("base_url", settings.vllm_base_url),
            model=kwargs.get("model", settings.vllm_model),
            timeout=kwargs.get("timeout", settings.vllm_timeout),
        )

    elif provider == LLMProvider.ANTHROPIC:
        from .anthropic_client import AnthropicClient

        return AnthropicClient(
            api_key=kwargs.get("api_key", settings.anthropic_api_key),
            model=kwargs.get("model", settings.anthropic_model),
            max_tokens=kwargs.get("max_tokens", settings.anthropic_max_tokens),
        )

    else:
        raise ValueError(f"Unsupported LLM provider: {provider}")


def create_llm_client_sync(
    provider: Optional[LLMProvider] = None,
    settings: Optional[LLMSettings] = None,
    **kwargs,
):
    """建立同步版本的 LLM 客戶端

    Args:
        provider: LLM 提供者（可選，從設定讀取）
        settings: LLM 設定（可選，使用全域設定）
        **kwargs: 傳遞給客戶端的額外參數

    Returns:
        同步客戶端實例
    """
    if settings is None:
        settings = get_llm_settings()

    if provider is None:
        provider = settings.provider

    logger.info(f"Creating sync LLM client for provider: {provider.value}")

    if provider == LLMProvider.OLLAMA:
        from .ollama_client import OllamaClientSync

        return OllamaClientSync(
            base_url=kwargs.get("base_url", settings.ollama_base_url),
            text_model=kwargs.get("text_model", settings.ollama_text_model),
            vision_model=kwargs.get("vision_model", settings.ollama_vision_model),
            timeout=kwargs.get("timeout", settings.ollama_timeout),
        )

    elif provider == LLMProvider.VLLM:
        from .vllm_client import VLLMClientSync

        return VLLMClientSync(
            base_url=kwargs.get("base_url", settings.vllm_base_url),
            model=kwargs.get("model", settings.vllm_model),
            timeout=kwargs.get("timeout", settings.vllm_timeout),
        )

    elif provider == LLMProvider.ANTHROPIC:
        from .anthropic_client import AnthropicClientSync

        return AnthropicClientSync(
            api_key=kwargs.get("api_key", settings.anthropic_api_key),
            model=kwargs.get("model", settings.anthropic_model),
            max_tokens=kwargs.get("max_tokens", settings.anthropic_max_tokens),
        )

    else:
        raise ValueError(f"Unsupported LLM provider: {provider}")


async def check_llm_availability(
    provider: Optional[LLMProvider] = None,
) -> dict:
    """檢查 LLM 服務可用性

    Args:
        provider: 指定檢查的提供者（可選，檢查所有）

    Returns:
        各提供者的可用性狀態
    """
    results = {}

    providers_to_check = [provider] if provider else list(LLMProvider)

    for p in providers_to_check:
        try:
            client = create_llm_client(provider=p)
            is_available = await client.health_check()
            results[p.value] = {
                "available": is_available,
                "error": None,
            }
        except Exception as e:
            results[p.value] = {
                "available": False,
                "error": str(e),
            }

    return results


# 全域客戶端實例（懶載入）
_default_client: Optional[LLMInterface] = None


def get_default_client() -> LLMInterface:
    """取得預設 LLM 客戶端（單例模式）"""
    global _default_client
    if _default_client is None:
        _default_client = create_llm_client()
    return _default_client


def reset_default_client() -> None:
    """重置預設客戶端"""
    global _default_client
    _default_client = None
