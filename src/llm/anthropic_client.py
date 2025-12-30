"""Anthropic Claude LLM 客戶端

支援 Claude API 的 LLM 客戶端實作。
"""

import asyncio
from pathlib import Path
from typing import Optional, Union

from loguru import logger
from PIL import Image
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from .base import LLMInterface, LLMResponse
from .config import get_llm_settings

# 延遲導入 anthropic，避免未安裝時報錯
try:
    import anthropic
    from anthropic import APIError, RateLimitError

    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False
    anthropic = None
    APIError = Exception
    RateLimitError = Exception


class AnthropicClient(LLMInterface):
    """Anthropic Claude LLM 客戶端

    支援：
    - 文字生成（Claude 3.5 Sonnet, Opus 等）
    - 視覺分析（Claude 3 Vision）
    - 非同步請求
    - 自動重試
    - Rate limiting 處理
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        max_tokens: Optional[int] = None,
    ) -> None:
        if not ANTHROPIC_AVAILABLE:
            raise ImportError(
                "anthropic package is not installed. "
                "Install it with: pip install anthropic"
            )

        super().__init__()

        settings = get_llm_settings()

        self.api_key = api_key or settings.anthropic_api_key
        if not self.api_key:
            raise ValueError(
                "Anthropic API key is required. "
                "Set ANTHROPIC_API_KEY environment variable or pass api_key parameter."
            )

        self.model = model or settings.anthropic_model
        self.max_tokens = max_tokens or settings.anthropic_max_tokens
        self._settings = settings

        # 建立客戶端
        self._client = anthropic.Anthropic(api_key=self.api_key)
        self._async_client = anthropic.AsyncAnthropic(api_key=self.api_key)

        logger.debug(f"Initialized AnthropicClient: model={self.model}")

    @property
    def provider_name(self) -> str:
        return "anthropic"

    @property
    def default_model(self) -> str:
        return self.model

    @property
    def supports_vision(self) -> bool:
        return True

    @retry(
        retry=retry_if_exception_type((APIError, RateLimitError)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=60),
        before_sleep=lambda retry_state: logger.warning(
            f"Anthropic request failed, retrying... (attempt {retry_state.attempt_number})"
        ),
    )
    async def generate(
        self,
        prompt: str,
        *,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        model: Optional[str] = None,
        **kwargs,
    ) -> LLMResponse:
        """文字生成"""
        model = model or self.model
        max_tokens = max_tokens or self.max_tokens
        temperature = (
            temperature
            if temperature is not None
            else self._settings.default_temperature
        )

        # 建立訊息
        messages = [{"role": "user", "content": prompt}]

        # 發送請求
        try:
            response = await self._async_client.messages.create(
                model=model,
                max_tokens=max_tokens,
                system=system_prompt or "",
                messages=messages,
                temperature=temperature,
            )
        except Exception:
            self.usage_stats.record_request(model=model, success=False)
            raise

        # 解析回應
        content = ""
        if response.content:
            content = response.content[0].text

        result = LLMResponse(
            content=content,
            model=model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            finish_reason=response.stop_reason,
            raw_response=response,
        )

        # 記錄使用量
        self.usage_stats.record_request(
            model=model,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            success=True,
        )

        logger.debug(
            f"Anthropic generate completed: model={model}, "
            f"tokens={result.total_tokens}"
        )

        return result

    @retry(
        retry=retry_if_exception_type((APIError, RateLimitError)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=60),
        before_sleep=lambda retry_state: logger.warning(
            f"Anthropic vision request failed, retrying... (attempt {retry_state.attempt_number})"
        ),
    )
    async def generate_with_vision(
        self,
        prompt: str,
        images: list[Union[str, Path, Image.Image, bytes]],
        *,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        model: Optional[str] = None,
        **kwargs,
    ) -> LLMResponse:
        """視覺 + 文字生成"""
        model = model or self.model
        max_tokens = max_tokens or self.max_tokens
        temperature = (
            temperature
            if temperature is not None
            else self._settings.default_temperature
        )

        # 建立內容列表（圖片 + 文字）
        content = []

        # 添加圖片
        for img in images:
            image_data = self.image_to_base64(img)
            media_type = self.get_image_media_type(img)

            content.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": media_type,
                        "data": image_data,
                    },
                }
            )

        # 添加文字提示
        content.append({"type": "text", "text": prompt})

        # 建立訊息
        messages = [{"role": "user", "content": content}]

        # 發送請求
        try:
            response = await self._async_client.messages.create(
                model=model,
                max_tokens=max_tokens,
                system=system_prompt or "",
                messages=messages,
                temperature=temperature,
            )
        except Exception:
            self.usage_stats.record_request(model=model, success=False)
            raise

        # 解析回應
        response_content = ""
        if response.content:
            response_content = response.content[0].text

        result = LLMResponse(
            content=response_content,
            model=model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            finish_reason=response.stop_reason,
            raw_response=response,
        )

        # 記錄使用量
        self.usage_stats.record_request(
            model=model,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            images=len(images),
            success=True,
        )

        logger.debug(
            f"Anthropic vision completed: model={model}, "
            f"images={len(images)}, tokens={result.total_tokens}"
        )

        return result

    async def health_check(self) -> bool:
        """檢查 API 是否可用."""
        try:
            # 發送一個最小的請求來驗證 API 金鑰
            await self._async_client.messages.create(
                model=self.model,
                max_tokens=10,
                messages=[{"role": "user", "content": "Hi"}],
            )
            return True
        except Exception as e:
            logger.warning(f"Anthropic health check failed: {e}")
            return False

    def get_available_models(self) -> list[str]:
        """取得可用的模型列表"""
        return [
            # Claude 4.5 系列（最新最強）
            "claude-opus-4-5-20251101",
            # Claude 4 系列
            "claude-sonnet-4-20250514",
            "claude-opus-4-20250514",
            # Claude 3.5 系列
            "claude-3-5-sonnet-20241022",
            "claude-3-5-haiku-20241022",
            # Claude 3 系列
            "claude-3-opus-20240229",
            "claude-3-sonnet-20240229",
            "claude-3-haiku-20240307",
        ]


# 同步包裝器（方便非 async 環境使用）
class AnthropicClientSync:
    """同步版本的 Anthropic 客戶端"""

    def __init__(self, *args, **kwargs):
        self._async_client = AnthropicClient(*args, **kwargs)

    def generate(self, *args, **kwargs) -> LLMResponse:
        return asyncio.run(self._async_client.generate(*args, **kwargs))

    def generate_with_vision(self, *args, **kwargs) -> LLMResponse:
        return asyncio.run(self._async_client.generate_with_vision(*args, **kwargs))

    def generate_json(self, *args, **kwargs) -> dict:
        return asyncio.run(self._async_client.generate_json(*args, **kwargs))

    def health_check(self) -> bool:
        return asyncio.run(self._async_client.health_check())

    def get_usage_stats(self) -> dict:
        return self._async_client.get_usage_stats()
