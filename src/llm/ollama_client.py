"""Ollama LLM 客戶端

支援本地 Ollama 服務的 LLM 客戶端實作。
"""

import asyncio
from pathlib import Path
from typing import Optional, Union

import httpx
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


class OllamaClient(LLMInterface):
    """Ollama 本地 LLM 客戶端

    支援：
    - 文字生成（llama3.2, qwen2.5, mistral 等）
    - 視覺分析（llava, bakllava 等）
    - 非同步請求
    - 自動重試
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        text_model: Optional[str] = None,
        vision_model: Optional[str] = None,
        timeout: Optional[int] = None,
    ) -> None:
        super().__init__()

        settings = get_llm_settings()

        self.base_url = (base_url or settings.ollama_base_url).rstrip("/")
        self.text_model = text_model or settings.ollama_text_model
        self.vision_model = vision_model or settings.ollama_vision_model
        self.timeout = timeout or settings.ollama_timeout
        self._settings = settings

        logger.debug(
            f"Initialized OllamaClient: base_url={self.base_url}, "
            f"text_model={self.text_model}, vision_model={self.vision_model}"
        )

    @property
    def provider_name(self) -> str:
        return "ollama"

    @property
    def default_model(self) -> str:
        return self.text_model

    @property
    def supports_vision(self) -> bool:
        return True

    @retry(
        retry=retry_if_exception_type((httpx.HTTPError, httpx.TimeoutException)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        before_sleep=lambda retry_state: logger.warning(
            f"Ollama request failed, retrying... (attempt {retry_state.attempt_number})"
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
        model = model or self.text_model
        temperature = (
            temperature
            if temperature is not None
            else self._settings.default_temperature
        )

        # 建立請求
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
            },
        }

        if system_prompt:
            payload["system"] = system_prompt

        if max_tokens:
            payload["options"]["num_predict"] = max_tokens

        # 發送請求
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(
                f"{self.base_url}/api/generate",
                json=payload,
            )
            response.raise_for_status()
            data = response.json()

        # 解析回應（優先使用 response，如果為空則使用 thinking 欄位）
        # Qwen3 等思考模型會將內容放在 thinking 欄位
        content = data.get("response", "") or data.get("thinking", "")
        result = LLMResponse(
            content=content,
            model=model,
            input_tokens=data.get("prompt_eval_count", 0),
            output_tokens=data.get("eval_count", 0),
            finish_reason=data.get("done_reason"),
            raw_response=data,
        )

        # 記錄使用量
        self.usage_stats.record_request(
            model=model,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            success=True,
        )

        logger.debug(
            f"Ollama generate completed: model={model}, "
            f"tokens={result.total_tokens}"
        )

        return result

    @retry(
        retry=retry_if_exception_type((httpx.HTTPError, httpx.TimeoutException)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        before_sleep=lambda retry_state: logger.warning(
            f"Ollama vision request failed, retrying... (attempt {retry_state.attempt_number})"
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
        model = model or self.vision_model
        temperature = (
            temperature
            if temperature is not None
            else self._settings.default_temperature
        )

        # 轉換圖片為 base64
        image_data = [self.image_to_base64(img) for img in images]

        # 建立請求
        payload = {
            "model": model,
            "prompt": prompt,
            "images": image_data,
            "stream": False,
            "options": {
                "temperature": temperature,
            },
        }

        if system_prompt:
            payload["system"] = system_prompt

        if max_tokens:
            payload["options"]["num_predict"] = max_tokens

        # 發送請求
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(
                f"{self.base_url}/api/generate",
                json=payload,
            )
            response.raise_for_status()
            data = response.json()

        # 解析回應（優先使用 response，如果為空則使用 thinking 欄位）
        # Qwen3 等思考模型會將內容放在 thinking 欄位
        content = data.get("response", "") or data.get("thinking", "")
        result = LLMResponse(
            content=content,
            model=model,
            input_tokens=data.get("prompt_eval_count", 0),
            output_tokens=data.get("eval_count", 0),
            finish_reason=data.get("done_reason"),
            raw_response=data,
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
            f"Ollama vision completed: model={model}, "
            f"images={len(images)}, tokens={result.total_tokens}"
        )

        return result

    async def health_check(self) -> bool:
        """檢查 Ollama 服務是否可用"""
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                response = await client.get(f"{self.base_url}/api/tags")
                return response.status_code == 200
        except Exception as e:
            logger.warning(f"Ollama health check failed: {e}")
            return False

    async def list_models(self) -> list[str]:
        """列出可用的模型"""
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                response = await client.get(f"{self.base_url}/api/tags")
                response.raise_for_status()
                data = response.json()
                return [model["name"] for model in data.get("models", [])]
        except Exception as e:
            logger.error(f"Failed to list Ollama models: {e}")
            return []

    async def pull_model(self, model_name: str) -> bool:
        """拉取模型（同步等待完成）"""
        logger.info(f"Pulling Ollama model: {model_name}")

        try:
            async with httpx.AsyncClient(timeout=600) as client:  # 10 分鐘超時
                response = await client.post(
                    f"{self.base_url}/api/pull",
                    json={"name": model_name, "stream": False},
                )
                response.raise_for_status()
                logger.info(f"Successfully pulled model: {model_name}")
                return True
        except Exception as e:
            logger.error(f"Failed to pull model {model_name}: {e}")
            return False

    async def model_exists(self, model_name: str) -> bool:
        """檢查模型是否存在"""
        models = await self.list_models()
        # 處理 model:tag 格式
        base_name = model_name.split(":")[0]
        return any(m == model_name or m.startswith(f"{base_name}:") for m in models)


# 同步包裝器（方便非 async 環境使用）
class OllamaClientSync:
    """同步版本的 Ollama 客戶端"""

    def __init__(self, *args, **kwargs):
        self._async_client = OllamaClient(*args, **kwargs)

    def generate(self, *args, **kwargs) -> LLMResponse:
        return asyncio.run(self._async_client.generate(*args, **kwargs))

    def generate_with_vision(self, *args, **kwargs) -> LLMResponse:
        return asyncio.run(self._async_client.generate_with_vision(*args, **kwargs))

    def generate_json(self, *args, **kwargs) -> dict:
        return asyncio.run(self._async_client.generate_json(*args, **kwargs))

    def health_check(self) -> bool:
        return asyncio.run(self._async_client.health_check())

    def list_models(self) -> list[str]:
        return asyncio.run(self._async_client.list_models())

    def get_usage_stats(self) -> dict:
        return self._async_client.get_usage_stats()
