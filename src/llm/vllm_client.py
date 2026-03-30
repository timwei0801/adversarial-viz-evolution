"""vLLM LLM 客戶端

透過 OpenAI 相容 API 連接 vLLM server，支援：
- 結構化 JSON 輸出（guided_json）
- LoRA adapter 動態切換
- 多 adapter 管理（red-agent / blue-agent）

Issue #49: 從 Ollama 遷移至 vLLM，消除 GGUF 量化導致的 JSON 崩壞問題。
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


class VLLMClient(LLMInterface):
    """vLLM OpenAI-compatible API 客戶端

    透過 vLLM 內建的 OpenAI 相容 API 進行推理。
    支援 guided_json 結構化輸出和 LoRA adapter 動態切換。
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout: Optional[int] = None,
    ) -> None:
        super().__init__()

        settings = get_llm_settings()

        self.base_url = (base_url or settings.vllm_base_url).rstrip("/")
        self.model = model or settings.vllm_model
        self.timeout = timeout or settings.vllm_timeout
        self._settings = settings

        # Track registered LoRA adapters: name -> adapter_path
        self._adapters: dict[str, str] = {}

        logger.debug(
            f"Initialized VLLMClient: base_url={self.base_url}, "
            f"model={self.model}"
        )

    @property
    def provider_name(self) -> str:
        return "vllm"

    @property
    def default_model(self) -> str:
        return self.model

    @property
    def supports_vision(self) -> bool:
        return True

    async def register_adapter(self, name: str, adapter_path: str) -> None:
        """註冊並載入 LoRA adapter 到 vLLM server。

        透過 POST /v1/load_lora_adapter 動態載入 adapter，
        載入後可透過 generate(model=name) 使用。

        Args:
            name: Adapter 識別名稱（如 "red-agent-evolved:v1"）
            adapter_path: Adapter 權重目錄路徑
        """
        payload = {
            "lora_name": name,
            "lora_path": adapter_path,
        }
        try:
            async with httpx.AsyncClient(timeout=60) as client:
                response = await client.post(
                    f"{self.base_url}/v1/load_lora_adapter",
                    json=payload,
                )
                response.raise_for_status()
            self._adapters[name] = adapter_path
            logger.info(f"Loaded LoRA adapter into vLLM: {name} -> {adapter_path}")
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                # vLLM server 版本不支援動態載入，fallback 到本地記錄
                logger.warning(
                    f"vLLM server does not support /v1/load_lora_adapter "
                    f"(404). Falling back to local registration only. "
                    f"Ensure adapter is pre-loaded via --lora-modules."
                )
                self._adapters[name] = adapter_path
            else:
                raise
        except httpx.HTTPError as e:
            logger.error(f"Failed to load LoRA adapter into vLLM: {e}")
            raise

    def get_registered_adapters(self) -> dict[str, str]:
        """取得所有已註冊的 adapter。"""
        return self._adapters.copy()

    @retry(
        retry=retry_if_exception_type((httpx.HTTPError, httpx.TimeoutException)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        before_sleep=lambda retry_state: logger.warning(
            f"vLLM request failed, retrying... (attempt {retry_state.attempt_number})"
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
        guided_json: Optional[dict] = None,
        **kwargs,
    ) -> LLMResponse:
        """文字生成（透過 OpenAI Chat Completions API）

        Args:
            prompt: 使用者提示
            system_prompt: 系統提示（可選）
            temperature: 生成溫度（可選）
            max_tokens: 最大回應 tokens（可選）
            model: 使用的模型或 adapter 名稱（可選）
            guided_json: JSON Schema 用於結構化輸出（可選）
        """
        model = model or self.model
        temperature = (
            temperature
            if temperature is not None
            else self._settings.default_temperature
        )

        # 建立 messages
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        # 建立請求 payload
        payload: dict = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "stream": False,
        }

        if max_tokens:
            payload["max_tokens"] = max_tokens

        # vLLM 結構化輸出：使用 OpenAI response_format.json_schema
        if guided_json:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "response",
                    "schema": guided_json,
                },
            }

        # 發送請求
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(
                f"{self.base_url}/v1/chat/completions",
                json=payload,
            )
            response.raise_for_status()
            data = response.json()

        # 解析回應
        choice = data["choices"][0]
        content = choice["message"]["content"]
        usage = data.get("usage", {})

        result = LLMResponse(
            content=content,
            model=model,
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
            finish_reason=choice.get("finish_reason"),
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
            f"vLLM generate completed: model={model}, "
            f"tokens={result.total_tokens}"
        )

        return result

    @retry(
        retry=retry_if_exception_type((httpx.HTTPError, httpx.TimeoutException)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        before_sleep=lambda retry_state: logger.warning(
            f"vLLM vision request failed, retrying... (attempt {retry_state.attempt_number})"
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
        guided_json: Optional[dict] = None,
        **kwargs,
    ) -> LLMResponse:
        """視覺 + 文字生成（透過 OpenAI Chat Completions API with image_url）"""
        model = model or self.model
        temperature = (
            temperature
            if temperature is not None
            else self._settings.default_temperature
        )

        # 建立包含圖片的 user message content
        user_content: list[dict] = []
        for img in images:
            b64 = self.image_to_base64(img)
            media_type = self.get_image_media_type(img)
            user_content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:{media_type};base64,{b64}",
                },
            })
        user_content.append({"type": "text", "text": prompt})

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_content})

        payload: dict = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "stream": False,
        }

        if max_tokens:
            payload["max_tokens"] = max_tokens

        if guided_json:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "response",
                    "schema": guided_json,
                },
            }

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(
                f"{self.base_url}/v1/chat/completions",
                json=payload,
            )
            response.raise_for_status()
            data = response.json()

        choice = data["choices"][0]
        content = choice["message"]["content"]
        usage = data.get("usage", {})

        result = LLMResponse(
            content=content,
            model=model,
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
            finish_reason=choice.get("finish_reason"),
            raw_response=data,
        )

        self.usage_stats.record_request(
            model=model,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            images=len(images),
            success=True,
        )

        logger.debug(
            f"vLLM vision completed: model={model}, "
            f"images={len(images)}, tokens={result.total_tokens}"
        )

        return result

    async def generate_json(
        self,
        prompt: str,
        *,
        schema: Optional[dict] = None,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        model: Optional[str] = None,
        **kwargs,
    ) -> dict:
        """生成 JSON 結構化輸出（利用 vLLM guided_json 保證格式正確）"""
        json_system = self._build_json_system_prompt(schema, system_prompt)

        response = await self.generate(
            prompt=prompt,
            system_prompt=json_system,
            temperature=temperature or 0.3,
            max_tokens=max_tokens,
            model=model,
            guided_json=schema,  # vLLM server-side constraint
            **kwargs,
        )

        return self._parse_json_response(response.content)

    async def health_check(self) -> bool:
        """檢查 vLLM server 是否可用"""
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                response = await client.get(f"{self.base_url}/v1/models")
                return response.status_code == 200
        except Exception as e:
            logger.warning(f"vLLM health check failed: {e}")
            return False

    async def list_models(self) -> list[str]:
        """列出 vLLM server 上可用的模型（含 LoRA adapter）"""
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                response = await client.get(f"{self.base_url}/v1/models")
                response.raise_for_status()
                data = response.json()
                return [m["id"] for m in data.get("data", [])]
        except Exception as e:
            logger.error(f"Failed to list vLLM models: {e}")
            return []


# 同步包裝器（方便非 async 環境使用）
class VLLMClientSync:
    """同步版本的 vLLM 客戶端"""

    def __init__(self, *args, **kwargs):
        self._async_client = VLLMClient(*args, **kwargs)

    @property
    def model(self) -> str:
        return self._async_client.model

    @model.setter
    def model(self, value: str) -> None:
        self._async_client.model = value

    def register_adapter(self, name: str, adapter_path: str) -> None:
        asyncio.run(self._async_client.register_adapter(name, adapter_path))

    def get_registered_adapters(self) -> dict[str, str]:
        return self._async_client.get_registered_adapters()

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
