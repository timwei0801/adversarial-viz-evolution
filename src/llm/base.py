"""LLM 抽象基類

定義所有 LLM 客戶端必須實作的介面。
"""

import base64
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from io import BytesIO
from pathlib import Path
from typing import Any, Optional, Union

from loguru import logger
from PIL import Image

from .config import UsageStats


class MessageRole(str, Enum):
    """訊息角色"""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


@dataclass
class Message:
    """對話訊息"""

    role: MessageRole
    content: str
    images: Optional[list[Union[str, Path, Image.Image]]] = None

    def to_dict(self) -> dict:
        """轉換為字典格式"""
        return {
            "role": self.role.value,
            "content": self.content,
        }


@dataclass
class LLMResponse:
    """LLM 回應"""

    content: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    finish_reason: Optional[str] = None
    raw_response: Optional[Any] = None

    @property
    def total_tokens(self) -> int:
        """總 token 數"""
        return self.input_tokens + self.output_tokens


class LLMInterface(ABC):
    """LLM 抽象介面

    所有 LLM 客戶端（Ollama、Anthropic 等）都必須實作此介面。
    """

    def __init__(self) -> None:
        self.usage_stats = UsageStats()

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """提供者名稱"""
        pass

    @property
    @abstractmethod
    def default_model(self) -> str:
        """預設模型"""
        pass

    @property
    @abstractmethod
    def supports_vision(self) -> bool:
        """是否支援視覺功能"""
        pass

    @abstractmethod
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
        """文字生成

        Args:
            prompt: 使用者提示
            system_prompt: 系統提示（可選）
            temperature: 生成溫度（可選）
            max_tokens: 最大回應 tokens（可選）
            model: 使用的模型（可選，使用預設）
            **kwargs: 其他參數

        Returns:
            LLMResponse 包含生成的文字和元資料
        """
        pass

    @abstractmethod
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
        """視覺 + 文字生成

        Args:
            prompt: 使用者提示
            images: 圖片列表（支援路徑、PIL Image、bytes）
            system_prompt: 系統提示（可選）
            temperature: 生成溫度（可選）
            max_tokens: 最大回應 tokens（可選）
            model: 使用的模型（可選）
            **kwargs: 其他參數

        Returns:
            LLMResponse 包含生成的文字和元資料
        """
        pass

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
        """生成 JSON 結構化輸出

        Args:
            prompt: 使用者提示
            schema: JSON Schema（可選，用於驗證）
            system_prompt: 系統提示（可選）
            temperature: 生成溫度（建議用較低值如 0.3）
            max_tokens: 最大回應 tokens（可選）
            model: 使用的模型（可選）
            **kwargs: 其他參數

        Returns:
            解析後的 JSON 字典
        """
        # 建立 JSON 生成的系統提示
        json_system = self._build_json_system_prompt(schema, system_prompt)

        response = await self.generate(
            prompt=prompt,
            system_prompt=json_system,
            temperature=temperature or 0.3,  # JSON 生成用較低溫度
            max_tokens=max_tokens,
            model=model,
            **kwargs,
        )

        # 解析 JSON
        return self._parse_json_response(response.content)

    async def chat(
        self,
        messages: list[Message],
        *,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        model: Optional[str] = None,
        **kwargs,
    ) -> LLMResponse:
        """多輪對話

        預設實作：將訊息串接成單一 prompt。
        子類別可以覆寫以使用原生多輪對話 API。

        Args:
            messages: 訊息列表
            temperature: 生成溫度（可選）
            max_tokens: 最大回應 tokens（可選）
            model: 使用的模型（可選）
            **kwargs: 其他參數

        Returns:
            LLMResponse
        """
        # 預設實作：串接訊息
        system_prompt = None
        conversation = []

        for msg in messages:
            if msg.role == MessageRole.SYSTEM:
                system_prompt = msg.content
            else:
                conversation.append(f"{msg.role.value}: {msg.content}")

        prompt = "\n".join(conversation)

        return await self.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            model=model,
            **kwargs,
        )

    @abstractmethod
    async def health_check(self) -> bool:
        """健康檢查

        Returns:
            True 如果服務可用
        """
        pass

    def get_usage_stats(self) -> dict:
        """取得使用量統計"""
        return self.usage_stats.get_summary()

    def reset_usage_stats(self) -> None:
        """重置使用量統計"""
        self.usage_stats.reset()

    # ========== 輔助方法 ==========

    def _build_json_system_prompt(
        self,
        schema: Optional[dict],
        additional_system: Optional[str],
    ) -> str:
        """建立 JSON 生成的系統提示"""
        parts = []

        if additional_system:
            parts.append(additional_system)

        parts.append(
            "You must respond with valid JSON only. "
            "Do not include any text before or after the JSON. "
            "Do not use markdown code blocks."
        )

        if schema:
            parts.append(
                f"\nThe JSON must conform to this schema:\n{json.dumps(schema, indent=2)}"
            )

        return "\n\n".join(parts)

    def _parse_json_response(self, content: str) -> dict:
        """解析 JSON 回應，含對 LLM 常見格式錯誤的修復嘗試。

        失效模式（exp6sysopt seed 42 v2 觀察到）：
        - LLM 在 reason / description 等 free-text 欄位放未 escape 的 "..." 引號
          (e.g. `"reason": "to create "false" effects"`) → JSON parser 在第二
          個引號就把 string 收尾，後面內容變成 syntax error。
        - 訓練 epoch 0 的 ~100 episodes 裡這種 parse 失敗發生數十次，整個
          response 被丟棄、validator 完全收不到 → data.* freeform 欄位看似
          沒被使用其實是 LLM 提了但被 JSON 吃掉。
        """
        # 清理可能的 markdown 包裝
        content = content.strip()

        if content.startswith("```"):
            # 移除 markdown code block
            lines = content.split("\n")
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            content = "\n".join(lines)

        try:
            return json.loads(content)
        except json.JSONDecodeError:
            # 嘗試修復 unescaped quote
            try:
                repaired = self._repair_unescaped_quotes(content)
                result = json.loads(repaired)
                logger.info(
                    "JSON parse succeeded after unescaped-quote repair "
                    f"(content len={len(content)})"
                )
                return result
            except (json.JSONDecodeError, Exception) as repair_err:
                raise ValueError(
                    f"Failed to parse JSON response (also after repair): "
                    f"{repair_err}\nContent: {content[:500]}"
                )

    @staticmethod
    def _repair_unescaped_quotes(text: str) -> str:
        """Best-effort repair of unescaped " inside JSON string values.

        Walks the text once. Tracks whether we are inside a string. A "
        encountered while inside a string is treated as content (escaped
        to \\") UNLESS the next non-whitespace char is one of ,:}] which
        signals the string actually ended.

        This handles the common LLM mistake `"reason": "use "false" data"`
        without breaking well-formed JSON. Conservative — does NOT try to
        repair other malformations (trailing commas, single quotes,
        missing brackets); those should bubble up as a parse error so we
        notice instead of silently corrupting the data.
        """
        out = []
        i = 0
        n = len(text)
        in_string = False
        while i < n:
            c = text[i]
            if not in_string:
                out.append(c)
                if c == '"':
                    in_string = True
                i += 1
                continue
            # in_string == True
            if c == "\\":
                out.append(c)
                if i + 1 < n:
                    out.append(text[i + 1])
                    i += 2
                else:
                    i += 1
            elif c == '"':
                # Look ahead: is this a real string terminator?
                j = i + 1
                while j < n and text[j] in " \t\n\r":
                    j += 1
                if j >= n or text[j] in ",:}]":
                    out.append(c)
                    in_string = False
                else:
                    out.append('\\"')
                i += 1
            else:
                out.append(c)
                i += 1
        return "".join(out)

    @staticmethod
    def image_to_base64(image: Union[str, Path, Image.Image, bytes]) -> str:
        """將圖片轉換為 base64 字串

        Args:
            image: 圖片（路徑、PIL Image 或 bytes）

        Returns:
            Base64 編碼的字串
        """
        if isinstance(image, bytes):
            return base64.b64encode(image).decode("utf-8")

        if isinstance(image, (str, Path)):
            path = Path(image)
            if not path.exists():
                raise FileNotFoundError(f"Image not found: {path}")
            with open(path, "rb") as f:
                return base64.b64encode(f.read()).decode("utf-8")

        if isinstance(image, Image.Image):
            buffer = BytesIO()
            # 確保是 RGB 模式
            if image.mode in ("RGBA", "P"):
                image = image.convert("RGB")
            image.save(buffer, format="PNG")
            return base64.b64encode(buffer.getvalue()).decode("utf-8")

        raise TypeError(f"Unsupported image type: {type(image)}")

    @staticmethod
    def get_image_media_type(image: Union[str, Path, bytes]) -> str:
        """取得圖片的 MIME 類型"""
        if isinstance(image, (str, Path)):
            path = Path(image)
            suffix = path.suffix.lower()
            media_types = {
                ".png": "image/png",
                ".jpg": "image/jpeg",
                ".jpeg": "image/jpeg",
                ".gif": "image/gif",
                ".webp": "image/webp",
            }
            return media_types.get(suffix, "image/png")

        # 預設使用 PNG
        return "image/png"
