"""LLM 客戶端測試

測試 LLM 模組的基本功能。
注意：需要 Ollama 服務運行才能執行實際測試。
"""

import pytest

from src.llm import (
    LLMProvider,
    LLMResponse,
    LLMSettings,
    Message,
    MessageRole,
    OllamaClient,
    UsageStats,
    create_llm_client,
)
from src.llm.base import LLMInterface
from src.llm.prompts import PromptTemplate


class TestLLMSettings:
    """測試 LLM 設定"""

    def test_default_settings(self):
        """測試預設設定"""
        settings = LLMSettings()
        assert settings.provider == LLMProvider.OLLAMA
        assert settings.ollama_base_url == "http://localhost:11434"
        assert settings.ollama_text_model == "qwen3:14b"
        assert settings.default_temperature == 0.7
        assert settings.max_retries == 3

    def test_provider_enum(self):
        """測試提供者枚舉"""
        assert LLMProvider.OLLAMA.value == "ollama"
        assert LLMProvider.ANTHROPIC.value == "anthropic"


class TestUsageStats:
    """測試使用量統計"""

    def test_record_request(self):
        """測試記錄請求"""
        stats = UsageStats()

        stats.record_request(
            model="llama3.2",
            input_tokens=100,
            output_tokens=50,
            success=True,
        )

        assert stats.total_requests == 1
        assert stats.total_input_tokens == 100
        assert stats.total_output_tokens == 50
        assert stats.failed_requests == 0

    def test_record_failed_request(self):
        """測試記錄失敗請求"""
        stats = UsageStats()

        stats.record_request(model="llama3.2", success=False)

        assert stats.total_requests == 1
        assert stats.failed_requests == 1

    def test_get_summary(self):
        """測試取得摘要"""
        stats = UsageStats()

        stats.record_request("model1", input_tokens=100, output_tokens=50)
        stats.record_request("model2", input_tokens=200, output_tokens=100)

        summary = stats.get_summary()

        assert summary["total_requests"] == 2
        assert summary["total_tokens"]["input"] == 300
        assert summary["total_tokens"]["output"] == 150
        assert summary["success_rate"] == 1.0

    def test_reset(self):
        """測試重置統計"""
        stats = UsageStats()

        stats.record_request("model", input_tokens=100, output_tokens=50)
        stats.reset()

        assert stats.total_requests == 0
        assert stats.total_input_tokens == 0


class TestLLMResponse:
    """測試 LLM 回應"""

    def test_total_tokens(self):
        """測試總 token 計算"""
        response = LLMResponse(
            content="Hello",
            model="test",
            input_tokens=100,
            output_tokens=50,
        )
        assert response.total_tokens == 150


class TestMessage:
    """測試訊息類別"""

    def test_message_to_dict(self):
        """測試訊息轉字典"""
        msg = Message(role=MessageRole.USER, content="Hello")
        d = msg.to_dict()

        assert d["role"] == "user"
        assert d["content"] == "Hello"


class TestPromptTemplate:
    """測試 Prompt 模板"""

    def test_list_templates(self):
        """測試列出模板"""
        templates = PromptTemplate.list_templates()
        assert len(templates) > 0

    def test_template_format(self):
        """測試模板格式化"""
        template = PromptTemplate.GENERAL_JSON_OUTPUT
        prompt = template.format(
            task_description="測試任務",
            additional_instructions="無",
        )
        assert "測試任務" in prompt


class TestOllamaClient:
    """測試 Ollama 客戶端"""

    def test_client_properties(self):
        """測試客戶端屬性"""
        client = OllamaClient()

        assert client.provider_name == "ollama"
        assert client.supports_vision is True
        assert client.default_model == "qwen3:14b"

    @pytest.mark.asyncio
    async def test_health_check_offline(self):
        """測試健康檢查（離線狀態）"""
        client = OllamaClient(base_url="http://localhost:99999")
        is_healthy = await client.health_check()
        assert is_healthy is False


class TestFactory:
    """測試工廠函數"""

    def test_create_ollama_client(self):
        """測試建立 Ollama 客戶端"""
        client = create_llm_client(provider=LLMProvider.OLLAMA)
        assert isinstance(client, LLMInterface)
        assert client.provider_name == "ollama"

    def test_create_client_from_settings(self):
        """測試從設定建立客戶端"""
        client = create_llm_client()
        assert isinstance(client, LLMInterface)


# ========== 整合測試（需要 Ollama 服務）==========


@pytest.mark.integration
@pytest.mark.asyncio
class TestOllamaIntegration:
    """Ollama 整合測試

    執行方式：pytest -m integration
    需要 Ollama 服務運行
    """

    async def test_generate(self):
        """測試文字生成"""
        client = OllamaClient()

        if not await client.health_check():
            pytest.skip("Ollama service not available")

        response = await client.generate(
            prompt="Say 'hello' and nothing else.",
            max_tokens=10,
        )

        assert response.content
        assert response.model
        assert response.output_tokens > 0

    async def test_list_models(self):
        """測試列出模型"""
        client = OllamaClient()

        if not await client.health_check():
            pytest.skip("Ollama service not available")

        models = await client.list_models()
        assert isinstance(models, list)
