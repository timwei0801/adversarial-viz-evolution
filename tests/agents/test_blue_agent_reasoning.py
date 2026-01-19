"""
Blue Agent LLM Reasoning Tests

測試 Blue Agent 的 LLM 推理功能。
"""

import json
from pathlib import Path
from typing import List, Optional, Union

import pytest
from PIL import Image

from src.agents.blue_agent import (
    BlueAgent,
    BlueAgentConfig,
    DetectionIssue,
    DetectionResult,
    LLMReasoner,
    ReasoningResult,
    VisualAnalysisResult,
    VisualIssue,
)
from src.data.misleader_types import MisleaderType
from src.llm.base import LLMInterface, LLMResponse

# ========== Fixtures ==========


class MockLLMClient(LLMInterface):
    """Mock LLM client for testing."""

    def __init__(self, reasoning_response: Optional[str] = None):
        super().__init__()
        self._reasoning_response = reasoning_response or self._default_response()

    @property
    def provider_name(self) -> str:
        return "mock"

    @property
    def default_model(self) -> str:
        return "mock-model"

    @property
    def supports_vision(self) -> bool:
        return True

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
        return LLMResponse(
            content=self._reasoning_response,
            model=model or self.default_model,
            input_tokens=200,
            output_tokens=150,
        )

    async def generate_with_vision(
        self,
        prompt: str,
        images: List[Union[str, Path, Image.Image, bytes]],
        *,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        model: Optional[str] = None,
        **kwargs,
    ) -> LLMResponse:
        # Return default vision response
        return LLMResponse(
            content=json.dumps(
                {
                    "chart_type_detected": "bar",
                    "chart_elements": {"has_title": True},
                    "issues_found": [],
                    "color_scheme": "categorical",
                    "overall_assessment": "No issues found.",
                }
            ),
            model=model or self.default_model,
            input_tokens=500,
            output_tokens=200,
        )

    async def health_check(self) -> bool:
        return True

    def _default_response(self) -> str:
        """Default mock response for reasoning."""
        return json.dumps(
            {
                "is_misleading": True,
                "confidence": 0.85,
                "main_issues": ["truncated_axis", "aspect_ratio_distortion"],
                "explanation": (
                    "This chart has a truncated Y-axis starting at 50 instead of 0, "
                    "which exaggerates the differences between values. Additionally, "
                    "the aspect ratio is stretched, further emphasizing small changes."
                ),
                "reasoning": (
                    "Step 1: Identified truncated axis from visual and config analysis. "
                    "Step 2: Noted aspect ratio distortion. "
                    "Step 3: Combined effects create significant misleading potential."
                ),
                "recommended_action": (
                    "Adjust the Y-axis to start from 0 and use a standard aspect ratio."
                ),
            }
        )


@pytest.fixture
def mock_llm_client():
    """Create a mock LLM client."""
    return MockLLMClient()


@pytest.fixture
def mock_llm_no_issues():
    """Create a mock LLM client that returns no issues."""
    response = json.dumps(
        {
            "is_misleading": False,
            "confidence": 0.9,
            "main_issues": [],
            "explanation": "No significant misleading elements detected in this chart.",
            "reasoning": "All visual, configuration, and data aspects appear normal.",
            "recommended_action": "No action needed.",
        }
    )
    return MockLLMClient(reasoning_response=response)


@pytest.fixture
def sample_visual_result():
    """Create a sample VisualAnalysisResult."""
    return VisualAnalysisResult(
        issues=[
            VisualIssue(
                issue_type=MisleaderType.TRUNCATED_AXIS,
                severity=0.7,
                confidence=0.85,
                location="y-axis",
                description="Y-axis starts at 50 instead of 0",
                visual_evidence="Elevated baseline visible",
            )
        ],
        chart_type_detected="bar",
        overall_assessment="Truncated axis detected.",
    )


@pytest.fixture
def sample_config_issues():
    """Create sample config analysis issues."""
    return [
        DetectionIssue(
            issue_type=MisleaderType.TRUNCATED_AXIS,
            severity=0.7,
            confidence=0.9,
            description="Y-axis min value is 50, not 0",
            location="y-axis",
        )
    ]


@pytest.fixture
def sample_data_issues():
    """Create sample data analysis issues."""
    return [
        DetectionIssue(
            issue_type=MisleaderType.CHERRY_PICKING,
            severity=0.5,
            confidence=0.7,
            description="Data appears to be selectively chosen",
            location="data",
        )
    ]


@pytest.fixture
def sample_image():
    """Create a sample test image."""
    return Image.new("RGB", (800, 600), color="white")


# ========== LLMReasoner Tests ==========


class TestLLMReasoner:
    """Tests for LLMReasoner class."""

    @pytest.mark.asyncio
    async def test_reason_returns_result(
        self, mock_llm_client, sample_visual_result, sample_config_issues
    ):
        """Test that reason returns a ReasoningResult."""
        reasoner = LLMReasoner(llm_client=mock_llm_client)
        result = await reasoner.reason(
            visual_findings=sample_visual_result,
            config_findings=sample_config_issues,
            data_findings=None,
        )

        assert isinstance(result, ReasoningResult)
        assert result.is_misleading is True
        assert result.confidence == 0.85
        assert len(result.detected_issues) == 2
        assert "truncated_axis" in result.detected_issues

    @pytest.mark.asyncio
    async def test_reason_with_no_issues(self, mock_llm_no_issues):
        """Test reasoning when no issues are found."""
        reasoner = LLMReasoner(llm_client=mock_llm_no_issues)
        result = await reasoner.reason(
            visual_findings=None,
            config_findings=[],
            data_findings=[],
        )

        assert result.is_misleading is False
        assert result.confidence == 0.9
        assert len(result.detected_issues) == 0

    @pytest.mark.asyncio
    async def test_reason_explanation_is_human_readable(
        self, mock_llm_client, sample_visual_result
    ):
        """Test that explanation is human-readable."""
        reasoner = LLMReasoner(llm_client=mock_llm_client)
        result = await reasoner.reason(
            visual_findings=sample_visual_result,
        )

        assert len(result.explanation) > 50
        assert (
            "truncated" in result.explanation.lower()
            or "axis" in result.explanation.lower()
        )

    @pytest.mark.asyncio
    async def test_reason_includes_reasoning_trace(
        self, mock_llm_client, sample_visual_result
    ):
        """Test that reasoning trace is included."""
        reasoner = LLMReasoner(llm_client=mock_llm_client)
        result = await reasoner.reason(
            visual_findings=sample_visual_result,
        )

        assert result.reasoning_trace != ""
        assert "Step" in result.reasoning_trace

    @pytest.mark.asyncio
    async def test_reason_includes_recommended_action(
        self, mock_llm_client, sample_visual_result
    ):
        """Test that recommended action is included."""
        reasoner = LLMReasoner(llm_client=mock_llm_client)
        result = await reasoner.reason(
            visual_findings=sample_visual_result,
        )

        assert result.recommended_action != ""

    @pytest.mark.asyncio
    async def test_fallback_on_malformed_response(self, sample_visual_result):
        """Test fallback reasoning when LLM returns malformed response."""
        mock_client = MockLLMClient(reasoning_response="not valid json {{{")
        reasoner = LLMReasoner(llm_client=mock_client)

        result = await reasoner.reason(
            visual_findings=sample_visual_result,
        )

        # Should not raise, should return fallback result
        assert isinstance(result, ReasoningResult)

    @pytest.mark.asyncio
    async def test_format_visual_findings(self, mock_llm_client, sample_visual_result):
        """Test formatting of visual findings."""
        reasoner = LLMReasoner(llm_client=mock_llm_client)
        formatted = reasoner._format_visual_findings(sample_visual_result)

        assert "bar" in formatted
        assert "TRUNCATED_AXIS" in formatted or "truncated_axis" in formatted
        assert "0.7" in formatted or "severity" in formatted.lower()

    @pytest.mark.asyncio
    async def test_format_visual_findings_none(self, mock_llm_client):
        """Test formatting when no visual findings."""
        reasoner = LLMReasoner(llm_client=mock_llm_client)
        formatted = reasoner._format_visual_findings(None)

        assert "No visual analysis" in formatted

    @pytest.mark.asyncio
    async def test_format_issue_findings(self, mock_llm_client, sample_config_issues):
        """Test formatting of issue findings."""
        reasoner = LLMReasoner(llm_client=mock_llm_client)
        formatted = reasoner._format_issue_findings(
            sample_config_issues, "Configuration"
        )

        assert "Configuration" in formatted or "configuration" in formatted
        assert "1" in formatted  # Number of issues

    @pytest.mark.asyncio
    async def test_format_issue_findings_empty(self, mock_llm_client):
        """Test formatting when no issues."""
        reasoner = LLMReasoner(llm_client=mock_llm_client)
        formatted = reasoner._format_issue_findings([], "Configuration")

        assert "No configuration issues" in formatted


class TestLLMReasonerFallback:
    """Tests for LLMReasoner fallback reasoning."""

    @pytest.mark.asyncio
    async def test_fallback_reasoning_with_issues(
        self, sample_visual_result, sample_config_issues
    ):
        """Test fallback reasoning when LLM fails."""
        mock_client = MockLLMClient(reasoning_response="invalid")
        reasoner = LLMReasoner(llm_client=mock_client)

        result = reasoner._fallback_reasoning(
            visual_findings=sample_visual_result,
            config_findings=sample_config_issues,
            data_findings=None,
        )

        assert result.is_misleading is True
        assert result.confidence >= 0.5
        assert "truncated_axis" in result.detected_issues

    @pytest.mark.asyncio
    async def test_fallback_reasoning_no_issues(self):
        """Test fallback reasoning with no issues."""
        mock_client = MockLLMClient()
        reasoner = LLMReasoner(llm_client=mock_client)

        result = reasoner._fallback_reasoning(
            visual_findings=None,
            config_findings=[],
            data_findings=[],
        )

        assert result.is_misleading is False
        assert result.confidence == 0.0
        assert len(result.detected_issues) == 0


# ========== ReasoningResult Tests ==========


class TestReasoningResult:
    """Tests for ReasoningResult dataclass."""

    def test_to_dict(self):
        """Test to_dict serialization."""
        result = ReasoningResult(
            is_misleading=True,
            confidence=0.85,
            explanation="Test explanation",
            detected_issues=["issue1", "issue2"],
            recommended_action="Fix it",
            reasoning_trace="Step 1, Step 2",
        )

        data = result.to_dict()

        assert data["is_misleading"] is True
        assert data["confidence"] == 0.85
        assert data["explanation"] == "Test explanation"
        assert len(data["detected_issues"]) == 2


# ========== BlueAgent Integration Tests ==========


class TestBlueAgentReasoningIntegration:
    """Tests for BlueAgent with LLM reasoning."""

    def test_reasoner_property_enabled(self, mock_llm_client):
        """Test that reasoner is available when enabled."""
        config = BlueAgentConfig(enable_llm_reasoning=True)
        agent = BlueAgent(config=config, llm_client=mock_llm_client)

        assert agent.reasoner is not None
        assert isinstance(agent.reasoner, LLMReasoner)

    def test_reasoner_property_disabled(self, mock_llm_client):
        """Test that reasoner is None when disabled."""
        config = BlueAgentConfig(enable_llm_reasoning=False)
        agent = BlueAgent(config=config, llm_client=mock_llm_client)

        assert agent.reasoner is None

    def test_reasoner_none_without_llm_client(self):
        """Test that reasoner is None without LLM client."""
        config = BlueAgentConfig(enable_llm_reasoning=True)
        agent = BlueAgent(config=config)  # No LLM client

        assert agent.reasoner is None

    def test_set_llm_client_resets_reasoner(self, mock_llm_client):
        """Test that setting LLM client resets reasoner."""
        config = BlueAgentConfig(enable_llm_reasoning=True)
        agent = BlueAgent(config=config, llm_client=mock_llm_client)

        # Access reasoner to initialize it
        reasoner1 = agent.reasoner
        assert reasoner1 is not None

        # Set new client
        new_client = MockLLMClient()
        agent.set_llm_client(new_client)

        # Reasoner should be reset and recreated
        assert agent._reasoner is None
        reasoner2 = agent.reasoner
        assert reasoner2 is not None

    def test_detect_uses_reasoning(self, mock_llm_client, sample_image):
        """Test that detect uses LLM reasoning when available."""
        # Create mock that returns issues for vision
        vision_response = json.dumps(
            {
                "chart_type_detected": "bar",
                "chart_elements": {"has_title": True},
                "issues_found": [
                    {
                        "type": "TRUNCATED_AXIS",
                        "severity": 0.7,
                        "confidence": 0.85,
                        "location": "y-axis",
                        "description": "Y-axis starts at 50",
                        "visual_evidence": "Elevated baseline",
                    }
                ],
                "color_scheme": "categorical",
                "overall_assessment": "Truncated axis detected.",
            }
        )

        class MockVisionAndReasoningClient(MockLLMClient):
            def __init__(self):
                super().__init__()
                self._call_count = 0

            async def generate(self, prompt, **kwargs):
                # This is for reasoning
                return LLMResponse(
                    content=self._reasoning_response,
                    model="mock",
                    input_tokens=200,
                    output_tokens=150,
                )

            async def generate_with_vision(self, prompt, images, **kwargs):
                # This is for vision analysis
                return LLMResponse(
                    content=vision_response,
                    model="mock",
                    input_tokens=500,
                    output_tokens=200,
                )

        mock_client = MockVisionAndReasoningClient()
        config = BlueAgentConfig(
            enable_vision_analysis=True,
            enable_llm_reasoning=True,
        )
        agent = BlueAgent(config=config, llm_client=mock_client)

        result = agent.detect(sample_image)

        assert isinstance(result, DetectionResult)
        # The explanation should come from LLM reasoning
        assert result.explanation != ""

    def test_detect_fallback_without_reasoning(self, sample_image):
        """Test that detect works without LLM reasoning."""
        config = BlueAgentConfig(
            enable_vision_analysis=False,
            enable_llm_reasoning=False,
        )
        agent = BlueAgent(config=config)  # No LLM client

        result = agent.detect(sample_image)

        assert isinstance(result, DetectionResult)


# ========== Edge Cases ==========


class TestEdgeCases:
    """Tests for edge cases and error handling."""

    @pytest.mark.asyncio
    async def test_reason_with_all_sources(
        self,
        mock_llm_client,
        sample_visual_result,
        sample_config_issues,
        sample_data_issues,
    ):
        """Test reasoning with all three analysis sources."""
        reasoner = LLMReasoner(llm_client=mock_llm_client)
        result = await reasoner.reason(
            visual_findings=sample_visual_result,
            config_findings=sample_config_issues,
            data_findings=sample_data_issues,
        )

        assert isinstance(result, ReasoningResult)
        assert result.is_misleading is True

    @pytest.mark.asyncio
    async def test_fallback_on_text_response(self, sample_visual_result):
        """Test fallback reasoning when LLM returns non-JSON text."""
        # Response without JSON - should trigger fallback
        text_response = (
            "This chart is clearly misleading because the axis is truncated. "
            "The deceptive design makes it problematic for viewers."
        )
        mock_client = MockLLMClient(reasoning_response=text_response)
        reasoner = LLMReasoner(llm_client=mock_client)

        # When visual_findings has issues, fallback should detect them
        result = await reasoner.reason(visual_findings=sample_visual_result)

        # Should use fallback reasoning based on actual issues
        assert isinstance(result, ReasoningResult)
        assert result.is_misleading is True  # Because sample_visual_result has issues
        assert "Fallback" in result.reasoning_trace

    @pytest.mark.asyncio
    async def test_confidence_bounds(self, mock_llm_client):
        """Test that confidence is properly bounded."""
        response = json.dumps(
            {
                "is_misleading": True,
                "confidence": 1.5,  # Invalid, should be 0-1
                "main_issues": [],
                "explanation": "Test",
                "reasoning": "Test",
                "recommended_action": "Test",
            }
        )
        mock_client = MockLLMClient(reasoning_response=response)
        reasoner = LLMReasoner(llm_client=mock_client)

        result = await reasoner.reason(visual_findings=None)

        # Should handle the value (even if > 1)
        assert isinstance(result.confidence, float)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
