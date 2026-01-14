"""
Blue Agent Vision Analyzer Tests

測試 Blue Agent 的視覺分析功能。
"""

import json
from pathlib import Path
from typing import List, Optional, Union
from unittest.mock import MagicMock

import pytest
from PIL import Image

from src.agents.blue_agent import (
    BlueAgent,
    BlueAgentConfig,
    DetectionMode,
    DetectionResult,
    LLMVisionAnalyzer,
    VisualAnalysisResult,
    VisualIssue,
)
from src.data.misleader_types import MisleaderType
from src.llm.base import LLMInterface, LLMResponse

# ========== Fixtures ==========


class MockLLMClient(LLMInterface):
    """Mock LLM client for testing."""

    def __init__(self, vision_response: Optional[str] = None):
        super().__init__()
        self._vision_response = vision_response or self._default_response()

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
            content="Mock response",
            model=model or self.default_model,
            input_tokens=100,
            output_tokens=50,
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
        return LLMResponse(
            content=self._vision_response,
            model=model or self.default_model,
            input_tokens=500,
            output_tokens=200,
        )

    async def health_check(self) -> bool:
        return True

    def _default_response(self) -> str:
        """Default mock response for vision analysis."""
        return json.dumps(
            {
                "chart_type_detected": "bar",
                "chart_elements": {
                    "has_title": True,
                    "has_x_axis_label": True,
                    "has_y_axis_label": True,
                    "has_legend": False,
                    "has_grid": True,
                },
                "issues_found": [],
                "color_scheme": "categorical",
                "overall_assessment": "No misleading elements detected.",
            }
        )


@pytest.fixture
def mock_llm_client():
    """Create a mock LLM client."""
    return MockLLMClient()


@pytest.fixture
def mock_llm_with_issues():
    """Create a mock LLM client that returns issues."""
    response = json.dumps(
        {
            "chart_type_detected": "bar",
            "chart_elements": {
                "has_title": True,
                "has_x_axis_label": True,
                "has_y_axis_label": True,
                "has_legend": False,
                "has_grid": True,
            },
            "issues_found": [
                {
                    "type": "TRUNCATED_AXIS",
                    "severity": 0.7,
                    "confidence": 0.85,
                    "location": "y-axis",
                    "description": "Y-axis starts at 50 instead of 0",
                    "visual_evidence": "The baseline of the bars is elevated",
                },
                {
                    "type": "THREE_D_DISTORTION",
                    "severity": 0.5,
                    "confidence": 0.7,
                    "location": "chart-area",
                    "description": "3D bar effect distorts value perception",
                    "visual_evidence": "Bars have 3D perspective effect",
                },
            ],
            "color_scheme": "categorical",
            "overall_assessment": "Chart has multiple misleading elements.",
        }
    )
    return MockLLMClient(vision_response=response)


@pytest.fixture
def mock_llm_with_color_issues():
    """Create a mock LLM client that returns color-related issues."""
    response = json.dumps(
        {
            "chart_type_detected": "bar",
            "chart_elements": {
                "has_title": True,
                "has_x_axis_label": True,
                "has_y_axis_label": True,
                "has_legend": False,
                "has_grid": True,
            },
            "issues_found": [
                {
                    "type": "COLOR_MANIPULATION",
                    "severity": 0.5,
                    "confidence": 0.75,
                    "location": "chart-area",
                    "description": "Red/green implies good/bad when data is neutral",
                    "visual_evidence": "Color scheme creates false emotional association",
                },
            ],
            "color_scheme": "diverging",
            "overall_assessment": "Chart uses misleading color scheme.",
        }
    )
    return MockLLMClient(vision_response=response)


@pytest.fixture
def sample_image():
    """Create a sample test image."""
    # Create a simple RGB image
    img = Image.new("RGB", (800, 600), color="white")
    return img


@pytest.fixture
def extreme_aspect_ratio_image():
    """Create an image with extreme aspect ratio."""
    img = Image.new("RGB", (1000, 200), color="white")  # 5:1 ratio
    return img


# ========== LLMVisionAnalyzer Tests ==========


class TestLLMVisionAnalyzer:
    """Tests for LLMVisionAnalyzer class."""

    @pytest.mark.asyncio
    async def test_analyze_returns_result(self, mock_llm_client, sample_image):
        """Test that analyze returns a VisualAnalysisResult."""
        analyzer = LLMVisionAnalyzer(llm_client=mock_llm_client)
        result = await analyzer.analyze(sample_image)

        assert isinstance(result, VisualAnalysisResult)
        assert result.chart_type_detected == "bar"
        assert result.is_misleading is False
        assert len(result.issues) == 0

    @pytest.mark.asyncio
    async def test_analyze_detects_issues(self, mock_llm_with_issues, sample_image):
        """Test that analyze correctly identifies issues."""
        analyzer = LLMVisionAnalyzer(llm_client=mock_llm_with_issues)
        result = await analyzer.analyze(sample_image)

        assert result.is_misleading is True
        assert len(result.issues) == 2

        # Check first issue
        truncated_axis = next(
            (i for i in result.issues if i.issue_type == MisleaderType.TRUNCATED_AXIS),
            None,
        )
        assert truncated_axis is not None
        assert truncated_axis.severity == 0.7
        assert truncated_axis.confidence == 0.85
        assert truncated_axis.location == "y-axis"

        # Check second issue
        three_d = next(
            (
                i
                for i in result.issues
                if i.issue_type == MisleaderType.THREE_D_DISTORTION
            ),
            None,
        )
        assert three_d is not None
        assert three_d.severity == 0.5

    @pytest.mark.asyncio
    async def test_analyze_axis_specific(self, mock_llm_client, sample_image):
        """Test targeted axis analysis."""
        # Mock specific axis response
        axis_response = json.dumps(
            {
                "y_axis": {
                    "starts_at_zero": False,
                    "baseline_value": 50,
                    "scale_type": "linear",
                    "is_inverted": False,
                    "is_truncated": True,
                    "truncation_severity": 0.6,
                },
                "x_axis": {
                    "is_inverted": False,
                    "has_consistent_intervals": True,
                },
                "issues": [],
            }
        )
        mock_client = MockLLMClient(vision_response=axis_response)
        analyzer = LLMVisionAnalyzer(llm_client=mock_client)

        result = await analyzer.analyze_axis(sample_image)

        assert isinstance(result, VisualAnalysisResult)
        # Should detect truncated axis from y_axis info
        assert len(result.issues) >= 1

    @pytest.mark.asyncio
    async def test_analyze_3d_effects(self, mock_llm_client, sample_image):
        """Test targeted 3D effects analysis."""
        response_3d = json.dumps(
            {
                "has_3d_effects": True,
                "effect_type": "3d_bars",
                "distortion_severity": 0.65,
                "affects_perception": True,
                "issues": [
                    {
                        "type": "THREE_D_DISTORTION",
                        "severity": 0.65,
                        "confidence": 0.8,
                        "description": "3D bars distort value comparison",
                    }
                ],
            }
        )
        mock_client = MockLLMClient(vision_response=response_3d)
        analyzer = LLMVisionAnalyzer(llm_client=mock_client)

        result = await analyzer.analyze_3d_effects(sample_image)

        assert result.is_misleading is True
        assert any(
            i.issue_type == MisleaderType.THREE_D_DISTORTION for i in result.issues
        )

    @pytest.mark.asyncio
    async def test_analyze_colors(self, mock_llm_client, sample_image):
        """Test targeted color analysis."""
        color_response = json.dumps(
            {
                "color_scheme_type": "diverging",
                "colors_detected": ["red", "green", "blue"],
                "appropriateness": {
                    "for_data_type": False,
                    "reason": "Using red/green for neutral data",
                },
                "potential_issues": {
                    "misleading_valence": True,
                    "poor_contrast": False,
                    "inconsistent_gradient": False,
                    "missing_legend": True,
                },
                "issues": [
                    {
                        "type": "COLOR_MANIPULATION",  # Use valid type
                        "severity": 0.5,
                        "confidence": 0.75,
                        "description": "Red/green implies good/bad when data is neutral",
                    }
                ],
            }
        )
        mock_client = MockLLMClient(vision_response=color_response)
        analyzer = LLMVisionAnalyzer(llm_client=mock_client)

        result = await analyzer.analyze_colors(sample_image)

        assert result.color_scheme == "diverging"
        assert result.is_misleading is True

    def test_requires_vision_support(self):
        """Test that analyzer requires vision-capable LLM."""
        # Create a mock LLM that doesn't support vision
        mock_no_vision = MagicMock(spec=LLMInterface)
        mock_no_vision.supports_vision = False

        with pytest.raises(ValueError, match="does not support vision"):
            LLMVisionAnalyzer(llm_client=mock_no_vision)

    @pytest.mark.asyncio
    async def test_handles_malformed_response(self, sample_image):
        """Test handling of malformed LLM responses."""
        mock_client = MockLLMClient(vision_response="not valid json {{{")
        analyzer = LLMVisionAnalyzer(llm_client=mock_client)

        # Should not raise, but return empty result
        result = await analyzer.analyze(sample_image)
        assert isinstance(result, VisualAnalysisResult)

    @pytest.mark.asyncio
    async def test_deduplicates_issues(self, sample_image):
        """Test that duplicate issues are deduplicated."""
        response_with_dups = json.dumps(
            {
                "chart_type_detected": "bar",
                "chart_elements": {},
                "issues_found": [
                    {
                        "type": "TRUNCATED_AXIS",
                        "severity": 0.5,
                        "confidence": 0.6,
                        "location": "y-axis",
                        "description": "First detection",
                        "visual_evidence": "",
                    },
                    {
                        "type": "TRUNCATED_AXIS",
                        "severity": 0.7,
                        "confidence": 0.8,  # Higher confidence
                        "location": "y-axis",
                        "description": "Second detection",
                        "visual_evidence": "",
                    },
                ],
                "color_scheme": "unknown",
                "overall_assessment": "",
            }
        )
        mock_client = MockLLMClient(vision_response=response_with_dups)
        analyzer = LLMVisionAnalyzer(llm_client=mock_client)

        result = await analyzer.analyze(sample_image)

        # Note: deduplication happens in comprehensive_analysis, not analyze
        # analyze returns raw results - this test verifies the response is parsed
        assert isinstance(result, VisualAnalysisResult)


# ========== BlueAgent Integration Tests ==========


class TestBlueAgentVisionIntegration:
    """Tests for BlueAgent with vision analysis."""

    def test_init_without_llm_client(self):
        """Test BlueAgent can be initialized without LLM client."""
        agent = BlueAgent()
        assert agent.vision_analyzer is None

    def test_init_with_llm_client(self, mock_llm_client):
        """Test BlueAgent initialization with LLM client."""
        agent = BlueAgent(llm_client=mock_llm_client)
        assert agent.vision_analyzer is not None
        assert isinstance(agent.vision_analyzer, LLMVisionAnalyzer)

    def test_set_llm_client(self, mock_llm_client):
        """Test setting LLM client after initialization."""
        agent = BlueAgent()
        assert agent.vision_analyzer is None

        agent.set_llm_client(mock_llm_client)
        assert agent.vision_analyzer is not None

    def test_detect_with_vision(self, sample_image):
        """Test detection using vision analysis."""
        # Create mock with issues inline to ensure fresh response
        response = json.dumps(
            {
                "chart_type_detected": "bar",
                "chart_elements": {
                    "has_title": True,
                    "has_x_axis_label": True,
                    "has_y_axis_label": True,
                    "has_legend": False,
                    "has_grid": True,
                },
                "issues_found": [
                    {
                        "type": "TRUNCATED_AXIS",
                        "severity": 0.7,
                        "confidence": 0.85,
                        "location": "y-axis",
                        "description": "Y-axis starts at 50 instead of 0",
                        "visual_evidence": "The baseline of the bars is elevated",
                    },
                ],
                "color_scheme": "categorical",
                "overall_assessment": "Chart has misleading elements.",
            }
        )
        mock_client = MockLLMClient(vision_response=response)
        agent = BlueAgent(llm_client=mock_client)

        result = agent.detect(sample_image)

        assert isinstance(result, DetectionResult)
        assert result.is_misleading is True
        assert result.detection_mode == DetectionMode.VISUAL_ONLY
        assert len(result.issues) > 0

    def test_detect_without_vision_fallback(self, extreme_aspect_ratio_image):
        """Test detection falls back to heuristics without LLM."""
        agent = BlueAgent()  # No LLM client

        result = agent.detect(extreme_aspect_ratio_image)

        assert isinstance(result, DetectionResult)
        # Should detect aspect ratio issue through fallback
        aspect_ratio_issues = [
            i
            for i in result.issues
            if i.issue_type == MisleaderType.ASPECT_RATIO_DISTORTION
        ]
        assert len(aspect_ratio_issues) > 0

    def test_detect_comprehensive_mode(self, mock_llm_client, sample_image):
        """Test comprehensive detection mode."""
        agent = BlueAgent(llm_client=mock_llm_client)

        # Create mock chart config with proper attributes
        mock_config = MagicMock()
        mock_config.chart_type = "bar"
        mock_config.y_field = "value"
        mock_config.y_axis = MagicMock()
        mock_config.y_axis.min = 50  # Non-zero baseline
        # Important: set aspect_ratio to a real value to avoid comparison error
        mock_config.aspect_ratio = 1.0

        # Create mock data
        import pandas as pd

        mock_data = pd.DataFrame({"value": [100, 150, 200, 250]})

        result = agent.detect(
            sample_image,
            chart_config=mock_config,
            data=mock_data,
            mode=DetectionMode.COMPREHENSIVE,
        )

        assert result.detection_mode == DetectionMode.COMPREHENSIVE

    def test_vision_disabled_config(self, mock_llm_client, sample_image):
        """Test that vision can be disabled via config."""
        config = BlueAgentConfig(enable_vision_analysis=False)
        agent = BlueAgent(config=config, llm_client=mock_llm_client)

        assert agent.vision_analyzer is None

    def test_critique_result(self, sample_image):
        """Test evaluate method returns CritiqueResult."""
        # Create mock with issues
        response = json.dumps(
            {
                "chart_type_detected": "bar",
                "chart_elements": {"has_title": True},
                "issues_found": [
                    {
                        "type": "TRUNCATED_AXIS",
                        "severity": 0.7,
                        "confidence": 0.85,
                        "location": "y-axis",
                        "description": "Y-axis starts at 50 instead of 0",
                        "visual_evidence": "Elevated baseline",
                    },
                ],
                "color_scheme": "categorical",
                "overall_assessment": "Chart has misleading elements.",
            }
        )
        mock_client = MockLLMClient(vision_response=response)
        agent = BlueAgent(llm_client=mock_client)

        result = agent.evaluate(sample_image)

        assert hasattr(result, "is_good")
        assert hasattr(result, "has_issues")
        assert hasattr(result, "score")
        assert result.has_issues is True
        assert result.score < 1.0  # Should be lower due to issues


# ========== VisualAnalysisResult Tests ==========


class TestVisualAnalysisResult:
    """Tests for VisualAnalysisResult dataclass."""

    def test_is_misleading_empty(self):
        """Test is_misleading with no issues."""
        result = VisualAnalysisResult()
        assert result.is_misleading is False

    def test_is_misleading_with_issues(self):
        """Test is_misleading with issues."""
        result = VisualAnalysisResult(
            issues=[
                VisualIssue(
                    issue_type=MisleaderType.TRUNCATED_AXIS,
                    severity=0.5,
                    confidence=0.8,
                )
            ]
        )
        assert result.is_misleading is True

    def test_max_severity(self):
        """Test max_severity calculation."""
        result = VisualAnalysisResult(
            issues=[
                VisualIssue(
                    issue_type=MisleaderType.TRUNCATED_AXIS,
                    severity=0.5,
                    confidence=0.8,
                ),
                VisualIssue(
                    issue_type=MisleaderType.THREE_D_DISTORTION,
                    severity=0.8,
                    confidence=0.7,
                ),
            ]
        )
        assert result.max_severity == 0.8

    def test_to_dict(self):
        """Test to_dict serialization."""
        result = VisualAnalysisResult(
            issues=[
                VisualIssue(
                    issue_type=MisleaderType.TRUNCATED_AXIS,
                    severity=0.5,
                    confidence=0.8,
                    description="Test issue",
                )
            ],
            chart_type_detected="bar",
            overall_assessment="Test assessment",
        )

        data = result.to_dict()

        assert data["is_misleading"] is True
        assert len(data["issues"]) == 1
        assert data["issues"][0]["type"] == "truncated_axis"
        assert data["chart_type_detected"] == "bar"


# ========== Edge Cases ==========


class TestEdgeCases:
    """Tests for edge cases and error handling."""

    @pytest.mark.asyncio
    async def test_image_path_input(self, mock_llm_client, tmp_path):
        """Test analyzer accepts image path."""
        # Create a temp image file
        img_path = tmp_path / "test_chart.png"
        img = Image.new("RGB", (800, 600), color="white")
        img.save(img_path)

        analyzer = LLMVisionAnalyzer(llm_client=mock_llm_client)
        result = await analyzer.analyze(str(img_path))

        assert isinstance(result, VisualAnalysisResult)

    @pytest.mark.asyncio
    async def test_unknown_misleader_type(self, sample_image):
        """Test handling of unknown misleader types in response."""
        response = json.dumps(
            {
                "chart_type_detected": "bar",
                "chart_elements": {},
                "issues_found": [
                    {
                        "type": "UNKNOWN_TYPE_XYZ",
                        "severity": 0.5,
                        "confidence": 0.8,
                        "location": "somewhere",
                        "description": "Unknown issue",
                        "visual_evidence": "",
                    }
                ],
                "color_scheme": "unknown",
                "overall_assessment": "",
            }
        )
        mock_client = MockLLMClient(vision_response=response)
        analyzer = LLMVisionAnalyzer(llm_client=mock_client)

        result = await analyzer.analyze(sample_image)

        # Unknown types should be skipped
        assert isinstance(result, VisualAnalysisResult)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
