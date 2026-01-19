"""
Blue Agent - Misleading Visualization Detector

The Blue Agent's goal is to detect misleading elements in visualizations
and explain why they are misleading.

Uses a multi-modal approach:
1. Visual Analysis: LLM Vision (Claude Vision) for intelligent image analysis
2. Config Analysis: Rule-based checking of chart configuration
3. Data Analysis: Consistency checking between data and visualization
"""

from .agent import (
    BlueAgent,
    BlueAgentConfig,
    CritiqueResult,
    DetectionIssue,
    DetectionMode,
    DetectionResult,
    detect_async,
)
from .reasoner import LLMReasoner, LLMReasonerSync, ReasoningResult
from .vision_analyzer import (
    LLMVisionAnalyzer,
    LLMVisionAnalyzerSync,
    VisualAnalysisResult,
    VisualIssue,
)

__all__ = [
    # Main agent
    "BlueAgent",
    "BlueAgentConfig",
    # Detection results
    "DetectionResult",
    "DetectionIssue",
    "DetectionMode",
    "CritiqueResult",
    # Vision analyzer
    "LLMVisionAnalyzer",
    "LLMVisionAnalyzerSync",
    "VisualAnalysisResult",
    "VisualIssue",
    # Async helper
    "detect_async",
    # Reasoner
    "LLMReasoner",
    "LLMReasonerSync",
    "ReasoningResult",
]
