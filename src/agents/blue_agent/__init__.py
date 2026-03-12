"""
Blue Agent - Misleading Visualization Detector

The Blue Agent's goal is to detect misleading elements in visualizations
and explain why they are misleading.

Uses a multi-modal approach:
1. Visual Analysis: LLM Vision (Claude Vision) for intelligent image analysis
2. Config Analysis: Rule-based checking of chart configuration
3. Data Analysis: Consistency checking between data and visualization
4. Multi-Modal Fusion: Combines all sources for comprehensive detection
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
from .fusion import (
    AnalysisSource,
    ConflictInfo,
    ConflictResolutionStrategy,
    ConflictType,
    FinalDetectionResult,
    FusionConfig,
    MultiModalFusionEngine,
    SourceResult,
    SourceWeight,
    create_fusion_engine,
)
from .pattern_library import LearnedPattern, PatternLibrary, PatternSignature
from .reasoner import LLMReasoner, LLMReasonerSync, ReasoningResult
from .unknown_pattern_detector import (
    AnomalyResult,
    ConfigDiff,
    UnknownPatternDetector,
    compute_config_diff,
)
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
    # Multi-modal fusion
    "FinalDetectionResult",
    "MultiModalFusionEngine",
    "FusionConfig",
    "SourceWeight",
    "SourceResult",
    "AnalysisSource",
    "ConflictType",
    "ConflictInfo",
    "ConflictResolutionStrategy",
    "create_fusion_engine",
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
    # Unknown pattern detection (Issue #40)
    "UnknownPatternDetector",
    "AnomalyResult",
    "ConfigDiff",
    "compute_config_diff",
    "PatternLibrary",
    "PatternSignature",
    "LearnedPattern",
]
