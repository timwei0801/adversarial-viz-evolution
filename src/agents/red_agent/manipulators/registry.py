"""
Manipulator Registry

Central registry for all manipulators with factory functions
to create and access manipulators by type.
"""

from typing import Dict, List, Optional, Type

from src.data.misleader_types import MisleaderCategory, MisleaderType

from .axis import (
    AXIS_MANIPULATORS,
    DualAxisManipulator,
    InconsistentIntervalsManipulator,
    InvertedAxisManipulator,
    MissingAxisLabelsManipulator,
    NonLinearScaleManipulator,
    TruncatedAxisManipulator,
)
from .base import BaseManipulator
from .data import (
    DATA_MANIPULATORS,
    AggregationDeceptionManipulator,
    BaselineManipulator,
    BinningManipulator,
    CherryPickingManipulator,
    OutlierHidingManipulator,
)
from .design import (
    DESIGN_MANIPULATORS,
    ChartTypeMismatchManipulator,
    ColorManipulationManipulator,
    FramingBiasManipulator,
    LegendManipulationManipulator,
    MisleadingAnnotationManipulator,
)
from .visual import (
    VISUAL_MANIPULATORS,
    AreaSizeManipulator,
    AspectRatioManipulator,
    BubbleSizeScalingManipulator,
    MisrepresentationManipulator,
    PerspectiveDistortionManipulator,
    ThreeDDistortionManipulator,
)


class ManipulatorRegistry:
    """
    Registry for all available manipulators.

    Provides access to manipulators by type, category, or applicability.
    """

    _registry: Dict[MisleaderType, Type[BaseManipulator]] = {}
    _instances: Dict[MisleaderType, BaseManipulator] = {}

    @classmethod
    def register(cls, manipulator_class: Type[BaseManipulator]) -> None:
        """Register a manipulator class."""
        cls._registry[manipulator_class.misleader_type] = manipulator_class

    @classmethod
    def get(cls, misleader_type: MisleaderType) -> Optional[BaseManipulator]:
        """
        Get a manipulator instance by type.

        Returns a cached instance for efficiency.
        """
        if misleader_type not in cls._registry:
            return None

        if misleader_type not in cls._instances:
            cls._instances[misleader_type] = cls._registry[misleader_type]()

        return cls._instances[misleader_type]

    @classmethod
    def get_all(cls) -> List[BaseManipulator]:
        """Get all registered manipulators."""
        return [cls.get(mt) for mt in cls._registry.keys()]

    @classmethod
    def get_by_category(cls, category: MisleaderCategory) -> List[BaseManipulator]:
        """Get all manipulators for a specific category."""
        from src.data.misleader_types import MISLEADER_TAXONOMY

        manipulators = []
        for mt in cls._registry.keys():
            metadata = MISLEADER_TAXONOMY.get(mt)
            if metadata and metadata.category == category:
                manipulators.append(cls.get(mt))
        return manipulators

    @classmethod
    def get_for_chart_type(cls, chart_type: str) -> List[BaseManipulator]:
        """Get all manipulators applicable to a chart type."""
        applicable = []
        for manipulator in cls.get_all():
            if manipulator and manipulator.is_applicable_to_chart_type(chart_type):
                applicable.append(manipulator)
        return applicable

    @classmethod
    def list_types(cls) -> List[MisleaderType]:
        """List all registered manipulator types."""
        return list(cls._registry.keys())

    @classmethod
    def is_registered(cls, misleader_type: MisleaderType) -> bool:
        """Check if a manipulator is registered for the type."""
        return misleader_type in cls._registry

    @classmethod
    def count(cls) -> int:
        """Get the number of registered manipulators."""
        return len(cls._registry)


def _register_all_manipulators() -> None:
    """Register all available manipulators."""
    all_manipulators = (
        AXIS_MANIPULATORS
        + VISUAL_MANIPULATORS
        + DESIGN_MANIPULATORS
        + DATA_MANIPULATORS
    )

    for manipulator_class in all_manipulators:
        ManipulatorRegistry.register(manipulator_class)


# Register all manipulators on module load
_register_all_manipulators()


# Convenience functions
def get_manipulator(misleader_type: MisleaderType) -> Optional[BaseManipulator]:
    """Get a manipulator by type."""
    return ManipulatorRegistry.get(misleader_type)


def list_manipulators() -> List[MisleaderType]:
    """List all available manipulator types."""
    return ManipulatorRegistry.list_types()


def get_manipulators_for_chart(chart_type: str) -> List[BaseManipulator]:
    """Get all manipulators applicable to a chart type."""
    return ManipulatorRegistry.get_for_chart_type(chart_type)


def get_manipulators_by_category(category: MisleaderCategory) -> List[BaseManipulator]:
    """Get all manipulators for a category."""
    return ManipulatorRegistry.get_by_category(category)


# Summary of implemented manipulators
IMPLEMENTED_MANIPULATORS = {
    # Axis Manipulation (6)
    MisleaderType.TRUNCATED_AXIS: TruncatedAxisManipulator,
    MisleaderType.INVERTED_AXIS: InvertedAxisManipulator,
    MisleaderType.DUAL_AXIS_MANIPULATION: DualAxisManipulator,
    MisleaderType.NON_LINEAR_SCALE: NonLinearScaleManipulator,
    MisleaderType.INCONSISTENT_INTERVALS: InconsistentIntervalsManipulator,
    MisleaderType.MISSING_AXIS_LABELS: MissingAxisLabelsManipulator,
    # Visual Distortion (6)
    MisleaderType.ASPECT_RATIO_DISTORTION: AspectRatioManipulator,
    MisleaderType.THREE_D_DISTORTION: ThreeDDistortionManipulator,
    MisleaderType.AREA_SIZE_MANIPULATION: AreaSizeManipulator,
    MisleaderType.PERSPECTIVE_DISTORTION: PerspectiveDistortionManipulator,
    MisleaderType.BUBBLE_SIZE_SCALING: BubbleSizeScalingManipulator,
    MisleaderType.MISREPRESENTATION: MisrepresentationManipulator,
    # Design Deception (5)
    MisleaderType.COLOR_MANIPULATION: ColorManipulationManipulator,
    MisleaderType.MISLEADING_ANNOTATION: MisleadingAnnotationManipulator,
    MisleaderType.CHART_TYPE_MISMATCH: ChartTypeMismatchManipulator,
    MisleaderType.LEGEND_MANIPULATION: LegendManipulationManipulator,
    MisleaderType.FRAMING_BIAS: FramingBiasManipulator,
    # Data Manipulation (5) — data-layer manipulators
    MisleaderType.CHERRY_PICKING: CherryPickingManipulator,
    MisleaderType.OUTLIER_HIDING: OutlierHidingManipulator,
    MisleaderType.BASELINE_MANIPULATION: BaselineManipulator,
    MisleaderType.BINNING_MANIPULATION: BinningManipulator,
    MisleaderType.AGGREGATION_DECEPTION: AggregationDeceptionManipulator,
}

# Total: 22 implemented manipulators out of 28 types (kept in sync with
# _register_all_manipulators(); the registry built from *_MANIPULATORS lists
# is the source of truth — this dict is a documentation summary only)
