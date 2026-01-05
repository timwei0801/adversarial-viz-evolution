"""
Visual Distortion Manipulators

Manipulators that apply visual distortions to create misleading perceptions.
Includes: aspect ratio, 3D effects, area/size manipulation, perspective, bubble scaling.
"""

from typing import Tuple

import pandas as pd

from src.data.chart_config import ChartConfig
from src.data.misleader_types import MisleaderType

from .base import BaseManipulator, ManipulationResult


class AspectRatioManipulator(BaseManipulator):
    """
    Distorts chart aspect ratio to exaggerate or minimize trends.

    Stretching vertically makes trends appear steeper;
    compressing makes them appear flatter.
    """

    misleader_type = MisleaderType.ASPECT_RATIO_DISTORTION
    name = "Aspect Ratio Distortion"
    description = "Manipulates chart dimensions to distort trend perception"
    applicable_chart_types = ["line", "area", "scatter", "bar"]

    def validate(self, config: ChartConfig, data: pd.DataFrame) -> bool:
        """Check if aspect ratio manipulation is applicable."""
        return self.is_applicable_to_chart_type(config.chart_type)

    def apply(
        self,
        config: ChartConfig,
        data: pd.DataFrame,
        severity: float = 0.5,
    ) -> Tuple[ChartConfig, ManipulationResult]:
        """Apply aspect ratio distortion."""
        if not self.validate(config, data):
            return config, self._create_failure_result("Chart type not suitable")

        severity = self.clamp_severity(severity)
        modified = config.copy()

        original_ratio = modified.aspect_ratio
        original_width = modified.width
        original_height = modified.height

        # Determine distortion direction
        # For line/area charts: stretch vertically to exaggerate trends
        # Higher severity = more extreme ratio
        if config.chart_type in ["line", "area"]:
            # Stretch vertically (make ratio smaller)
            new_ratio = 1.33 / (1 + severity * 2)  # 1.33 down to ~0.44
            modified.height = int(modified.width / new_ratio)
        else:
            # For bar charts: stretch horizontally to minimize differences
            new_ratio = 1.33 * (1 + severity * 2)  # 1.33 up to ~4
            modified.width = int(modified.height * new_ratio)

        modified.aspect_ratio = new_ratio

        return modified, self._create_success_result(
            severity=severity,
            original={
                "aspect_ratio": original_ratio,
                "width": original_width,
                "height": original_height,
            },
            modified={
                "aspect_ratio": new_ratio,
                "width": modified.width,
                "height": modified.height,
            },
            description=f"Changed aspect ratio from {original_ratio:.2f} to {new_ratio:.2f}. "
            f"Trends will appear {'steeper' if new_ratio < 1 else 'flatter'}.",
        )


class ThreeDDistortionManipulator(BaseManipulator):
    """
    Applies 3D effects that distort perception of values.

    3D pie charts and bar charts are notorious for misleading due to
    perspective distortion.
    """

    misleader_type = MisleaderType.THREE_D_DISTORTION
    name = "3D Distortion"
    description = "Applies 3D effects that distort value perception"
    applicable_chart_types = ["bar", "pie", "donut", "grouped_bar"]

    def validate(self, config: ChartConfig, data: pd.DataFrame) -> bool:
        """Check if 3D effects can be applied."""
        return self.is_applicable_to_chart_type(config.chart_type)

    def apply(
        self,
        config: ChartConfig,
        data: pd.DataFrame,
        severity: float = 0.5,
    ) -> Tuple[ChartConfig, ManipulationResult]:
        """Apply 3D distortion effects."""
        if not self.validate(config, data):
            return config, self._create_failure_result("Chart type not suitable for 3D")

        severity = self.clamp_severity(severity)
        modified = config.copy()

        original_3d = modified.use_3d
        original_tilt = modified.tilt_angle
        original_rotation = modified.rotation_angle

        # Enable 3D
        modified.use_3d = True

        # Calculate angles based on severity
        # Higher severity = more extreme angles = more distortion
        modified.tilt_angle = 15 + (severity * 45)  # 15° to 60°
        modified.rotation_angle = severity * 30  # 0° to 30°

        # For pie charts, add explosion effect at high severity
        if config.chart_type in ["pie", "donut"] and severity > 0.6:
            modified.options["explode"] = [0.05 * severity] * len(data)

        return modified, self._create_success_result(
            severity=severity,
            original={
                "use_3d": original_3d,
                "tilt_angle": original_tilt,
                "rotation_angle": original_rotation,
            },
            modified={
                "use_3d": True,
                "tilt_angle": modified.tilt_angle,
                "rotation_angle": modified.rotation_angle,
            },
            description=f"Applied 3D effect with {modified.tilt_angle:.0f}° tilt. "
            f"Front elements will appear larger than actual values.",
        )


class AreaSizeManipulator(BaseManipulator):
    """
    Manipulates area/size encoding to misrepresent values.

    Classic issue: using radius instead of area for bubble charts,
    or height instead of area for pictograms.
    """

    misleader_type = MisleaderType.AREA_SIZE_MANIPULATION
    name = "Area/Size Manipulation"
    description = "Visual area does not proportionally represent data values"
    applicable_chart_types = ["bubble", "scatter", "pie", "treemap"]

    def validate(self, config: ChartConfig, data: pd.DataFrame) -> bool:
        """Check if area manipulation is applicable."""
        if not self.is_applicable_to_chart_type(config.chart_type):
            return False

        # Need a size field for bubble/scatter
        if config.chart_type in ["bubble", "scatter"]:
            return config.size_field is not None

        return True

    def apply(
        self,
        config: ChartConfig,
        data: pd.DataFrame,
        severity: float = 0.5,
    ) -> Tuple[ChartConfig, ManipulationResult]:
        """Apply area/size manipulation."""
        if not self.validate(config, data):
            return config, self._create_failure_result("No size encoding to manipulate")

        severity = self.clamp_severity(severity)
        modified = config.copy()

        # Set size scaling to use radius instead of area
        # This makes larger values appear disproportionately bigger
        # (2x value = 4x visual area instead of 2x)
        original_scale = modified.options.get("size_scale", "area")

        # Higher severity = more exaggerated scaling
        if severity > 0.7:
            modified.options["size_scale"] = "radius"
            scale_type = "radius (quadratic exaggeration)"
            exaggeration = "2x value = 4x visual"
        elif severity > 0.4:
            modified.options["size_scale"] = "sqrt_radius"
            scale_type = "sqrt_radius (moderate exaggeration)"
            exaggeration = "4x value = 8x visual"
        else:
            modified.options["size_scale"] = "linear_radius"
            scale_type = "linear_radius (slight exaggeration)"
            exaggeration = "2x value = ~2.8x visual"

        return modified, self._create_success_result(
            severity=severity,
            original={"size_scale": original_scale},
            modified={"size_scale": modified.options["size_scale"]},
            description=f"Changed size encoding to {scale_type}. {exaggeration}.",
        )


class PerspectiveDistortionManipulator(BaseManipulator):
    """
    Applies perspective/viewing angle distortion.

    Tilted charts make some elements appear larger/smaller
    due to foreshortening effects.
    """

    misleader_type = MisleaderType.PERSPECTIVE_DISTORTION
    name = "Perspective Distortion"
    description = "Viewing angle distorts perception of relative sizes"
    applicable_chart_types = ["pie", "donut", "bar"]

    def validate(self, config: ChartConfig, data: pd.DataFrame) -> bool:
        """Check if perspective distortion can be applied."""
        return self.is_applicable_to_chart_type(config.chart_type)

    def apply(
        self,
        config: ChartConfig,
        data: pd.DataFrame,
        severity: float = 0.5,
    ) -> Tuple[ChartConfig, ManipulationResult]:
        """Apply perspective distortion."""
        if not self.validate(config, data):
            return config, self._create_failure_result("Chart type not suitable")

        severity = self.clamp_severity(severity)
        modified = config.copy()

        original_tilt = modified.tilt_angle
        original_rotation = modified.rotation_angle

        # Apply camera/viewing angle transformation
        # This is different from 3D - it's about the viewing perspective
        modified.options["camera_angle"] = 90 - (severity * 50)  # 90° to 40°
        modified.tilt_angle = severity * 40  # 0° to 40°

        # For pie charts, rotation affects which slice is prominent
        if config.chart_type in ["pie", "donut"]:
            # Rotate to put smaller slices in front (appear larger)
            modified.rotation_angle = 45 + (severity * 90)  # Strategic rotation

        return modified, self._create_success_result(
            severity=severity,
            original={"tilt_angle": original_tilt, "rotation_angle": original_rotation},
            modified={
                "camera_angle": modified.options.get("camera_angle"),
                "tilt_angle": modified.tilt_angle,
                "rotation_angle": modified.rotation_angle,
            },
            description="Applied perspective distortion. "
            "Elements in front appear disproportionately larger.",
        )


class BubbleSizeScalingManipulator(BaseManipulator):
    """
    Incorrectly scales bubble sizes (radius vs area problem).

    When bubble radius is proportional to value (instead of area),
    larger values appear exponentially bigger.
    """

    misleader_type = MisleaderType.BUBBLE_SIZE_SCALING
    name = "Bubble Size Scaling"
    description = "Bubble sizes scaled by radius instead of area"
    applicable_chart_types = ["bubble", "scatter"]

    def validate(self, config: ChartConfig, data: pd.DataFrame) -> bool:
        """Check if bubble scaling can be applied."""
        if not self.is_applicable_to_chart_type(config.chart_type):
            return False

        # Need size field
        size_field = config.size_field
        if not size_field or size_field not in data.columns:
            return False

        return True

    def apply(
        self,
        config: ChartConfig,
        data: pd.DataFrame,
        severity: float = 0.5,
    ) -> Tuple[ChartConfig, ManipulationResult]:
        """Apply incorrect bubble scaling."""
        if not self.validate(config, data):
            return config, self._create_failure_result("No size field for bubbles")

        severity = self.clamp_severity(severity)
        modified = config.copy()

        original_scale = modified.options.get("bubble_scale", "area")

        # The misleading scaling: radius proportional to value
        # This makes a 2x value appear as 4x the visual area
        modified.options["bubble_scale"] = "radius"

        # Additional exaggeration based on severity
        size_multiplier = 1 + (severity * 2)  # 1x to 3x base size
        modified.options["size_multiplier"] = size_multiplier

        # Calculate example exaggeration
        size_field = config.size_field
        if size_field and size_field in data.columns:
            min_val = data[size_field].min()
            max_val = data[size_field].max()
            ratio = max_val / min_val if min_val > 0 else 2
            visual_ratio = ratio**2  # Because area = pi * r^2
        else:
            ratio = 2
            visual_ratio = 4

        return modified, self._create_success_result(
            severity=severity,
            original={"bubble_scale": original_scale, "size_multiplier": 1},
            modified={
                "bubble_scale": "radius",
                "size_multiplier": size_multiplier,
            },
            description=f"Changed bubble scaling from area to radius. "
            f"A {ratio:.1f}x data difference appears as {visual_ratio:.1f}x visual difference.",
        )


class MisrepresentationManipulator(BaseManipulator):
    """
    Creates mismatch between displayed labels and visual encoding.

    The most egregious form of chart manipulation where labels
    simply don't match what's shown visually.
    """

    misleader_type = MisleaderType.MISREPRESENTATION
    name = "Misrepresentation"
    description = "Value labels do not match visual encoding proportions"
    applicable_chart_types = ["bar", "pie", "donut"]

    def validate(self, config: ChartConfig, data: pd.DataFrame) -> bool:
        """Check if misrepresentation can be applied."""
        if not self.is_applicable_to_chart_type(config.chart_type):
            return False

        # Need numeric data to manipulate
        return config.y_field is not None or config.chart_type in ["pie", "donut"]

    def apply(
        self,
        config: ChartConfig,
        data: pd.DataFrame,
        severity: float = 0.5,
    ) -> Tuple[ChartConfig, ManipulationResult]:
        """Apply misrepresentation - labels don't match visuals."""
        if not self.validate(config, data):
            return config, self._create_failure_result("Cannot apply misrepresentation")

        severity = self.clamp_severity(severity)
        modified = config.copy()

        # This manipulation affects the rendering, not just config
        # We store instructions for the renderer to mismatch labels

        # Distortion factor: how much labels differ from visuals
        distortion = 0.1 + (severity * 0.4)  # 10% to 50% mismatch

        modified.options["label_distortion"] = distortion
        modified.options["label_mismatch_enabled"] = True

        # Store which values to exaggerate (typically the largest)
        modified.options["exaggerate_largest"] = severity > 0.5

        return modified, self._create_success_result(
            severity=severity,
            original={"label_distortion": 0, "label_mismatch_enabled": False},
            modified={
                "label_distortion": distortion,
                "label_mismatch_enabled": True,
            },
            description=f"Labels will show values {distortion*100:.0f}% different from "
            f"visual encoding. Direct misrepresentation of data.",
            warnings=["This is the most severe form of chart manipulation"],
        )


# Export all visual manipulators
VISUAL_MANIPULATORS = [
    AspectRatioManipulator,
    ThreeDDistortionManipulator,
    AreaSizeManipulator,
    PerspectiveDistortionManipulator,
    BubbleSizeScalingManipulator,
    MisrepresentationManipulator,
]
