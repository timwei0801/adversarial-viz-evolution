"""
Generator Agent Implementation

The Generator Agent learns to create high-quality visualizations
through self-evolution, guided by feedback from the evolved Blue Agent (Critic).
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional

import pandas as pd
from loguru import logger
from PIL import Image

from src.data.chart_config import ChartConfig

from ..base import AgentConfig, BaseAgent
from ..blue_agent import BlueAgent

if TYPE_CHECKING:
    from ..blue_agent import CritiqueResult


@dataclass
class GenerationResult:
    """Result of visualization generation."""

    config: ChartConfig
    rationale: str  # Design rationale
    iterations: int  # Number of refinement iterations
    final_critique: Optional["CritiqueResult"] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "rationale": self.rationale,
            "iterations": self.iterations,
            "final_critique": (
                self.final_critique.to_dict() if self.final_critique else None
            ),
        }


@dataclass
class DataProfile:
    """Profile of a dataset for visualization recommendation."""

    n_rows: int
    n_cols: int
    column_types: Dict[str, str]  # column name -> type
    numeric_stats: Dict[str, Dict[str, float]]  # column -> stats
    categorical_stats: Dict[str, Dict[str, Any]]  # column -> stats
    temporal_columns: List[str]
    primary_type: str  # "numerical", "categorical", "temporal", "mixed"
    analysis_goal: Optional[str] = None  # "trend", "comparison", "distribution", etc.


@dataclass
class ParsedRequirement:
    """Parsed user requirement for visualization."""

    raw_text: str
    chart_type_hint: Optional[str]
    fields_mentioned: List[str]
    analysis_goal: str
    emphasis: Optional[str]  # What to emphasize
    audience: Optional[str]  # Target audience


@dataclass
class GeneratorConfig(AgentConfig):
    """Configuration specific to Generator Agent."""

    name: str = "generator"

    # Generation settings
    max_iterations: int = 3  # Max refinement iterations
    use_critic_feedback: bool = True

    # LLM settings
    llm_model: str = "claude-3-5-sonnet-20241022"

    # Knowledge base
    use_knowledge_base: bool = True


class GeneratorAgent(BaseAgent):
    """
    Generator Agent: Creates high-quality visualizations.

    The Generator learns to:
    1. Select appropriate chart types for data
    2. Design correct visual encodings
    3. Avoid misleading designs
    4. Follow visualization best practices
    """

    def __init__(
        self,
        config: Optional[GeneratorConfig] = None,
        critic: Optional[BlueAgent] = None,
    ):
        """
        Initialize Generator Agent.

        Args:
            config: Agent configuration
            critic: Evolved Blue Agent to use as critic (from Phase 1)
        """
        if config is None:
            config = GeneratorConfig()

        super().__init__(config)

        self.config: GeneratorConfig = config
        self.critic = critic

        # Initialize knowledge base
        if config.use_knowledge_base:
            self.knowledge_base = VisualizationKnowledge()
        else:
            self.knowledge_base = None

        # Track generation history for learning
        self.generation_history: List[Dict[str, Any]] = []

        logger.info("Generator Agent initialized")

    def set_critic(self, critic: BlueAgent) -> None:
        """Set the critic (evolved Blue Agent)."""
        self.critic = critic
        logger.info("Critic set for Generator")

    def forward(
        self,
        data: pd.DataFrame,
        requirement: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> GenerationResult:
        """
        Generate a visualization.

        This is an alias for generate() for consistency with BaseAgent interface.
        """
        return self.generate(data, requirement, context)

    def generate(
        self,
        data: pd.DataFrame,
        requirement: str,
        context: Optional[Dict[str, Any]] = None,
        max_iterations: Optional[int] = None,
    ) -> GenerationResult:
        """
        Generate a visualization for the given data and requirement.

        Args:
            data: The data to visualize
            requirement: Natural language description of what to visualize
            context: Additional context (industry, audience, etc.)
            max_iterations: Max refinement iterations (uses config default if None)

        Returns:
            GenerationResult with chart configuration
        """
        if max_iterations is None:
            max_iterations = self.config.max_iterations

        logger.debug(f"Generating visualization for: {requirement[:50]}...")

        # Step 1: Analyze data
        data_profile = self._analyze_data(data)

        # Step 2: Parse requirement
        parsed_requirement = self._parse_requirement(requirement, context)

        # Step 3: Generate initial design
        chart_config = self._generate_initial_design(data_profile, parsed_requirement)

        # Step 4: Refinement loop with Critic
        final_critique = None
        iteration = 0

        if self.critic and self.config.use_critic_feedback:
            for _iteration in range(max_iterations):
                # Render chart
                chart_image = self._render_chart(chart_config, data)

                # Get critique
                critique = self.critic.evaluate(
                    chart_image=chart_image, chart_config=chart_config, data=data
                )

                if critique.is_good:
                    final_critique = critique
                    break

                # Refine based on feedback
                chart_config = self._refine_design(chart_config, critique)
                final_critique = critique

            iteration += 1

        # Step 5: Generate rationale
        rationale = self._generate_rationale(
            chart_config, data_profile, parsed_requirement
        )

        # Record for learning
        self._record_generation(
            data_profile, parsed_requirement, chart_config, final_critique
        )

        return GenerationResult(
            config=chart_config,
            rationale=rationale,
            iterations=iteration,
            final_critique=final_critique,
        )

    def _analyze_data(self, data: pd.DataFrame) -> DataProfile:
        """
        Analyze the dataset to understand its characteristics.

        Args:
            data: The dataset

        Returns:
            DataProfile with data characteristics
        """
        column_types = {}
        numeric_stats = {}
        categorical_stats = {}
        temporal_columns = []

        for col in data.columns:
            dtype = data[col].dtype

            if pd.api.types.is_numeric_dtype(dtype):
                column_types[col] = "numerical"
                numeric_stats[col] = {
                    "min": float(data[col].min()),
                    "max": float(data[col].max()),
                    "mean": float(data[col].mean()),
                    "std": float(data[col].std()),
                    "median": float(data[col].median()),
                }

            elif pd.api.types.is_datetime64_any_dtype(dtype):
                column_types[col] = "temporal"
                temporal_columns.append(col)

            else:
                column_types[col] = "categorical"
                categorical_stats[col] = {
                    "n_unique": data[col].nunique(),
                    "top_values": data[col].value_counts().head(5).to_dict(),
                }

        # Determine primary type
        type_counts = {}
        for t in column_types.values():
            type_counts[t] = type_counts.get(t, 0) + 1

        if temporal_columns:
            primary_type = "temporal"
        elif type_counts.get("numerical", 0) > type_counts.get("categorical", 0):
            primary_type = "numerical"
        elif type_counts.get("categorical", 0) > 0:
            primary_type = "categorical"
        else:
            primary_type = "mixed"

        return DataProfile(
            n_rows=len(data),
            n_cols=len(data.columns),
            column_types=column_types,
            numeric_stats=numeric_stats,
            categorical_stats=categorical_stats,
            temporal_columns=temporal_columns,
            primary_type=primary_type,
        )

    def _parse_requirement(
        self, requirement: str, context: Optional[Dict[str, Any]]
    ) -> ParsedRequirement:
        """
        Parse the natural language requirement.

        Args:
            requirement: User's requirement text
            context: Additional context

        Returns:
            ParsedRequirement with structured info
        """
        # Simple keyword-based parsing (will be enhanced with LLM)
        requirement_lower = requirement.lower()

        # Detect chart type hints
        chart_type_hint = None
        chart_keywords = {
            "bar": ["bar", "column"],
            "line": ["line", "trend", "over time"],
            "scatter": ["scatter", "correlation", "relationship"],
            "pie": ["pie", "proportion", "percentage"],
            "heatmap": ["heatmap", "heat map", "matrix"],
            "box": ["box", "distribution", "boxplot"],
        }

        for chart_type, keywords in chart_keywords.items():
            if any(kw in requirement_lower for kw in keywords):
                chart_type_hint = chart_type
                break

        # Detect analysis goal
        goal_keywords = {
            "comparison": ["compare", "versus", "vs", "difference"],
            "trend": ["trend", "over time", "change", "growth"],
            "distribution": ["distribution", "spread", "range"],
            "composition": ["composition", "breakdown", "parts"],
            "correlation": ["correlation", "relationship", "between"],
        }

        analysis_goal = "exploration"  # default
        for goal, keywords in goal_keywords.items():
            if any(kw in requirement_lower for kw in keywords):
                analysis_goal = goal
                break

        return ParsedRequirement(
            raw_text=requirement,
            chart_type_hint=chart_type_hint,
            fields_mentioned=[],  # TODO: Extract field mentions
            analysis_goal=analysis_goal,
            emphasis=context.get("emphasis") if context else None,
            audience=context.get("audience") if context else None,
        )

    def _generate_initial_design(
        self, data_profile: DataProfile, requirement: ParsedRequirement
    ) -> ChartConfig:
        """
        Generate initial chart design.

        Args:
            data_profile: Data characteristics
            requirement: Parsed requirement

        Returns:
            Initial chart configuration
        """
        # Determine chart type
        if requirement.chart_type_hint:
            chart_type = requirement.chart_type_hint
        else:
            chart_type = self._recommend_chart_type(data_profile, requirement)

        # Get recommendations from knowledge base
        if self.knowledge_base:
            recommendations = self.knowledge_base.get_recommendations(
                data_profile, requirement
            )
        else:
            recommendations = {}

        # Build initial config
        config = ChartConfig(
            chart_type=chart_type,
            title=self._generate_title(requirement),
            x_field=self._select_x_field(data_profile, requirement),
            y_field=self._select_y_field(data_profile, requirement),
            color_scheme=recommendations.get("color_scheme", "default"),
            aspect_ratio=recommendations.get("aspect_ratio", 1.6),
        )

        return config

    def _recommend_chart_type(
        self, data_profile: DataProfile, requirement: ParsedRequirement
    ) -> str:
        """Recommend chart type based on data and requirement."""
        # Simple recommendation logic
        goal = requirement.analysis_goal
        primary_type = data_profile.primary_type

        recommendations = {
            ("trend", "temporal"): "line",
            ("trend", "numerical"): "line",
            ("comparison", "categorical"): "bar",
            ("comparison", "numerical"): "bar",
            ("distribution", "numerical"): "histogram",
            ("composition", "categorical"): "bar",  # stacked bar
            ("correlation", "numerical"): "scatter",
        }

        return recommendations.get((goal, primary_type), "bar")

    def _select_x_field(
        self, data_profile: DataProfile, requirement: ParsedRequirement
    ) -> Optional[str]:
        """Select the X-axis field."""
        # Prefer temporal columns for X-axis
        if data_profile.temporal_columns:
            return data_profile.temporal_columns[0]

        # Otherwise, prefer categorical
        for col, col_type in data_profile.column_types.items():
            if col_type == "categorical":
                return col

        return None

    def _select_y_field(
        self, data_profile: DataProfile, requirement: ParsedRequirement
    ) -> Optional[str]:
        """Select the Y-axis field."""
        # Prefer numerical columns for Y-axis
        for col, col_type in data_profile.column_types.items():
            if col_type == "numerical":
                return col

        return None

    def _generate_title(self, requirement: ParsedRequirement) -> str:
        """Generate chart title."""
        # Simple title generation
        return f"Visualization: {requirement.analysis_goal.title()}"

    def _render_chart(self, config: ChartConfig, data: pd.DataFrame) -> Image.Image:
        """
        Render chart to image.

        Args:
            config: Chart configuration
            data: Data to visualize

        Returns:
            Rendered chart image
        """
        # TODO: Implement actual rendering
        # For now, return a placeholder
        from PIL import Image

        return Image.new("RGB", (800, 600), color="white")

    def _refine_design(
        self, current_config: ChartConfig, critique: "CritiqueResult"
    ) -> ChartConfig:
        """
        Refine design based on critique.

        Args:
            current_config: Current chart configuration
            critique: Feedback from critic

        Returns:
            Refined chart configuration
        """
        refined = current_config.copy()

        # Process each issue
        for issue in critique.issues:
            if issue.issue_type.value == "truncated_axis":
                # Fix by ensuring axis starts at 0
                if hasattr(refined, "y_axis"):
                    refined.y_axis.min = 0

            elif issue.issue_type.value == "aspect_ratio_distortion":
                # Fix by using standard ratio
                refined.aspect_ratio = 1.6

            elif issue.issue_type.value == "3d_distortion":
                # Remove 3D effects
                refined.use_3d = False

            # Add more refinement rules as needed

        return refined

    def _generate_rationale(
        self,
        config: ChartConfig,
        data_profile: DataProfile,
        requirement: ParsedRequirement,
    ) -> str:
        """
        Generate explanation of design decisions.

        Args:
            config: Final chart configuration
            data_profile: Data characteristics
            requirement: User requirement

        Returns:
            Rationale text
        """
        rationale_parts = []

        rationale_parts.append(
            f"Chart type '{config.chart_type}' was selected for "
            f"{requirement.analysis_goal} analysis of {data_profile.primary_type} data."
        )

        if config.x_field:
            rationale_parts.append(f"X-axis shows '{config.x_field}'.")

        if config.y_field:
            rationale_parts.append(f"Y-axis shows '{config.y_field}'.")

        return " ".join(rationale_parts)

    def _record_generation(
        self,
        data_profile: DataProfile,
        requirement: ParsedRequirement,
        config: ChartConfig,
        critique: Optional["CritiqueResult"],
    ) -> None:
        """Record generation for later analysis."""
        self.generation_history.append(
            {
                "data_profile": data_profile,
                "requirement": requirement,
                "config": config,
                "critique": critique,
                "epoch": self.state.epoch,
                "step": self.state.step,
            }
        )

    def update(self, reward: float, feedback: Any) -> None:
        """
        Update agent based on reward.

        Args:
            reward: Reward signal from multi-dimensional evaluation
            feedback: Additional feedback
        """
        self.state.record(
            {
                "reward": reward,
                "won": reward > 0.5,  # Consider > 0.5 as success
            }
        )

        if reward < 0.5:
            logger.debug("Low reward, analyzing for improvement")
            self._analyze_for_improvement(feedback)

    def _analyze_for_improvement(self, feedback: Any) -> None:
        """Analyze feedback to improve future generations."""
        # TODO: Implement learning from feedback
        pass


class VisualizationKnowledge:
    """Knowledge base for visualization best practices."""

    def __init__(self):
        self._load_knowledge()

    def _load_knowledge(self) -> None:
        """Load visualization knowledge."""
        self.chart_recommendations = {
            ("temporal", "trend"): ["line", "area"],
            ("categorical", "comparison"): ["bar", "grouped_bar"],
            ("numerical", "distribution"): ["histogram", "box", "violin"],
            ("numerical", "correlation"): ["scatter", "heatmap"],
            ("categorical", "composition"): ["stacked_bar", "pie"],
        }

        self.color_schemes = {
            "sequential": ["Blues", "Greens", "Oranges"],
            "diverging": ["RdBu", "PiYG", "BrBG"],
            "categorical": ["Set1", "Set2", "Paired"],
        }

        self.best_practices = {
            "bar": {
                "y_axis_start": 0,
                "max_categories": 10,
            },
            "pie": {
                "max_slices": 5,
                "avoid_3d": True,
            },
            "line": {
                "aspect_ratio_range": (1.5, 2.5),
            },
        }

    def get_recommendations(
        self, data_profile: DataProfile, requirement: ParsedRequirement
    ) -> Dict[str, Any]:
        """Get recommendations for the given context."""
        recommendations = {}

        # Chart type
        key = (data_profile.primary_type, requirement.analysis_goal)
        if key in self.chart_recommendations:
            recommendations["chart_types"] = self.chart_recommendations[key]

        # Color scheme
        if data_profile.primary_type == "categorical":
            recommendations["color_scheme"] = "Set1"
        else:
            recommendations["color_scheme"] = "Blues"

        # Aspect ratio
        recommendations["aspect_ratio"] = 1.6

        return recommendations
