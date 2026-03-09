"""Tests for Generator Agent core functionality (Issue #15)."""

import numpy as np
import pandas as pd
import pytest

from src.agents.generator.agent import (
    CHART_CONSTRAINTS,
    ChartTypeScore,
    DataProfile,
    GenerationResult,
    GeneratorAgent,
    GeneratorConfig,
    ParsedRequirement,
    VisualizationKnowledge,
)
from src.data.chart_config import ScaleType

# ==================== Fixtures ====================


@pytest.fixture
def generator() -> GeneratorAgent:
    """Create a Generator Agent without critic."""
    config = GeneratorConfig(use_knowledge_base=True)
    return GeneratorAgent(config=config)


@pytest.fixture
def generator_no_kb() -> GeneratorAgent:
    """Create a Generator Agent without knowledge base."""
    config = GeneratorConfig(use_knowledge_base=False)
    return GeneratorAgent(config=config)


@pytest.fixture
def numeric_df() -> pd.DataFrame:
    """Numerical-heavy DataFrame."""
    np.random.seed(42)
    return pd.DataFrame(
        {
            "price": np.random.uniform(10, 100, 50),
            "quantity": np.random.randint(1, 20, 50),
            "revenue": np.random.uniform(100, 2000, 50),
        }
    )


@pytest.fixture
def categorical_df() -> pd.DataFrame:
    """Categorical + numeric DataFrame."""
    return pd.DataFrame(
        {
            "category": ["A", "B", "C", "D", "E"] * 10,
            "region": ["North", "South", "East", "West", "Central"] * 10,
            "sales": np.random.randint(100, 1000, 50),
            "profit": np.random.uniform(10, 200, 50),
        }
    )


@pytest.fixture
def temporal_df() -> pd.DataFrame:
    """Time-series DataFrame."""
    dates = pd.date_range("2024-01-01", periods=30, freq="D")
    return pd.DataFrame(
        {
            "date": dates,
            "value": np.random.randn(30).cumsum() + 100,
            "volume": np.random.randint(1000, 5000, 30),
        }
    )


@pytest.fixture
def mixed_df() -> pd.DataFrame:
    """Mixed-type DataFrame."""
    dates = pd.date_range("2024-01-01", periods=20, freq="W")
    return pd.DataFrame(
        {
            "date": dates,
            "product": ["Widget", "Gadget", "Doohickey", "Thingamajig"] * 5,
            "sales": np.random.randint(50, 500, 20),
            "rating": np.random.uniform(1, 5, 20),
        }
    )


@pytest.fixture
def outlier_df() -> pd.DataFrame:
    """Create a DataFrame with outliers."""
    values = list(np.random.normal(50, 5, 47))
    values.extend([200, -100, 300])  # Clear outliers
    return pd.DataFrame(
        {
            "category": ["A", "B", "C", "D", "E"] * 10,
            "value": values,
        }
    )


@pytest.fixture
def high_cardinality_df() -> pd.DataFrame:
    """Create a DataFrame with high cardinality categorical."""
    return pd.DataFrame(
        {
            "user_id": [f"user_{i}" for i in range(100)],
            "score": np.random.randint(0, 100, 100),
        }
    )


# ==================== DataProfile Tests ====================


class TestDataAnalysis:
    """Test data analysis / DataProfile creation."""

    def test_numeric_data_profile(
        self, generator: GeneratorAgent, numeric_df: pd.DataFrame
    ):
        profile = generator._analyze_data(numeric_df)
        assert profile.primary_type == "numerical"
        assert profile.n_numeric == 3
        assert profile.n_categorical == 0
        assert profile.n_rows == 50
        assert "price" in profile.numeric_stats
        assert "mean" in profile.numeric_stats["price"]

    def test_categorical_data_profile(
        self, generator: GeneratorAgent, categorical_df: pd.DataFrame
    ):
        profile = generator._analyze_data(categorical_df)
        assert profile.primary_type == "categorical"
        assert profile.n_categorical == 2
        assert "category" in profile.categorical_stats
        assert profile.categorical_stats["category"]["n_unique"] == 5

    def test_temporal_data_profile(
        self, generator: GeneratorAgent, temporal_df: pd.DataFrame
    ):
        profile = generator._analyze_data(temporal_df)
        assert profile.primary_type == "temporal"
        assert len(profile.temporal_columns) == 1
        assert "date" in profile.temporal_columns

    def test_correlations_computed(
        self, generator: GeneratorAgent, numeric_df: pd.DataFrame
    ):
        profile = generator._analyze_data(numeric_df)
        assert len(profile.correlations) > 0

    def test_skewness_computed(
        self, generator: GeneratorAgent, numeric_df: pd.DataFrame
    ):
        profile = generator._analyze_data(numeric_df)
        assert len(profile.skewness) > 0

    def test_outlier_detection(
        self, generator: GeneratorAgent, outlier_df: pd.DataFrame
    ):
        profile = generator._analyze_data(outlier_df)
        assert profile.has_outliers.get("value", False) is True

    def test_high_cardinality_detection(
        self, generator: GeneratorAgent, high_cardinality_df: pd.DataFrame
    ):
        profile = generator._analyze_data(high_cardinality_df)
        assert "user_id" in profile.high_cardinality_cols

    def test_low_cardinality_detection(
        self, generator: GeneratorAgent, categorical_df: pd.DataFrame
    ):
        profile = generator._analyze_data(categorical_df)
        assert "category" in profile.low_cardinality_cols

    def test_empty_numeric_column(self, generator: GeneratorAgent):
        df = pd.DataFrame({"val": pd.Series([], dtype=float)})
        profile = generator._analyze_data(df)
        assert profile.numeric_stats["val"]["mean"] == 0.0


# ==================== ParsedRequirement Tests ====================


class TestRequirementParsing:
    """Test requirement parsing."""

    def test_chart_type_hint_bar(
        self, generator: GeneratorAgent, categorical_df: pd.DataFrame
    ):
        req = generator._parse_requirement(
            "Show a bar chart of sales", categorical_df, None
        )
        assert req.chart_type_hint == "bar"

    def test_chart_type_hint_scatter(
        self, generator: GeneratorAgent, numeric_df: pd.DataFrame
    ):
        req = generator._parse_requirement(
            "Create a scatter plot of price vs quantity", numeric_df, None
        )
        assert req.chart_type_hint == "scatter"

    def test_chart_type_hint_none(
        self, generator: GeneratorAgent, numeric_df: pd.DataFrame
    ):
        req = generator._parse_requirement("Show me the data", numeric_df, None)
        assert req.chart_type_hint is None

    def test_analysis_goal_trend(
        self, generator: GeneratorAgent, temporal_df: pd.DataFrame
    ):
        req = generator._parse_requirement(
            "Show the trend over time", temporal_df, None
        )
        assert req.analysis_goal == "trend"

    def test_analysis_goal_comparison(
        self, generator: GeneratorAgent, categorical_df: pd.DataFrame
    ):
        req = generator._parse_requirement(
            "Compare sales across categories", categorical_df, None
        )
        assert req.analysis_goal == "comparison"

    def test_analysis_goal_distribution(
        self, generator: GeneratorAgent, numeric_df: pd.DataFrame
    ):
        req = generator._parse_requirement(
            "Show the distribution of prices", numeric_df, None
        )
        assert req.analysis_goal == "distribution"

    def test_analysis_goal_correlation(
        self, generator: GeneratorAgent, numeric_df: pd.DataFrame
    ):
        req = generator._parse_requirement(
            "Show the correlation between price and quantity", numeric_df, None
        )
        assert req.analysis_goal == "correlation"

    def test_analysis_goal_composition(
        self, generator: GeneratorAgent, categorical_df: pd.DataFrame
    ):
        req = generator._parse_requirement(
            "Show the composition of sales", categorical_df, None
        )
        assert req.analysis_goal == "composition"

    def test_default_goal_exploration(
        self, generator: GeneratorAgent, numeric_df: pd.DataFrame
    ):
        req = generator._parse_requirement("Show me the data", numeric_df, None)
        assert req.analysis_goal == "exploration"

    def test_secondary_goals(
        self, generator: GeneratorAgent, temporal_df: pd.DataFrame
    ):
        req = generator._parse_requirement(
            "Compare trends over time and show distribution", temporal_df, None
        )
        assert req.analysis_goal in ("comparison", "trend")
        assert len(req.secondary_goals) >= 1

    def test_field_extraction(
        self, generator: GeneratorAgent, categorical_df: pd.DataFrame
    ):
        req = generator._parse_requirement(
            "Compare sales and profit across regions", categorical_df, None
        )
        assert "sales" in req.fields_mentioned
        assert "profit" in req.fields_mentioned

    def test_aggregation_detection(
        self, generator: GeneratorAgent, categorical_df: pd.DataFrame
    ):
        req = generator._parse_requirement(
            "Show total sales by category", categorical_df, None
        )
        assert req.show_aggregation == "sum"

    def test_aggregation_average(
        self, generator: GeneratorAgent, categorical_df: pd.DataFrame
    ):
        req = generator._parse_requirement("Show average profit", categorical_df, None)
        assert req.show_aggregation == "mean"

    def test_context_emphasis(
        self, generator: GeneratorAgent, numeric_df: pd.DataFrame
    ):
        req = generator._parse_requirement(
            "Show data", numeric_df, {"emphasis": "outliers", "audience": "executives"}
        )
        assert req.emphasis == "outliers"
        assert req.audience == "executives"

    def test_stacked_bar_hint(
        self, generator: GeneratorAgent, categorical_df: pd.DataFrame
    ):
        req = generator._parse_requirement(
            "Show a stacked bar chart", categorical_df, None
        )
        assert req.chart_type_hint == "stacked_bar"

    def test_histogram_hint(self, generator: GeneratorAgent, numeric_df: pd.DataFrame):
        req = generator._parse_requirement(
            "Show a histogram of prices", numeric_df, None
        )
        assert req.chart_type_hint == "histogram"


# ==================== Chart Type Recommendation Tests ====================


class TestChartTypeRecommendation:
    """Test chart type recommendation logic."""

    def test_trend_temporal_recommends_line(
        self, generator: GeneratorAgent, temporal_df: pd.DataFrame
    ):
        profile = generator._analyze_data(temporal_df)
        req = ParsedRequirement(
            raw_text="trend",
            chart_type_hint=None,
            fields_mentioned=[],
            analysis_goal="trend",
        )
        chart_type = generator._recommend_chart_type(profile, req)
        assert chart_type == "line"

    def test_comparison_categorical_recommends_bar(
        self, generator: GeneratorAgent, categorical_df: pd.DataFrame
    ):
        profile = generator._analyze_data(categorical_df)
        req = ParsedRequirement(
            raw_text="compare",
            chart_type_hint=None,
            fields_mentioned=[],
            analysis_goal="comparison",
        )
        chart_type = generator._recommend_chart_type(profile, req)
        assert chart_type == "bar"

    def test_distribution_numerical_recommends_histogram(
        self, generator: GeneratorAgent, numeric_df: pd.DataFrame
    ):
        profile = generator._analyze_data(numeric_df)
        req = ParsedRequirement(
            raw_text="distribution",
            chart_type_hint=None,
            fields_mentioned=[],
            analysis_goal="distribution",
        )
        chart_type = generator._recommend_chart_type(profile, req)
        assert chart_type == "histogram"

    def test_correlation_recommends_scatter(
        self, generator: GeneratorAgent, numeric_df: pd.DataFrame
    ):
        profile = generator._analyze_data(numeric_df)
        req = ParsedRequirement(
            raw_text="correlation",
            chart_type_hint=None,
            fields_mentioned=[],
            analysis_goal="correlation",
        )
        chart_type = generator._recommend_chart_type(profile, req)
        assert chart_type == "scatter"

    def test_composition_recommends_stacked_bar(
        self, generator: GeneratorAgent, categorical_df: pd.DataFrame
    ):
        profile = generator._analyze_data(categorical_df)
        req = ParsedRequirement(
            raw_text="composition",
            chart_type_hint=None,
            fields_mentioned=[],
            analysis_goal="composition",
        )
        chart_type = generator._recommend_chart_type(profile, req)
        assert chart_type == "stacked_bar"

    def test_pie_penalized_many_categories(self, generator: GeneratorAgent):
        """Pie chart should be penalized with many categories."""
        df = pd.DataFrame(
            {
                "cat": [f"cat_{i}" for i in range(20)],
                "val": range(20),
            }
        )
        profile = generator._analyze_data(df)
        req = ParsedRequirement(
            raw_text="composition",
            chart_type_hint=None,
            fields_mentioned=[],
            analysis_goal="composition",
        )
        scores = generator._score_chart_types(profile, req)
        pie_scores = [s for s in scores if s.chart_type == "pie"]
        stacked_scores = [s for s in scores if s.chart_type == "stacked_bar"]
        if pie_scores and stacked_scores:
            assert pie_scores[0].score < stacked_scores[0].score

    def test_scatter_penalized_insufficient_numeric(self, generator: GeneratorAgent):
        """Scatter should be penalized with only 1 numeric column."""
        df = pd.DataFrame(
            {
                "cat": ["A", "B", "C"],
                "val": [1, 2, 3],
            }
        )
        profile = generator._analyze_data(df)
        req = ParsedRequirement(
            raw_text="correlation",
            chart_type_hint=None,
            fields_mentioned=[],
            analysis_goal="correlation",
        )
        scores = generator._score_chart_types(profile, req)
        scatter_scores = [s for s in scores if s.chart_type == "scatter"]
        if scatter_scores:
            # Should have penalty applied
            assert any("insufficient" in r for r in scatter_scores[0].reasons)

    def test_explicit_hint_overrides(
        self, generator: GeneratorAgent, categorical_df: pd.DataFrame
    ):
        """Chart type hint should override recommendation."""
        profile = generator._analyze_data(categorical_df)
        req = ParsedRequirement(
            raw_text="pie chart",
            chart_type_hint="pie",
            fields_mentioned=[],
            analysis_goal="comparison",
        )
        config = generator._generate_initial_design(profile, req)
        assert config.chart_type == "pie"

    def test_score_chart_types_returns_list(
        self, generator: GeneratorAgent, numeric_df: pd.DataFrame
    ):
        profile = generator._analyze_data(numeric_df)
        req = ParsedRequirement(
            raw_text="explore",
            chart_type_hint=None,
            fields_mentioned=[],
            analysis_goal="exploration",
        )
        scores = generator._score_chart_types(profile, req)
        assert isinstance(scores, list)
        assert all(isinstance(s, ChartTypeScore) for s in scores)


# ==================== Visual Encoding Tests ====================


class TestVisualEncoding:
    """Test visual encoding selection."""

    def test_x_field_temporal(
        self, generator: GeneratorAgent, temporal_df: pd.DataFrame
    ):
        profile = generator._analyze_data(temporal_df)
        req = ParsedRequirement(
            raw_text="trend",
            chart_type_hint=None,
            fields_mentioned=[],
            analysis_goal="trend",
        )
        x = generator._select_x_field(profile, req)
        assert x == "date"

    def test_x_field_categorical(
        self, generator: GeneratorAgent, categorical_df: pd.DataFrame
    ):
        profile = generator._analyze_data(categorical_df)
        req = ParsedRequirement(
            raw_text="compare",
            chart_type_hint=None,
            fields_mentioned=[],
            analysis_goal="comparison",
        )
        x = generator._select_x_field(profile, req)
        assert profile.column_types.get(x) == "categorical"

    def test_x_field_from_mentioned_fields(
        self, generator: GeneratorAgent, categorical_df: pd.DataFrame
    ):
        profile = generator._analyze_data(categorical_df)
        req = ParsedRequirement(
            raw_text="compare region",
            chart_type_hint=None,
            fields_mentioned=["region"],
            analysis_goal="comparison",
        )
        x = generator._select_x_field(profile, req)
        assert x == "region"

    def test_y_field_numeric(
        self, generator: GeneratorAgent, categorical_df: pd.DataFrame
    ):
        profile = generator._analyze_data(categorical_df)
        req = ParsedRequirement(
            raw_text="sales",
            chart_type_hint=None,
            fields_mentioned=["sales"],
            analysis_goal="comparison",
        )
        y = generator._select_y_field(profile, req)
        assert profile.column_types.get(y) == "numerical"

    def test_y_field_avoids_x_field(
        self, generator: GeneratorAgent, numeric_df: pd.DataFrame
    ):
        profile = generator._analyze_data(numeric_df)
        req = ParsedRequirement(
            raw_text="correlation",
            chart_type_hint=None,
            fields_mentioned=[],
            analysis_goal="correlation",
        )
        x = generator._select_x_field(profile, req)
        y = generator._select_y_field(profile, req, x_field=x)
        assert x != y

    def test_color_field_for_scatter(
        self, generator: GeneratorAgent, mixed_df: pd.DataFrame
    ):
        profile = generator._analyze_data(mixed_df)
        req = ParsedRequirement(
            raw_text="explore",
            chart_type_hint=None,
            fields_mentioned=[],
            analysis_goal="exploration",
        )
        color = generator._select_color_field(profile, req, "scatter", "date", "sales")
        assert color is not None
        assert profile.column_types.get(color) == "categorical"

    def test_no_color_field_for_pie(
        self, generator: GeneratorAgent, categorical_df: pd.DataFrame
    ):
        profile = generator._analyze_data(categorical_df)
        req = ParsedRequirement(
            raw_text="composition",
            chart_type_hint=None,
            fields_mentioned=[],
            analysis_goal="composition",
        )
        color = generator._select_color_field(profile, req, "pie", "category", "sales")
        assert color is None

    def test_size_field_for_bubble(
        self, generator: GeneratorAgent, numeric_df: pd.DataFrame
    ):
        profile = generator._analyze_data(numeric_df)
        size = generator._select_size_field(profile, "bubble", {"price", "quantity"})
        assert size is not None
        assert size not in {"price", "quantity"}

    def test_no_size_field_for_bar(
        self, generator: GeneratorAgent, numeric_df: pd.DataFrame
    ):
        profile = generator._analyze_data(numeric_df)
        size = generator._select_size_field(profile, "bar", set())
        assert size is None

    def test_axis_config_temporal(
        self, generator: GeneratorAgent, temporal_df: pd.DataFrame
    ):
        profile = generator._analyze_data(temporal_df)
        axis = generator._build_axis_config("date", profile, "line", "x")
        assert axis.scale_type == ScaleType.TIME

    def test_axis_config_categorical(
        self, generator: GeneratorAgent, categorical_df: pd.DataFrame
    ):
        profile = generator._analyze_data(categorical_df)
        axis = generator._build_axis_config("category", profile, "bar", "x")
        assert axis.scale_type == ScaleType.CATEGORICAL
        assert axis.show_grid is False

    def test_axis_y_starts_at_zero_for_bar(
        self, generator: GeneratorAgent, categorical_df: pd.DataFrame
    ):
        profile = generator._analyze_data(categorical_df)
        axis = generator._build_axis_config("sales", profile, "bar", "y")
        assert axis.min_value == 0


# ==================== Initial Design Generation Tests ====================


class TestInitialDesignGeneration:
    """Test full design generation pipeline."""

    def test_generate_bar_chart(
        self, generator: GeneratorAgent, categorical_df: pd.DataFrame
    ):
        result = generator.generate(categorical_df, "Compare sales across categories")
        assert result.config.chart_type == "bar"
        assert result.config.x_field is not None
        assert result.config.y_field is not None
        assert result.rationale != ""

    def test_generate_line_chart(
        self, generator: GeneratorAgent, temporal_df: pd.DataFrame
    ):
        result = generator.generate(temporal_df, "Show the trend over time")
        assert result.config.chart_type == "line"
        assert result.config.x_field == "date"

    def test_generate_scatter_chart(
        self, generator: GeneratorAgent, numeric_df: pd.DataFrame
    ):
        result = generator.generate(
            numeric_df, "Show the correlation between price and quantity"
        )
        assert result.config.chart_type == "scatter"

    def test_generate_histogram(
        self, generator: GeneratorAgent, numeric_df: pd.DataFrame
    ):
        result = generator.generate(numeric_df, "Show a histogram of prices")
        assert result.config.chart_type == "histogram"
        assert "bins" in result.config.options

    def test_generate_pie_chart(
        self, generator: GeneratorAgent, categorical_df: pd.DataFrame
    ):
        result = generator.generate(categorical_df, "Show a pie chart of sales")
        assert result.config.chart_type == "pie"
        assert result.config.aspect_ratio == 1.0

    def test_generate_stacked_bar(
        self, generator: GeneratorAgent, categorical_df: pd.DataFrame
    ):
        result = generator.generate(categorical_df, "Show a stacked bar chart of sales")
        assert result.config.chart_type == "stacked_bar"

    def test_generate_box_plot(
        self, generator: GeneratorAgent, numeric_df: pd.DataFrame
    ):
        result = generator.generate(numeric_df, "Show a box plot of price distribution")
        assert result.config.chart_type == "box"

    def test_no_3d_by_default(
        self, generator: GeneratorAgent, categorical_df: pd.DataFrame
    ):
        result = generator.generate(categorical_df, "Show sales")
        assert result.config.use_3d is False

    def test_aspect_ratio_follows_chart_type(
        self, generator: GeneratorAgent, temporal_df: pd.DataFrame
    ):
        result = generator.generate(temporal_df, "Show the trend over time")
        expected = CHART_CONSTRAINTS.get("line", {}).get("aspect_ratio", 1.6)
        assert result.config.aspect_ratio == expected

    def test_legend_shown_when_color_field(
        self, generator: GeneratorAgent, mixed_df: pd.DataFrame
    ):
        result = generator.generate(mixed_df, "Show a scatter plot of sales by product")
        if result.config.color_field:
            assert result.config.legend.show is True

    def test_iterations_zero_without_critic(
        self, generator: GeneratorAgent, numeric_df: pd.DataFrame
    ):
        result = generator.generate(numeric_df, "Show data")
        assert result.iterations == 0
        assert result.final_critique is None

    def test_generation_recorded(
        self, generator: GeneratorAgent, numeric_df: pd.DataFrame
    ):
        generator.generate(numeric_df, "Show data")
        assert len(generator.generation_history) == 1

    def test_generate_without_knowledge_base(
        self, generator_no_kb: GeneratorAgent, categorical_df: pd.DataFrame
    ):
        result = generator_no_kb.generate(categorical_df, "Compare sales")
        assert result.config.chart_type is not None

    def test_forward_alias(self, generator: GeneratorAgent, numeric_df: pd.DataFrame):
        result = generator.forward(numeric_df, "Show data")
        assert isinstance(result, GenerationResult)


# ==================== Rationale Generation Tests ====================


class TestRationaleGeneration:
    """Test rationale generation."""

    def test_rationale_contains_chart_type(
        self, generator: GeneratorAgent, categorical_df: pd.DataFrame
    ):
        result = generator.generate(categorical_df, "Compare sales")
        assert "[Chart Type]" in result.rationale
        assert result.config.chart_type in result.rationale

    def test_rationale_contains_encoding(
        self, generator: GeneratorAgent, categorical_df: pd.DataFrame
    ):
        result = generator.generate(categorical_df, "Compare sales")
        assert "[Encoding]" in result.rationale

    def test_rationale_contains_best_practices(
        self, generator: GeneratorAgent, categorical_df: pd.DataFrame
    ):
        result = generator.generate(categorical_df, "Compare sales")
        assert "[Best Practices]" in result.rationale

    def test_rationale_mentions_explicit_hint(
        self, generator: GeneratorAgent, categorical_df: pd.DataFrame
    ):
        result = generator.generate(categorical_df, "Show a pie chart of sales")
        assert "explicitly requested" in result.rationale

    def test_rationale_mentions_fields(
        self, generator: GeneratorAgent, categorical_df: pd.DataFrame
    ):
        result = generator.generate(categorical_df, "Compare sales across categories")
        assert "X-axis" in result.rationale or "Y-axis" in result.rationale


# ==================== Title Generation Tests ====================


class TestTitleGeneration:
    """Test title generation."""

    def test_title_includes_goal(
        self, generator: GeneratorAgent, categorical_df: pd.DataFrame
    ):
        result = generator.generate(categorical_df, "Compare sales")
        assert "Comparison" in result.config.title

    def test_title_includes_fields(
        self, generator: GeneratorAgent, categorical_df: pd.DataFrame
    ):
        result = generator.generate(categorical_df, "Compare sales across regions")
        assert "sales" in result.config.title or "Comparison" in result.config.title

    def test_trend_title(self, generator: GeneratorAgent, temporal_df: pd.DataFrame):
        result = generator.generate(temporal_df, "Show the trend over time")
        assert "Trend" in result.config.title


# ==================== Chart Options Tests ====================


class TestChartOptions:
    """Test chart-specific options."""

    def test_histogram_bins(self, generator: GeneratorAgent, numeric_df: pd.DataFrame):
        result = generator.generate(numeric_df, "Show a histogram of prices")
        assert "bins" in result.config.options
        assert 5 <= result.config.options["bins"] <= 30

    def test_pie_max_slices(
        self, generator: GeneratorAgent, categorical_df: pd.DataFrame
    ):
        result = generator.generate(categorical_df, "Show a pie chart")
        assert "max_slices" in result.config.options

    def test_scatter_trendline_for_correlation(
        self, generator: GeneratorAgent, numeric_df: pd.DataFrame
    ):
        result = generator.generate(
            numeric_df, "Show the correlation between price and quantity"
        )
        if result.config.chart_type == "scatter":
            assert result.config.options.get("show_trendline") is True

    def test_box_show_outliers(
        self, generator: GeneratorAgent, numeric_df: pd.DataFrame
    ):
        result = generator.generate(numeric_df, "Show a box plot of prices")
        assert result.config.options.get("show_outliers") is True


# ==================== Color Config Tests ====================


class TestColorConfig:
    """Test color configuration."""

    def test_categorical_color_scheme(
        self, generator: GeneratorAgent, categorical_df: pd.DataFrame
    ):
        profile = generator._analyze_data(categorical_df)
        req = ParsedRequirement(
            raw_text="compare",
            chart_type_hint=None,
            fields_mentioned=[],
            analysis_goal="comparison",
        )
        color = generator._select_color_config(profile, req, "bar", "category")
        assert color.scale_type == "categorical"

    def test_heatmap_sequential_scheme(
        self, generator: GeneratorAgent, numeric_df: pd.DataFrame
    ):
        profile = generator._analyze_data(numeric_df)
        req = ParsedRequirement(
            raw_text="correlation",
            chart_type_hint=None,
            fields_mentioned=[],
            analysis_goal="correlation",
        )
        color = generator._select_color_config(profile, req, "heatmap", None)
        assert color.scale_type == "sequential"


# ==================== Agent State Tests ====================


class TestAgentState:
    """Test agent state management."""

    def test_update_records_reward(self, generator: GeneratorAgent):
        generator.update(0.8, None)
        assert generator.state.step == 1
        assert generator.state.win_count == 1

    def test_update_low_reward(self, generator: GeneratorAgent):
        generator.update(0.3, None)
        assert generator.state.loss_count == 1

    def test_set_critic(self, generator: GeneratorAgent):
        from unittest.mock import MagicMock

        mock_critic = MagicMock()
        generator.set_critic(mock_critic)
        assert generator.critic == mock_critic

    def test_generation_result_to_dict(
        self, generator: GeneratorAgent, numeric_df: pd.DataFrame
    ):
        result = generator.generate(numeric_df, "Show data")
        d = result.to_dict()
        assert "config" in d
        assert "rationale" in d
        assert "iterations" in d


# ==================== VisualizationKnowledge Tests ====================


class TestVisualizationKnowledge:
    """Test VisualizationKnowledge class."""

    def test_get_recommendations(self):
        kb = VisualizationKnowledge()
        profile = DataProfile(
            n_rows=100,
            n_cols=3,
            column_types={"cat": "categorical", "val": "numerical"},
            numeric_stats={},
            categorical_stats={},
            temporal_columns=[],
            primary_type="categorical",
        )
        req = ParsedRequirement(
            raw_text="compare",
            chart_type_hint=None,
            fields_mentioned=[],
            analysis_goal="comparison",
        )
        recs = kb.get_recommendations(profile, req)
        assert "chart_types" in recs
        assert "bar" in recs["chart_types"]

    def test_color_scheme_categorical(self):
        kb = VisualizationKnowledge()
        profile = DataProfile(
            n_rows=10,
            n_cols=2,
            column_types={"cat": "categorical"},
            numeric_stats={},
            categorical_stats={},
            temporal_columns=[],
            primary_type="categorical",
        )
        req = ParsedRequirement(
            raw_text="",
            chart_type_hint=None,
            fields_mentioned=[],
            analysis_goal="exploration",
        )
        recs = kb.get_recommendations(profile, req)
        assert recs["color_scheme"] == "Set1"

    def test_color_scheme_numerical(self):
        kb = VisualizationKnowledge()
        profile = DataProfile(
            n_rows=10,
            n_cols=2,
            column_types={"val": "numerical"},
            numeric_stats={},
            categorical_stats={},
            temporal_columns=[],
            primary_type="numerical",
        )
        req = ParsedRequirement(
            raw_text="",
            chart_type_hint=None,
            fields_mentioned=[],
            analysis_goal="exploration",
        )
        recs = kb.get_recommendations(profile, req)
        assert recs["color_scheme"] == "Blues"


# ==================== Edge Cases ====================


class TestEdgeCases:
    """Test edge cases and robustness."""

    def test_single_row_df(self, generator: GeneratorAgent):
        df = pd.DataFrame({"a": [1], "b": ["x"]})
        result = generator.generate(df, "Show data")
        assert result.config.chart_type is not None

    def test_single_column_df(self, generator: GeneratorAgent):
        df = pd.DataFrame({"val": [1, 2, 3, 4, 5]})
        result = generator.generate(df, "Show distribution")
        assert result.config.chart_type is not None

    def test_all_same_values(self, generator: GeneratorAgent):
        df = pd.DataFrame({"val": [5] * 10, "cat": ["A"] * 10})
        result = generator.generate(df, "Show data")
        assert result.config is not None

    def test_max_iterations_respected(
        self, generator: GeneratorAgent, numeric_df: pd.DataFrame
    ):
        result = generator.generate(numeric_df, "Show data", max_iterations=1)
        assert result.iterations == 0  # No critic, so 0

    def test_empty_requirement(
        self, generator: GeneratorAgent, numeric_df: pd.DataFrame
    ):
        result = generator.generate(numeric_df, "")
        assert result.config.chart_type is not None
