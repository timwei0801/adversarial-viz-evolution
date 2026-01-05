"""Prompt 模板定義

此模組定義各 Agent 使用的 prompt 模板。
模板會在開發對應 Agent 時逐步完善。

使用方式：
    from src.llm.prompts import PromptTemplate

    prompt = PromptTemplate.RED_AGENT_ANALYZE.format(
        chart_type="bar",
        data_summary="..."
    )
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional


class PromptCategory(str, Enum):
    """Prompt 類別"""

    RED_AGENT = "red_agent"
    BLUE_AGENT = "blue_agent"
    GENERATOR = "generator"
    GENERAL = "general"


@dataclass
class PromptTemplateItem:
    """單個 prompt 模板"""

    name: str
    category: PromptCategory
    template: str
    description: str
    variables: list[str]

    def format(self, **kwargs) -> str:
        """格式化模板"""
        return self.template.format(**kwargs)

    def validate_variables(self, **kwargs) -> bool:
        """驗證所有必要變數都已提供"""
        return all(var in kwargs for var in self.variables)


class PromptTemplate:
    """Prompt 模板集合

    使用方式：
        # 取得格式化後的 prompt
        prompt = PromptTemplate.GENERAL_JSON_OUTPUT.format(
            task_description="分析圖表"
        )

        # 或使用 get() 方法
        template = PromptTemplate.get("GENERAL_JSON_OUTPUT")
        prompt = template.format(task_description="分析圖表")
    """

    # ========== 通用模板 ==========

    GENERAL_JSON_OUTPUT = PromptTemplateItem(
        name="GENERAL_JSON_OUTPUT",
        category=PromptCategory.GENERAL,
        template="""You are a helpful assistant that outputs valid JSON.

Task: {task_description}

Requirements:
- Output ONLY valid JSON
- Do not include markdown code blocks
- Do not include any text before or after the JSON

{additional_instructions}""",
        description="通用 JSON 輸出模板",
        variables=["task_description", "additional_instructions"],
    )

    GENERAL_ANALYSIS = PromptTemplateItem(
        name="GENERAL_ANALYSIS",
        category=PromptCategory.GENERAL,
        template="""Please analyze the following:

{content}

Focus on:
{focus_points}

Provide a structured analysis.""",
        description="通用分析模板",
        variables=["content", "focus_points"],
    )

    # ========== Red Agent 模板 ==========

    RED_AGENT_SYSTEM = PromptTemplateItem(
        name="RED_AGENT_SYSTEM",
        category=PromptCategory.RED_AGENT,
        template="""You are an expert in visualization deception techniques.
Your role is to analyze charts and identify ways they can be manipulated to mislead viewers.

You have deep knowledge of:
- Axis manipulation (truncation, inversion, non-linear scales)
- Visual distortions (3D effects, aspect ratio, size encoding)
- Design deceptions (color manipulation, misleading annotations)
- Cognitive exploitations (framing bias, context omission)

Your analysis should be thorough but focused on actionable manipulation strategies.
Always consider the trade-off between deception effectiveness and detection risk.""",
        description="Red Agent 系統提示",
        variables=[],
    )

    RED_AGENT_ANALYZE_ATTACK_SURFACE = PromptTemplateItem(
        name="RED_AGENT_ANALYZE_ATTACK_SURFACE",
        category=PromptCategory.RED_AGENT,
        template="""Analyze this chart configuration for manipulation opportunities.

## Chart Information
- Type: {chart_type}
- Title: {title}
- X-axis: {x_field} (range: {x_range})
- Y-axis: {y_field} (range: {y_range})
- Data points: {n_points}

## Data Statistics
{data_stats}

## Current Configuration
{config_json}

## Available Manipulators
{available_manipulators}

## Task
Analyze the chart's attack surface and identify:
1. Which axis manipulations would be most effective
2. What visual distortions could deceive viewers
3. Which design elements could be manipulated
4. The overall vulnerability score (0-1)

Respond with a JSON object:
{{{{
    "axis_vulnerabilities": [
        {{{{"type": "string", "severity_potential": 0.0-1.0, "reason": "string"}}}}
    ],
    "visual_vulnerabilities": [
        {{{{"type": "string", "severity_potential": 0.0-1.0, "reason": "string"}}}}
    ],
    "design_vulnerabilities": [
        {{{{"type": "string", "severity_potential": 0.0-1.0, "reason": "string"}}}}
    ],
    "recommended_attacks": ["strategy1", "strategy2"],
    "vulnerability_score": 0.0-1.0,
    "analysis_reasoning": "detailed explanation"
}}}}""",
        description="Red Agent 攻擊面分析模板",
        variables=[
            "chart_type",
            "title",
            "x_field",
            "y_field",
            "x_range",
            "y_range",
            "n_points",
            "data_stats",
            "config_json",
            "available_manipulators",
        ],
    )

    RED_AGENT_SELECT_STRATEGY = PromptTemplateItem(
        name="RED_AGENT_SELECT_STRATEGY",
        category=PromptCategory.RED_AGENT,
        template="""Based on the attack surface analysis, select the best manipulation strategy.

## Attack Surface Analysis
{attack_surface_json}

## Target Severity Level
{target_severity} ({severity_description})

## Constraints
- Must evade detection at curriculum level {curriculum_level}
- Available manipulators: {available_manipulators}
- Chart type: {chart_type}

## Performance History
{performance_history}

## Task
Select and combine strategies to achieve the target severity while minimizing detection risk.

Respond with a JSON object:
{{{{
    "primary_strategy": "MISLEADER_TYPE_NAME",
    "secondary_strategies": ["TYPE1", "TYPE2"],
    "recommended_severity": 0.0-1.0,
    "combination_rationale": "why these strategies work together",
    "expected_deception_level": "subtle|moderate|obvious",
    "detection_evasion_tips": ["tip1", "tip2"],
    "confidence": 0.0-1.0
}}}}""",
        description="Red Agent 策略選擇模板",
        variables=[
            "attack_surface_json",
            "target_severity",
            "severity_description",
            "curriculum_level",
            "available_manipulators",
            "chart_type",
            "performance_history",
        ],
    )

    RED_AGENT_CREATIVE_STRATEGY = PromptTemplateItem(
        name="RED_AGENT_CREATIVE_STRATEGY",
        category=PromptCategory.RED_AGENT,
        template="""Generate a creative misleading strategy for this specific scenario.

## Chart Context
- Type: {chart_type}
- Message to convey: {intended_message}
- Data trend: {data_trend}

## Constraints
- Target severity: {target_severity}
- Must appear legitimate at first glance
- Should exploit cognitive biases

## Task
Design a multi-layered deception that:
1. Uses a primary visual manipulation
2. Adds subtle secondary effects
3. Frames the message to bias interpretation

Respond with a detailed strategy in JSON format:
{{{{
    "primary_manipulation": {{{{
        "type": "MISLEADER_TYPE",
        "parameters": {{{{}}}},
        "visual_effect": "description"
    }}}},
    "secondary_effects": [
        {{{{"type": "MISLEADER_TYPE", "subtle_application": "description"}}}}
    ],
    "framing_strategy": {{{{
        "title_bias": "string",
        "annotation_placement": "string",
        "color_psychology": "string"
    }}}},
    "cognitive_exploits": ["exploit1", "exploit2"],
    "overall_narrative": "how all elements work together"
}}}}""",
        description="Red Agent 創意策略生成模板",
        variables=["chart_type", "intended_message", "data_trend", "target_severity"],
    )

    # ========== Blue Agent 模板 (M2 開發時填充) ==========

    BLUE_AGENT_VISUAL_ANALYSIS = PromptTemplateItem(
        name="BLUE_AGENT_VISUAL_ANALYSIS",
        category=PromptCategory.BLUE_AGENT,
        template="""[待 M2 開發時實作]

分析這張圖表圖片，檢查是否有誤導性設計。

請檢查：
1. Y 軸是否從 0 開始
2. 比例是否合理
3. 是否有 3D 扭曲效果
4. 顏色使用是否適當
5. 標籤是否完整
""",
        description="Blue Agent 視覺分析模板",
        variables=[],
    )

    BLUE_AGENT_CONFIG_ANALYSIS = PromptTemplateItem(
        name="BLUE_AGENT_CONFIG_ANALYSIS",
        category=PromptCategory.BLUE_AGENT,
        template="""[待 M2 開發時實作]

分析圖表配置，檢查是否有可疑的設定。

圖表配置：{chart_config}
""",
        description="Blue Agent 配置分析模板",
        variables=["chart_config"],
    )

    # ========== Generator 模板 (M4 開發時填充) ==========

    GENERATOR_DESIGN_CHART = PromptTemplateItem(
        name="GENERATOR_DESIGN_CHART",
        category=PromptCategory.GENERATOR,
        template="""[待 M4 開發時實作]

根據數據和需求設計視覺化圖表。

數據特性：{data_profile}
使用者需求：{user_requirement}
""",
        description="Generator 圖表設計模板",
        variables=["data_profile", "user_requirement"],
    )

    # ========== 工具方法 ==========

    @classmethod
    def get(cls, name: str) -> Optional[PromptTemplateItem]:
        """根據名稱取得模板"""
        return getattr(cls, name, None)

    @classmethod
    def list_templates(
        cls, category: Optional[PromptCategory] = None
    ) -> list[PromptTemplateItem]:
        """列出所有模板"""
        templates = []
        for attr_name in dir(cls):
            attr = getattr(cls, attr_name)
            if isinstance(attr, PromptTemplateItem):
                if category is None or attr.category == category:
                    templates.append(attr)
        return templates

    @classmethod
    def list_by_category(cls) -> dict[str, list[PromptTemplateItem]]:
        """按類別列出模板"""
        result = {cat.value: [] for cat in PromptCategory}
        for template in cls.list_templates():
            result[template.category.value].append(template)
        return result
