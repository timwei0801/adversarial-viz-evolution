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

    # ========== Red Agent 模板 (M1 開發時填充) ==========

    RED_AGENT_ANALYZE_ATTACK_SURFACE = PromptTemplateItem(
        name="RED_AGENT_ANALYZE_ATTACK_SURFACE",
        category=PromptCategory.RED_AGENT,
        template="""[待 M1 開發時實作]

分析圖表的攻擊面，找出可以操縱的視覺元素。

圖表類型：{chart_type}
數據摘要：{data_summary}
當前配置：{current_config}
""",
        description="Red Agent 攻擊面分析模板",
        variables=["chart_type", "data_summary", "current_config"],
    )

    RED_AGENT_SELECT_STRATEGY = PromptTemplateItem(
        name="RED_AGENT_SELECT_STRATEGY",
        category=PromptCategory.RED_AGENT,
        template="""[待 M1 開發時實作]

根據攻擊面分析，選擇最有效的誤導策略。

可用策略：{available_strategies}
攻擊面分析：{attack_surface}
目標嚴重度：{target_severity}
""",
        description="Red Agent 策略選擇模板",
        variables=["available_strategies", "attack_surface", "target_severity"],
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
