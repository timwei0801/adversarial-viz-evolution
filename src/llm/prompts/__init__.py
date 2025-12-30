"""Prompt 模板模組

管理各種 Agent 使用的 prompt 模板。
模板會在開發各 Agent 時逐步填充。
"""

from .templates import PromptTemplate

__all__ = ["PromptTemplate"]
