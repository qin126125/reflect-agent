"""工具层：模型可见的入口。

`build_registry()` 是**唯一**注册入口。散在 CLI、测试、评测脚本里各注册一遍，
清单就会分叉——某处漏注册一个工具，模型调不到，但没人会发现。

当前只注册 `search_knowledge` 一个（2026-12-09）。
`list_actions` / `propose_action_update` 属链路 C，未实现，**不要先注册空壳**：
注册了但函数返回「未实现」，模型会把它当可用工具反复调用。
"""

from __future__ import annotations

from ..registry import Tool, ToolRegistry
from .search_knowledge import search_knowledge

__all__ = ["build_registry", "search_knowledge", "TOOL_NAMES"]

TOOL_NAMES = ("search_knowledge",)


def build_registry() -> ToolRegistry:
    """装好工具返回注册表。新增工具只在这里加一处 register。"""
    reg = ToolRegistry()
    reg.register(Tool(
        name="search_knowledge",
        description=(
            "检索个人复盘记录。返回可作为回答依据的片段及其 chunk_id。"
            "回答任何涉及历史经历的问题前都必须先调用它。"
        ),
        parameters={
            "query": {
                "type": "string",
                "description": "自然语言问题原文，中文句子即可",
            },
        },
        run=search_knowledge,
    ))
    return reg
