"""工具注册表。

来源：`agent-learning/stage1/09_agent_with_registry.py`，逻辑与错误文案原样迁入。
迁移纪律：这是 12-05 已通过 T1~T7 七组自检的代码，**不改逻辑**。
唯一改动是去掉了示例工具（get_weather / read_file），工具在 `tools/` 里按链路注册。
"""

from __future__ import annotations

import inspect
from typing import Callable


class Tool:
    def __init__(self, name: str, description: str, parameters: dict, run: Callable):
        self.name = name
        self.description = description
        self.run = run
        self.parameters = parameters

    def schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": self.parameters,
                    "required": list(self.parameters),
                },
            },
        }


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"工具名 {tool.name} 已经注册过了")
        sig = inspect.signature(tool.run)
        real = {p for p, v in sig.parameters.items() if v.default is inspect.Parameter.empty}
        if real != set(tool.parameters.keys()):
            raise ValueError(f"工具参数不匹配：{tool.name} 需要 {real} 但 {tool.parameters}")
        self._tools[tool.name] = tool

    def schemas(self) -> list:
        return [tool.schema() for tool in self._tools.values()]

    def names(self) -> list[str]:
        return list(self._tools)

    def dispatch(self, name: str, **args) -> str:
        if name not in self._tools:
            raise KeyError(f"工具名不存在：{name}. 可用工具：{list(self._tools)}")
        return str(self._tools[name].run(**args))
