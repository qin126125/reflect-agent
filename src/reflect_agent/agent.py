"""ReAct 主循环。

来源：`agent-learning/stage1/09_agent_with_registry.py`。逻辑一字不改，只做三处工程化改动：
  1. `print` 换成可选的回调 `on_event`，让 CLI 决定怎么显示、让轨迹决定怎么落盘；
  2. `finally: self.last_messages = messages` 原样保留 —— run 有三个出口，
     只写一处赋值必然漏（12-04 的教训）；
  3. 增加 `stop_reason` 记录出口类型，"没报错"与"任务成功"必须分开判定。

`_run_tool_call` 的六类异常兜底与文案保持原样。铁律照旧：这个函数不向外抛异常。
"""

from __future__ import annotations

import json
from typing import Callable

from openai import OpenAI

from .config import MODEL


class Agent:
    def __init__(
        self,
        system: str,
        registry,
        model: str = MODEL,
        max_steps: int = 8,
        client=None,
        on_event: Callable[[str, dict], None] | None = None,
    ):
        self.system = system
        self.registry = registry
        self.tools = registry.schemas()
        self.model = model
        self.max_steps = max_steps
        self.client = client if client is not None else OpenAI()
        self.on_event = on_event

        self.last_messages: list = []
        self.stop_reason: str = "not_started"
        self.total_tokens: int = 0

    def _emit(self, kind: str, payload: dict) -> None:
        if self.on_event is not None:
            self.on_event(kind, payload)

    def run(self, task: str) -> str:
        """跑一个任务，返回最终回答。"""
        messages = [
            {"role": "system", "content": self.system},
            {"role": "user", "content": task},
        ]
        total_tokens = 0
        i = 0
        self.stop_reason = "unknown"
        try:
            while True:
                i += 1
                if i > self.max_steps:
                    self.stop_reason = "max_steps"
                    self._emit("max_steps", {"max_steps": self.max_steps})
                    return "错误：达到最大步数限制"
                self._emit("step_start", {"step": i, "messages": messages})
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    tools=self.tools,
                    tool_choice="auto",
                )
                total_tokens += response.usage.prompt_tokens + response.usage.completion_tokens
                msg = response.choices[0].message

                self._emit("model_call", {
                    "step": i,
                    "content": msg.content,
                    "tool_calls": [
                        {"id": tc.id, "name": tc.function.name, "arguments_raw": tc.function.arguments}
                        for tc in (msg.tool_calls or [])
                    ],
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                })

                messages.append({
                    "role": "assistant", "content": msg.content, "tool_calls": msg.tool_calls
                })
                if msg.tool_calls is None:
                    self.stop_reason = "answered"
                    self._emit("answered", {"answer": msg.content, "steps": i, "total_tokens": total_tokens})
                    return msg.content

                for tc in msg.tool_calls:
                    call_id, content = self._run_tool_call(tc)
                    messages.append({"role": "tool", "content": content, "tool_call_id": call_id})
        except Exception as e:  # 模型 API 层异常（超时/4xx/5xx/响应结构不对）
            self.stop_reason = "error"
            self._emit("agent_error", {"error_type": type(e).__name__, "error": str(e)})
            raise
        finally:
            self.last_messages = messages
            self.total_tokens = total_tokens

    def _run_tool_call(self, tc) -> tuple[str, str]:
        """执行一个 tool_call，返回 (tool_call_id, 要回给模型的内容)。"""
        try:
            args = json.loads(tc.function.arguments)
        except json.JSONDecodeError as e:
            result = f"错误：参数 JSON 解析错误。{tc.function.arguments}，错误 {e}"
            self._emit("tool_call", {"name": tc.function.name, "ok": False,
                                     "error_type": "bad_json", "result": result,
                                     "arguments_raw": tc.function.arguments})
            return tc.id, result

        try:
            result = self.registry.dispatch(tc.function.name, **args)
        except KeyError as e:  # 工具不存在，dispatch 已经带了可用清单
            result = f"错误：{e}。请改用其中之一。"
            self._emit("tool_call", {"name": tc.function.name, "ok": False,
                                     "error_type": "unknown_tool", "result": result,
                                     "arguments_parsed": args})
            return tc.id, result
        except TypeError as e:  # 参数类型/数量不对
            result = f"错误：{e}。参数与工具说明不一致，请按说明书传参。"
            self._emit("tool_call", {"name": tc.function.name, "ok": False,
                                     "error_type": "bad_params", "result": result,
                                     "arguments_parsed": args})
            return tc.id, result
        except Exception as e:  # 工具内部抛的
            result = f"错误：{e}。"
            self._emit("tool_call", {"name": tc.function.name, "ok": False,
                                     "error_type": "tool_error", "result": result,
                                     "arguments_parsed": args})
            return tc.id, result

        self._emit("tool_call", {"name": tc.function.name, "ok": True,
                                 "result": result, "arguments_parsed": args})
        return tc.id, result
