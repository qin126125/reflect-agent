"""LangGraph 1.x API 探针：确认教材（0.2 时代）写法在本机是否还成立。

教材 §6.5 的代码是按 langgraph 0.2 写的，本机装的是 1.2.25。
"教材结论一律本地复验"——这里逐条验证 6 个用法，不靠记忆。

跑法：
    .venv\\Scripts\\python.exe tests\\probe_langgraph_api.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated, TypedDict

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def _hr(title: str) -> None:
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


# ---------------------------------------------------------------- 1. 导入
_hr("1. 基础导入：StateGraph / START / END")
from langgraph.graph import END, START, StateGraph  # noqa: E402

print("  ok:", StateGraph, "| START=", START, "| END=", END)


# ------------------------------------------------------- 2. checkpointer
_hr("2. 持久化：InMemorySaver 是否还在")
try:
    from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402

    print("  ok: InMemorySaver 仍可用")
except ImportError as e:  # noqa: F841
    print("  不可用，改用 MemorySaver")
    from langgraph.checkpoint.memory import MemorySaver as InMemorySaver  # noqa: E402,F811

    print("  ok: MemorySaver 可用")


# ------------------------------------------------- 3. State + reducer
_hr("3. 状态定义：TypedDict + Annotated reducer")


class S(TypedDict, total=False):
    log: Annotated[list[str], lambda a, b: a + b]   # 累加语义
    count: int                                       # 覆盖语义
    verdict: str


print("  ok: 定义成功（log 用 lambda 做累加，count 默认覆盖）")


# ---------------------------------------------------- 4. 节点与条件边
_hr("4. 节点 + 条件边 + 循环（这是链路 A 要用的核心）")


def node_a(state: S) -> dict:
    return {"log": [f"a@{state.get('count', 0)}"], "count": state.get("count", 0) + 1}


def node_b(state: S) -> dict:
    return {"log": ["b"], "verdict": "pass" if state["count"] >= 2 else "retry"}


def route(state: S) -> str:
    return "loop" if state["verdict"] == "retry" else "done"


g = StateGraph(S)
g.add_node("a", node_a)
g.add_node("b", node_b)
g.add_edge(START, "a")
g.add_edge("a", "b")
g.add_conditional_edges("b", route, {"loop": "a", "done": END})
app = g.compile()

out = app.invoke({"log": [], "count": 0}, {"recursion_limit": 10})
print("  ok: 条件边循环跑通 →", out)
assert out["count"] == 2, "条件边循环次数不对"
assert out["verdict"] == "pass"


# ------------------------------------------------------------ 5. stream
_hr("5. stream：事件格式（轨迹落盘要用）")
modes = []
for chunk in app.stream({"log": [], "count": 0}, {"recursion_limit": 10}):
    modes.append(chunk)
print("  stream 默认（updates）每个 chunk 的形状：")
for c in modes:
    print("   ", type(c).__name__, list(c.keys()) if isinstance(c, dict) else c)

print("\n  stream_mode='values' 的样子：")
for v in app.stream({"log": [], "count": 0}, {"recursion_limit": 10}, stream_mode="values"):
    print("   ", v)


# -------------------------------------------------- 6. recursion_limit
_hr("6. 死循环保护：recursion_limit 超限报什么")
g2 = StateGraph(S)
g2.add_node("spin", lambda s: {"count": s.get("count", 0) + 1})
g2.add_edge(START, "spin")
g2.add_edge("spin", "spin")
app2 = g2.compile()
try:
    app2.invoke({"log": [], "count": 0}, {"recursion_limit": 5})
    print("  没报错 —— 说明没有硬止损，需要自己兜")
except Exception as e:
    print(f"  抛出 {type(e).__name__}: {str(e)[:120]}")
    print("  → 这是 LangGraph 自带的步数硬止损，可替代手写 max_steps")


# ------------------------------------------------ 7. interrupt (HITL)
_hr("7. 人机协作：interrupt + Command(resume) —— 链路 C 的确认环节要用")
from langgraph.types import Command, interrupt  # noqa: E402


class W(TypedDict, total=False):
    action_id: str
    approved: bool


def ask_human(state: W) -> dict:
    ans = interrupt({"question": f"确认更新 {state['action_id']}?"})
    return {"approved": bool(ans)}


g3 = StateGraph(W)
g3.add_node("ask", ask_human)
g3.add_edge(START, "ask")
g3.add_edge("ask", END)
app3 = g3.compile(checkpointer=InMemorySaver())
cfg = {"configurable": {"thread_id": "t1"}}

r1 = app3.invoke({"action_id": "act-003"}, cfg)
print("  第一次 invoke（未确认）返回：", r1)
print("  interrupt 已挂起，图停在 ask 节点")

r2 = app3.invoke(Command(resume=True), cfg)
print("  传入 Command(resume=True) 后：", r2)
assert r2["approved"] is True

r3 = app3.invoke({"action_id": "act-004"}, cfg)
print("  同 thread 再 invoke 新输入：", r3)

print("\n全部探针通过。")
