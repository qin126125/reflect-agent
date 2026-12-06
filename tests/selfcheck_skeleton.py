"""骨架自检：证明迁移没把已验收的代码搬坏。

为什么今天要写这个？因为 `Tool / ToolRegistry / Agent` 是从
`agent-learning/stage1/09_agent_with_registry.py` 搬过来的，那里的 T1~T7 是 12-05 验收过的。
搬家那天最容易出的事就是"文件都在、逻辑悄悄改了"。

这里不复刻全部七条，只挑**迁移会碰到**的四条，加三条今天新增组件的：
  S1 一轮收敛        —— messages 生命周期没被改坏
  S2 两轮 + 工具回填  —— tool 消息回填顺序没被改坏
  S3 max_steps 止损   —— 计数器没被改坏
  S4 一轮多工具       —— 12-04 那个 400 的真凶，回归
  S5 轨迹落盘         —— Trace 写得出、读得回、事件类型对
  S6 stop_reason 区分 —— "没报错"≠"成功"，四个出口要能分开
  S7 store 校验拒绝坏数据 —— 坏 ID / 非法状态 / 坏 JSON 必须当场报错

跑法（reflect-agent 目录下）：
    .venv\\Scripts\\python.exe tests\\selfcheck_skeleton.py
"""

from __future__ import annotations

import copy
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from reflect_agent.agent import Agent                      # noqa: E402
from reflect_agent.registry import Tool, ToolRegistry      # noqa: E402
from reflect_agent.store import actions_store              # noqa: E402
from reflect_agent.trace import Trace, read_trace          # noqa: E402

SYSTEM = "你是测试用助手。"


# ---------------------------------------------------------------- 假模型
def say(content: str) -> SimpleNamespace:
    return SimpleNamespace(content=content, tool_calls=None)


def call(name: str, arguments: str, call_id: str) -> SimpleNamespace:
    return SimpleNamespace(
        content=None,
        tool_calls=[SimpleNamespace(
            id=call_id, type="function",
            function=SimpleNamespace(name=name, arguments=arguments),
        )],
    )


def multi_call(*specs) -> SimpleNamespace:
    return SimpleNamespace(
        content=None,
        tool_calls=[
            SimpleNamespace(id=cid, type="function",
                            function=SimpleNamespace(name=name, arguments=arguments))
            for name, arguments, cid in specs
        ],
    )


class FakeClient:
    HARD_LIMIT = 20

    def __init__(self, script: list):
        self.script = list(script)
        self.calls: list[list] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(copy.deepcopy(kwargs["messages"]))
        if len(self.calls) > self.HARD_LIMIT:
            raise RuntimeError(f"假模型被调了 {len(self.calls)} 次 —— 主循环没有止损")
        if not self.script:
            raise RuntimeError("script 用完了：模型调用次数超出预期")
        msg = self.script.pop(0)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=msg)],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
        )


# ------------------------------------------------------------ 假工具
def echo_weather(city: str) -> str:
    return {"北京": "晴 8°C", "上海": "小雨 14°C"}.get(city, f"没有 {city} 的数据")


def build_registry() -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(Tool(
        name="get_weather",
        description="查询城市天气",
        parameters={"city": {"type": "string", "description": "城市名"}},
        run=echo_weather,
    ))
    return reg


def make_agent(client, max_steps: int = 8, on_event=None) -> Agent:
    return Agent(system=SYSTEM, registry=build_registry(), model="fake",
                 max_steps=max_steps, client=client, on_event=on_event)


def roles(messages) -> list[str]:
    return [m["role"] for m in messages]


# ---------------------------------------------------------------- 用例
def s1_single_turn():
    fake = FakeClient([say("直接回答")])
    answer = make_agent(fake).run("随便问")
    ok = (answer == "直接回答" and len(fake.calls) == 1
          and roles(fake.calls[0]) == ["system", "user"])
    return ok, f"answer={answer!r} 调用={len(fake.calls)} roles={roles(fake.calls[0])}"


def s2_two_turn():
    fake = FakeClient([call("get_weather", '{"city": "北京"}', "c1"), say("北京晴")])
    answer = make_agent(fake).run("北京天气")
    second = fake.calls[1] if len(fake.calls) > 1 else []
    ok = (answer == "北京晴" and len(fake.calls) == 2
          and roles(second) == ["system", "user", "assistant", "tool"]
          and second[-1].get("tool_call_id") == "c1"
          and "8°C" in second[-1].get("content", ""))
    return ok, f"answer={answer!r} roles={roles(second)}"


def s3_max_steps():
    fake = FakeClient([call("get_weather", '{"city": "北京"}', f"c{i}") for i in range(10)])
    agent = make_agent(fake, max_steps=2)
    answer = agent.run("死循环")
    ok = (isinstance(answer, str) and bool(answer.strip())
          and len(fake.calls) == 2 and agent.stop_reason == "max_steps")
    return ok, f"answer={answer!r} 调用={len(fake.calls)} stop_reason={agent.stop_reason}"


def s4_multi_tool():
    fake = FakeClient([
        multi_call(("get_weather", '{"city": "北京"}', "c1"),
                   ("get_weather", '{"city": "上海"}', "c2")),
        say("都查完了"),
    ])
    answer = make_agent(fake).run("查北京和上海")
    second = fake.calls[1] if len(fake.calls) > 1 else []
    tool_msgs = [m for m in second if m.get("role") == "tool"]
    ids = [m.get("tool_call_id") for m in tool_msgs]
    contents = " ".join(str(m.get("content", "")) for m in tool_msgs)
    ok = (answer == "都查完了" and len(tool_msgs) == 2
          and ids == ["c1", "c2"] and "8°C" in contents and "14°C" in contents)
    return ok, f"tool 消息 {len(tool_msgs)} 条 ids={ids}"


def s5_trace():
    with tempfile.TemporaryDirectory() as td:
        events_box = []
        with Trace("selfcheck", "测试任务", run_dir=Path(td)) as tr:
            tr.write("model_call", {"step": 1, "content": "hi"})
            path = tr.path
        # 让 Agent 的 on_event 也写一遍，验证回调签名兼容
        fake = FakeClient([say("done")])
        agent = make_agent(fake, on_event=lambda kind, payload: events_box.append(kind))
        agent.run("任务")
        events = read_trace(path)
        kinds = [e["event"] for e in events]
        ok = (
            path.exists()
            and kinds == ["run_start", "model_call"]
            and all("run_id" in e for e in events)
            and "answered" in events_box
        )
        return ok, f"事件={kinds} 回调收到={events_box}"


def s6_stop_reason():
    """四个出口必须能分开。这是"没报错 ≠ 成功"的唯一程序化证据。"""
    results = {}

    a = make_agent(FakeClient([say("答完了")]))
    a.run("正常")
    results["answered"] = a.stop_reason

    b = make_agent(FakeClient([call("get_weather", '{"city": "北京"}', f"c{i}") for i in range(6)]),
                   max_steps=2)
    b.run("截停")
    results["max_steps"] = b.stop_reason

    c = make_agent(FakeClient([]))          # 空 script → _create 抛 RuntimeError
    try:
        c.run("炸")
        results["error"] = f"{c.stop_reason}(未抛异常)"
    except RuntimeError:
        results["error"] = c.stop_reason

    ok = results == {"answered": "answered", "max_steps": "max_steps", "error": "error"}
    return ok, f"{results}"


def s7_store_validation():
    cases = [
        ("重复 id", {"version": 1, "actions": [
            {"id": "act-001", "content": "a", "status": "pending"},
            {"id": "act-001", "content": "b", "status": "pending"}]}),
        ("非法状态", {"version": 1, "actions": [
            {"id": "act-001", "content": "a", "status": "finished"}]}),
        ("坏 id 格式", {"version": 1, "actions": [
            {"id": "1", "content": "a", "status": "pending"}]}),
        ("空 content", {"version": 1, "actions": [
            {"id": "act-001", "content": "  ", "status": "pending"}]}),
        ("错版本", {"version": 2, "actions": []}),
    ]
    lines, failed = [], 0
    for label, payload in cases:
        try:
            actions_store.validate_actions(payload)
            failed += 1
            lines.append(f"    [FAIL] {label} → 被放行了，应该报错")
        except actions_store.StoreError as e:
            lines.append(f"    [PASS] {label} → {str(e)[:60]}")

    # 再验证：合法数据必须通过（防止校验写得太严把真数据也拦了）
    good = {"version": 1, "actions": [
        {"id": "act-001", "content": "做一件事", "status": "pending"}]}
    try:
        actions_store.validate_actions(good)
        lines.append("    [PASS] 合法数据放行")
    except actions_store.StoreError as e:
        failed += 1
        lines.append(f"    [FAIL] 合法数据被误拦 → {e}")

    return failed == 0, f"{len(cases) + 1 - failed}/{len(cases) + 1} 通过\n" + "\n".join(lines)


TESTS = [
    ("S1 一轮收敛", s1_single_turn),
    ("S2 两轮 + 工具回填", s2_two_turn),
    ("S3 max_steps 止损", s3_max_steps),
    ("S4 一轮多工具（12-04 的 400）", s4_multi_tool),
    ("S5 轨迹落盘与回调", s5_trace),
    ("S6 stop_reason 四出口区分", s6_stop_reason),
    ("S7 store schema 校验", s7_store_validation),
]


def main() -> int:
    print("=" * 70)
    print("ReflectAgent 骨架自检（全部用假模型，零 token）")
    print("=" * 70)
    all_ok = True
    for name, fn in TESTS:
        try:
            ok, detail = fn()
        except Exception as e:
            print(f"\n[崩了] {name}\n    {type(e).__name__}: {e}")
            all_ok = False
            continue
        print(f"\n[{'PASS' if ok else 'FAIL'}] {name}")
        print(f"    {detail}")
        all_ok = all_ok and ok
    print("\n" + "-" * 70)
    print(f"结果：{'全过' if all_ok else '有失败，先修'}（{len(TESTS)} 组）")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
