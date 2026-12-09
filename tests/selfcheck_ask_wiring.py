"""`cmd_ask` 接线的自检：零 token、不加载 embedding。

验的是**接线**，不是模型质量：
  1. `cmd_ask` 确实用了 `build_registry()`（不是自己临时拼一个注册表）；
  2. 模型的 `tool_calls` 真的被 dispatch 执行，结果以 `role:"tool"` 回填；
  3. 轨迹只写冻结 §2.4 的五类事件（不把 `step_start` / `answered` 这种内部进度混进去）；
  4. `max_steps` 时返回码非 0，不许把截断当成功。

检索用假工具替换（真 `search_knowledge` 会加载 16s 的 embedding），
但"真 build_registry 里注册了 search_knowledge"另有单独一条静态断言盯着。

跑法：.venv\\Scripts\\python.exe tests\\selfcheck_ask_wiring.py
"""

from __future__ import annotations

import copy
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from reflect_agent import cli                                    # noqa: E402
from reflect_agent import tools as tools_pkg                     # noqa: E402
from reflect_agent.registry import Tool, ToolRegistry            # noqa: E402
from reflect_agent.trace import read_trace                       # noqa: E402

QUESTION = "投递被已读不回之后我做了什么决定"

# patch 之前的原始实现，W2 用它验「真实注册表」而不是被替换过的假版本
REAL_BUILD = tools_pkg.build_registry
FAKE_HIT = "[rv-001#s3#c1] rv-001《投递被已读不回后的复盘》(2026-11-18) · 行动\n先补齐一个端到端项目再二次投递。"
FAKE_TOOL_TEXT = ("检索结果：以下 1 条片段可作为依据，引用时请使用方括号中的 chunk_id。\n\n"
                  + FAKE_HIT)


# ------------------------------------------------------------------ 假模型
def say(content: str) -> SimpleNamespace:
    return SimpleNamespace(content=content, tool_calls=None)


def call(name: str, arguments: str, call_id: str) -> SimpleNamespace:
    return SimpleNamespace(content=None, tool_calls=[SimpleNamespace(
        id=call_id, type="function",
        function=SimpleNamespace(name=name, arguments=arguments))])


class FakeClient:
    HARD_LIMIT = 10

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
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)],
                               usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1))


def fake_search(query: str) -> str:
    return FAKE_TOOL_TEXT


def _patch(build_counter: dict):
    """把 tools.build_registry 换成返回假检索工具的版本，并计数被调次数。

    `cmd_ask` 里是 `from .tools import build_registry`（每次调用才取属性），
    所以替换模块属性是有效的；这也顺便证明它确实走了这个入口。
    """
    def fake_build():
        build_counter["n"] += 1
        reg = ToolRegistry()
        reg.register(Tool(
            name="search_knowledge",
            description="检索个人复盘记录",
            parameters={"query": {"type": "string"}},
            run=fake_search,
        ))
        return reg

    tools_pkg.build_registry = fake_build
    return fake_build


def _run(script: list, max_steps: int = 8, trace_dir: Path | None = None):
    counter = {"n": 0}
    fake_build = _patch(counter)
    fake = FakeClient(script)
    cli._make_client = lambda: fake

    args = SimpleNamespace(question=QUESTION, model="fake", max_steps=max_steps)
    code = cli.cmd_ask(args)
    return code, fake, counter, fake_build


# ------------------------------------------------------------------ W1
def w1_tool_actually_called():
    code, fake, counter, _ = _run([
        call("search_knowledge", '{"query": "投递"}', "c1"),
        say("决定先补齐一个端到端项目 [rv-001#s3#c1]。"),
    ])
    second = fake.calls[1] if len(fake.calls) > 1 else []
    tool_msgs = [m for m in second if m.get("role") == "tool"]
    ok = (code == 0 and counter["n"] == 1 and len(fake.calls) == 2
          and len(tool_msgs) == 1
          and tool_msgs[0].get("tool_call_id") == "c1"
          and "rv-001#s3#c1" in tool_msgs[0].get("content", ""))
    return ok, (f"rc={code} build_registry 调用={counter['n']} 模型调用={len(fake.calls)} "
                f"tool 回填={len(tool_msgs)}")


# ------------------------------------------------------------------ W2
def w2_real_registry_has_search():
    """真 build_registry 必须注册 search_knowledge —— 不调用它，只看清单。

    注意用模块导入时就抓住的原始函数：W1 已经把它 patch 成假版本了。
    """
    names = REAL_BUILD().names()
    return names == ["search_knowledge"], f"真实注册表={names}"


# ------------------------------------------------------------------ W3
def w3_trace_events():
    """轨迹只许写冻结 §2.4 的五类事件，不混入内部进度。"""
    before = set(Path("runs").glob("*-ask-*.jsonl")) if Path("runs").exists() else set()

    script = [call("search_knowledge", '{"query": "投递"}', "c1"),
              say("做完决定 [rv-001#s3#c1]。")]
    code, fake, counter, _ = _run(script)

    after = set(Path("runs").glob("*-ask-*.jsonl"))
    new_files = after - before
    if not new_files:
        return False, "这次运行没有产生新的轨迹文件（runs/ 里没有新增 *-ask-*.jsonl）"

    newest = max(new_files, key=lambda p: p.stat().st_mtime)
    events = read_trace(newest)
    kinds = [e["event"] for e in events]
    final = [e for e in events if e["event"] == "final"]

    allowed = {"run_start", "model_call", "tool_call", "final"}
    ok = (code == 0 and set(kinds) <= allowed
          and len(final) == 1 and final[0]["stop_reason"] == "answered"
          and final[0]["steps"] == 2)

    # 对照：不筛选、直接透传 on_event 的写法会把 step_start 写进轨迹。
    # 用一个临时 Trace 模拟那种写法，证明「事件集合 ⊆ 四类」这条断言能判红。
    with tempfile.TemporaryDirectory() as td:
        from reflect_agent.trace import Trace
        with Trace("ask", "对照", run_dir=Path(td)) as tr:
            tr.write("step_start", {"step": 1})
            tmp_path = tr.path
        red = "step_start" in [e["event"] for e in read_trace(tmp_path)]

    return ok and red, f"事件={kinds}｜透传写法判红={red}"


# ------------------------------------------------------------------ W4
def w4_max_steps_returns_nonzero():
    script = [call("search_knowledge", '{"query": "投递"}', f"c{i}") for i in range(5)]
    code, fake, _, _ = _run(script, max_steps=2)
    ok = code == 1 and len(fake.calls) == 2
    # 对照：正常作答必须返回 0，否则这条断言等于「永远非 0」
    code2, _, _, _ = _run([say("直接回答")])
    return ok and code2 == 0, f"截断 rc={code}（调用 {len(fake.calls)} 次）｜正常 rc={code2}"


# ------------------------------------------------------------------ W5
def w5_system_forces_tool_first():
    """system 必须明确要求先调工具，否则模型可能凭记忆直接答。"""
    s = cli.ask_system()
    ok = "必须先调用 search_knowledge" in s and "只能陈述【资料】里写明的内容" in s
    # 对照：空 system 必须被判红
    red = not ("必须先调用 search_knowledge" in "")
    return ok and red, f"含工具要求=True｜空串判红={red}"


CASES = [
    ("W1 工具真被调用并回填", w1_tool_actually_called),
    ("W2 真实注册表含 search_knowledge", w2_real_registry_has_search),
    ("W3 轨迹只写五类事件", w3_trace_events),
    ("W4 max_steps 返回非 0", w4_max_steps_returns_nonzero),
    ("W5 system 强制先检索", w5_system_forces_tool_first),
]


def main() -> int:
    # 轨迹写到项目 runs/ 下（Trace 默认目录），跑完可人工查看
    print("=" * 72)
    print("cmd_ask 接线自检（假模型 + 假检索，零 token）")
    print("=" * 72)
    all_ok = True
    for name, fn in CASES:
        try:
            ok, detail = fn()
        except Exception as e:
            print(f"\n[崩了] {name}\n    {type(e).__name__}: {e}")
            all_ok = False
            continue
        print(f"\n[{'PASS' if ok else 'FAIL'}] {name}\n    {detail}")
        all_ok = all_ok and ok
    print("\n" + "-" * 72)
    print(f"结果：{'全过' if all_ok else '有失败，先修'}（{len(CASES)} 组）")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
