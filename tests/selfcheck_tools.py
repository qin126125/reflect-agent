"""工具层自检：`search_knowledge` 的边界。零 token，默认不加载 embedding。

每条断言都配一个**负向对照**（错误的实现必须被判红）。只验「正常情况能跑通」
的话，`return ""` 的空函数也能全绿。

默认 4 组不碰网络、不加载模型；加 `--with-embedding` 才跑第 5 组真实检索（约 16s）。

跑法：.venv\\Scripts\\python.exe tests\\selfcheck_tools.py [--with-embedding]
"""

from __future__ import annotations

import inspect
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from reflect_agent.tools import build_registry                       # noqa: E402
from reflect_agent.tools.search_knowledge import search_knowledge   # noqa: E402

# 期望值手写，不从 tools.TOOL_NAMES 读 —— 拿常量比等于自己验自己。
EXPECTED_NAMES = ["search_knowledge"]


def _is_explicit_error(s) -> bool:
    return isinstance(s, str) and s.startswith("错误：") and "不能为空" in s


# ------------------------------------------------------------------ T1
def t1_registered():
    reg = build_registry()
    names = reg.names()
    schemas = reg.schemas()
    ok = (names == EXPECTED_NAMES and len(schemas) == 1
          and schemas[0]["function"]["name"] == "search_knowledge")
    # 对照：空注册表必须被判红
    from reflect_agent.registry import ToolRegistry
    red = ToolRegistry().names() != EXPECTED_NAMES
    return ok and red, f"names={names}｜空表判红={red}"


# ------------------------------------------------------------------ T2
def t2_schema_matches_signature():
    """契约两侧直接比对，不经过模型。"""
    schema = build_registry().schemas()[0]["function"]
    props = set(schema["parameters"]["properties"])
    sig = set(inspect.signature(search_knowledge).parameters)
    required = list(schema["parameters"]["required"])

    # 对照：参数改名后注册必须抛 ValueError
    def renamed(q: str) -> str:
        return q

    from reflect_agent.registry import Tool, ToolRegistry
    try:
        ToolRegistry().register(Tool("x", "d", {"query": {"type": "string"}}, renamed))
        red = False
    except ValueError:
        red = True

    ok = props == sig == {"query"} and required == ["query"] and red
    return ok, f"properties={sorted(props)} 签名={sorted(sig)}｜改名抛错={red}"


# ------------------------------------------------------------------ T3
def t3_empty_query():
    got = search_knowledge("")
    blank = search_knowledge("   ")
    # 对照：三种坏实现（空串 / 纯空白 / 「没找到」）都必须判红
    controls = [_is_explicit_error(""), _is_explicit_error("   "),
                _is_explicit_error("没有找到相关内容")]
    return (_is_explicit_error(got) and _is_explicit_error(blank)
            and not any(controls)), f"got={got[:30]!r}｜坏实现判红={[not c for c in controls]}"


# ------------------------------------------------------------------ T4
def t4_rejects_non_string():
    """形状不对就明确说，不做隐式 str()。"""
    got = search_knowledge({"q": "投递"})
    # 断言要盯中文文案：错误串里写的是「必须是字符串」，不含英文 str
    # （第一版查 "str" 子串，把自己的正确实现判成了红）
    ok = got.startswith("错误：") and "必须是字符串" in got and "dict" in got
    # 对照：把非字符串静默 str() 掉，会变成一次「查了 dict 的字符串形式」，
    # 结果为空但绝不报错 —— 那种实现这里必须判红
    silent = isinstance(got, str) and not got.startswith("错误：")
    return ok and not silent, f"got={got[:40]!r}"


# ------------------------------------------------------------------ T5
def t5_no_path_param():
    """只读白名单目录：检索函数不许有路径参数，模型无从指定目录。"""
    params = set(inspect.signature(search_knowledge).parameters)

    def sneaky(query: str, path: str = "") -> str:
        return query

    red = set(inspect.signature(sneaky).parameters) != {"query"}
    return params == {"query"} and red, f"参数={sorted(params)}｜加 path 后判红={red}"


# ------------------------------------------------------------------ T6
def t6_real_search():
    t0 = time.time()
    out = search_knowledge("投递被已读不回之后我做了什么决定")
    cost = time.time() - t0
    has_id = "rv-001" in out
    has_hint = "chunk_id" in out
    ok = has_id and has_hint and not out.startswith("错误：")
    # 对照：拿一个语料完全没有的问题去查，必须出现「不可用/没有」类判据说明
    miss = search_knowledge("今天天气怎么样")
    red = ("判定不可用" in miss) or ("没有一条通过可用性判据" in miss)
    return ok and red, (f"命中 rv-001={has_id} 耗时={cost:.1f}s｜"
                        f"无关问题被拒={red}")


CASES = [
    ("T1 已注册且清单恰好 1 个", t1_registered),
    ("T2 schema 与签名一致", t2_schema_matches_signature),
    ("T3 空 query 显式报错", t3_empty_query),
    ("T4 非字符串显式报错", t4_rejects_non_string),
    ("T5 检索无路径参数", t5_no_path_param),
]


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    cases = list(CASES)
    if "--with-embedding" in argv:
        cases.append(("T6 真实检索有命中", t6_real_search))

    print("=" * 72)
    print("工具层自检（search_knowledge；每条断言配负向对照）")
    print("=" * 72)
    all_ok = True
    for name, fn in cases:
        try:
            ok, detail = fn()
        except Exception as e:
            print(f"\n[崩了] {name}\n    {type(e).__name__}: {e}")
            all_ok = False
            continue
        print(f"\n[{'PASS' if ok else 'FAIL'}] {name}\n    {detail}")
        all_ok = all_ok and ok
    print("\n" + "-" * 72)
    print(f"结果：{'全过' if all_ok else '有失败，先修'}（{len(cases)} 组）")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
