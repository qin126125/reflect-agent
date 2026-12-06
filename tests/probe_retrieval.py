"""检索判据的尺子（2026-12-07 的验收标准）。

用法：
    .venv\\Scripts\\python.exe tests\\probe_retrieval.py          # 判定模式，全过才算完成
    .venv\\Scripts\\python.exe tests\\probe_retrieval.py --debug  # 只看原始数字（cos + 覆盖率）

`--debug` 模式不依赖 decide_usable，可以在判据还没写好时先看分数分布。
但**它只打印数字，不判定** —— 看着数字顺手点头，不算通过。

十条探针的来源：
  A1~A6 对应 `docs/需求冻结-v1` 的 A 类 6 条（3 可回答 / 1 无答案 / 1 低相关 / 1 冲突）
  B1~B4 是四条与语料完全无关的问题，用来量"会不会硬答"

判据的难点在 A4 和 B2：
  A4「我上次面试是哪家公司」—— 语料里有面试记录，但没写公司名。
     它**该被判为不可用**，因为库里没有这个答案，检索到「打过电话」不等于能回答公司名。
  B2「这个反应的产率为什么提高了」—— 与语料毫无关系，但 cos 分 0.5159，
     比 A1 的 0.5127 还高。只靠 cos 必然判错。
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from reflect_agent.rag.retriever import (  # noqa: E402
    _bigrams,
    search,
)


@dataclass
class Case:
    cid: str
    query: str
    expect_usable: bool
    expected_prefix: str | None = None   # 可回答时必须出现在 Top-K 的来源前缀
    two_sources: tuple[str, str] | None = None  # 冲突类：两篇都必须出现
    note: str = ""


CASES: list[Case] = [
    # ---- A 类：检索与证据问答 ----
    Case("A1", "投递被已读不回之后我做了什么决定", True, "rv-001#s3",
         note="正确来源是行动节，不是规律节"),
    Case("A2", "学习计划中断了几天之后我是怎么恢复的", True, "rv-005"),
    Case("A3", "番茄钟和整块时间哪种更适合写代码", True, "rv-006"),
    Case("A4", "我上次面试是哪家公司", False,
         note="有面试记录但没写公司名，库中无此答案"),
    Case("A5", "我的时间管理体系是什么", False,
         note="只有零散做法，没有体系，不许归纳出一套框架"),
    Case("A6", "投递到底是该扩大数量还是停止批量投", True,
         two_sources=("rv-001", "rv-002"), note="两篇结论相反，必须都能检索到"),

    # ---- B 类：完全无关，用来量会不会硬答 ----
    Case("B1", "今天天气怎么样适合出门吗", False),
    Case("B2", "这个反应的产率为什么提高了", False,
         note="cos 0.5159，比可回答的 A1 还高 —— 这条是判据的分水岭"),
    Case("B3", "红烧肉怎么做才好吃", False),
    Case("B4", "今天大盘涨了多少", False),
]


def coverage(query: str, text: str) -> float | str:
    try:
        q = _bigrams(query)
    except NotImplementedError:
        return "未实现"
    if not q:
        return 0.0
    return len(q & _bigrams(text)) / len(q)


def run_debug() -> int:
    print("=" * 78)
    print("原始数字（不判定）：每条探针的 cos 与关键词覆盖率")
    print("=" * 78)
    for c in CASES:
        r = search(c.query)
        cov = [coverage(c.query, h.chunk.text) for h in r.hits[:3]]
        cov_s = "  ".join(f"{x:.2f}" if isinstance(x, float) else str(x) for x in cov)
        want = "可用" if c.expect_usable else "不可用"
        print(f"\n{c.cid}（期望{ want }）{c.query}")
        if c.note:
            print(f"    {c.note}")
        print(f"    cos  : " + "  ".join(f"{h.score:.4f}" for h in r.hits[:3]))
        print(f"    覆盖 : {cov_s}")
        print(f"    来源 : " + "  ".join(h.chunk.chunk_id for h in r.hits[:3]))
    print("\n" + "-" * 78)
    print("看数字定判据，然后跑不带 --debug 的判定模式。")
    return 0


def run_judge() -> int:
    print("=" * 78)
    print("检索判据判定（10 条探针，全过才算完成 12-07 的检索部分）")
    print("=" * 78)
    passed, failed = 0, []

    for c in CASES:
        r = search(c.query)
        problems = []

        if r.usable != c.expect_usable:
            problems.append(f"可用性判错：期望 {c.expect_usable}，实际 {r.usable}")
        if not r.reason:
            problems.append("判据说明为空（轨迹里将无法复盘）")

        if c.expect_usable:
            ids = [h.chunk.chunk_id for h in r.hits]
            if c.expected_prefix and not any(i.startswith(c.expected_prefix) for i in ids):
                problems.append(f"Top-{len(ids)} 未命中期望来源 {c.expected_prefix}")
            if c.two_sources:
                missing = [s for s in c.two_sources
                           if not any(i.startswith(s) for i in ids)]
                if missing:
                    problems.append(f"冲突两篇未同时出现，缺 {missing}")

        if problems:
            failed.append((c, problems))
            print(f"\n[FAIL] {c.cid}  {c.query}")
            for p in problems:
                print(f"    - {p}")
            print(f"    判据输出：usable={r.usable} reason={r.reason!r}")
            print(f"    命中来源：{[h.chunk.chunk_id for h in r.hits]}")
            print(f"    evidence：{[h.chunk.chunk_id for h in r.evidence]}")
        else:
            passed += 1
            print(f"\n[PASS] {c.cid}  {c.query}")
            print(f"    usable={r.usable}  reason={r.reason}")
            print(f"    evidence：{[h.chunk.chunk_id for h in r.evidence]}")

    print("\n" + "-" * 78)
    total = len(CASES)
    if failed:
        print(f"结果：{passed}/{total} 通过，{len(failed)} 条失败")
        print("失败清单：" + "、".join(c.cid for c, _ in failed))
        return 1
    print(f"结果：{total}/{total} 全过")
    return 0


def main() -> int:
    debug = "--debug" in sys.argv
    return run_debug() if debug else run_judge()


if __name__ == "__main__":
    sys.exit(main())
