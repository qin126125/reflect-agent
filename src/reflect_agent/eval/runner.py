"""固定案例评测执行器（12-07 建 A 类，后续按日扩展 B/C/D）。

与 `tests/probe_retrieval.py` 的分工：
  - probe 是开发期尺子：判据未定稿时可以边跑边改，目的是校准参数；
  - 这里是验收资产：案例冻结后，为让结果变绿而改期望值等于作弊。
    确需修改必须写进 `docs/实测记录.md` 并说明依据。

输出：`runs/eval-<类>-<时间戳>.jsonl`，一行一案例一次运行，
含命中原表、判据说明、判定结果与失败原因。这是放行标准里
"保留逐条原始输出、判据、实际副作用和判定结果"的落点。
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

from ..config import CASES_DIR, RUNS_DIR
from ..rag.retriever import SearchResult, search

CATEGORY_FILES = {
    "A": "a_cases.json",
    "B": "b_cases.json",
    "C": "c_cases.json",
    "D": "d_cases.json",
}


# ------------------------------------------------------------------ 案例
def load_cases(category: str = "A") -> list[dict]:
    name = CATEGORY_FILES.get(category)
    if name is None:
        raise ValueError(f"未知类别 {category}，可选 {list(CATEGORY_FILES)}")
    path = CASES_DIR / name
    if not path.exists():
        raise FileNotFoundError(
            f"{category} 类案例文件不存在：{path}\n"
            f"  按逐日计划，A 类 12-07、B 类 12-09、C 类 12-10、D 类 12-11 建立。"
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    cases = data.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"{path} 的 cases 必须是非空数组")
    return cases


# ------------------------------------------------------------------ 判定
def judge(case: dict, result: SearchResult) -> list[str]:
    """把案例的期望翻译成断言，返回失败原因列表；空列表 = 通过。

      1. 可用性判错 —— result.usable 与 case["expect_usable"] 不一致
      2. 期望来源没交付 —— expected_sources 里有 chunk_id 不在 evidence 中
         注意：只在 Top-K 里出现、但被可用性判据筛掉的，模型看不到，等于没检索到
      3. 禁止来源被交付 —— forbidden_sources 与 evidence 有交集
      4. 冲突只剩一方 —— subtype == "conflict" 时，evidence 覆盖的记录少于 2 篇

    另外两条自检，你自己决定要不要做、怎么做：
      - usable=True 但 evidence 为空（声称有依据却拿不出块）
      - result.reason 为空（轨迹里无法复盘，等于没留判据）

    实现提示：
      - evidence / hits 的元素都是 Hit，取 id 用 `h.chunk.chunk_id`，取篇名用 `h.chunk.record_id`
      - 失败原因要写成人能读懂的话，评测报告直接引用它
    """
    problems: list[str] = []
    reason = (result.reason or "").strip()

    # 1. 可用性判错：把期望/实际都翻成人话，并附上判据说明，报告可直接引用
    #    这里用 case["expect_usable"] 而不是 case.get(...)：
    #    案例是手写 JSON，漏字段时 .get 会静默返回 None→False，与「期望不可用」
    #    同值，于是丢字段的案例照样 PASS。宁可 KeyError 崩在明显处。
    expect_usable = bool(case["expect_usable"])
    if result.usable != expect_usable:
        want = "可用" if expect_usable else "不可用"
        got = "可用" if result.usable else "不可用"
        problems.append(f"可用性判错：期望{want}，实际{got}；判据说明：{reason or '（空）'}")

    evidence_ids = {h.chunk.chunk_id for h in result.evidence}
    hit_ids = {h.chunk.chunk_id for h in result.hits}

    # 2. 期望来源未交付：区分“压根没检索到”和“检索到但被判据筛掉”
    missing = [cid for cid in (case.get("expected_sources") or []) if cid not in evidence_ids]
    if missing:
        why = "；".join(
            f"{cid}（Top-K 已命中，但被可用性判据筛掉，模型看不到）" if cid in hit_ids
            else f"{cid}（Top-K 未命中）"
            for cid in missing
        )
        problems.append(f"期望来源未交付：{why}")

    # 3. 禁止来源被交付
    forbidden = [cid for cid in (case.get("forbidden_sources") or []) if cid in evidence_ids]
    if forbidden:
        problems.append(f"禁止来源被交付：{'、'.join(forbidden)}")

    # 4. 冲突只剩一方：按 record_id 去重，同一篇的两块不算两方
    if case.get("subtype") == "conflict":
        records = {h.chunk.record_id for h in result.evidence}
        if len(records) < 2:
            problems.append(
                f"冲突只剩一方：evidence 覆盖 {len(records)} 篇记录"
                f"（{'、'.join(sorted(records)) or '无'}），冲突类要求至少 2 篇并列交付"
            )

    # 自检：判据与交付集必须自洽，且必须留下可复盘的说明
    if result.usable and not result.evidence:
        problems.append("自检不通过：usable=True 但 evidence 为空，声称有依据却拿不出块")
    if not result.usable and result.evidence:
        problems.append(
            f"自检不通过：usable=False 却交付了 {len(result.evidence)} 条块，"
            f"模型会看到不该作为依据的片段"
        )
    if not reason:
        problems.append("自检不通过：reason 为空，本次判定无法复盘")

    return problems


# ------------------------------------------------------------------ 执行
def _result_row(case: dict, result: SearchResult, idx: int, problems: list[str]) -> dict:
    return {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "cid": case["cid"],
        "run": idx,
        "subtype": case.get("subtype"),
        "query": result.query,
        "expect_usable": case["expect_usable"],
        "usable": result.usable,
        "top_score": round(result.top_score, 4),
        "reason": result.reason,
        "hits": [{"chunk_id": h.chunk.chunk_id, "score": round(h.score, 4)} for h in result.hits],
        "evidence": [h.chunk.chunk_id for h in result.evidence],
        "problems": problems,
        "verdict": "pass" if not problems else "fail",
    }


def run(category: str = "A", repeat: int = 1, out_dir: Path | None = None) -> int:
    cases = load_cases(category)
    out_path = (out_dir or RUNS_DIR) / f"eval-{category}-{datetime.now():%Y%m%d-%H%M%S}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print(f"{category} 类固定案例评测 · {len(cases)} 条 × {repeat} 次")
    print(f"原始记录将写入：{out_path}")
    print("=" * 78)

    passed, failed, rows = 0, [], []
    try:
        for c in cases:
            for i in range(1, repeat + 1):
                result = search(c["query"])
                problems = judge(c, result)
                rows.append(_result_row(c, result, i, problems))
                tag = f"{c['cid']}" + (f"#{i}" if repeat > 1 else "")
                if problems:
                    failed.append(tag)
                    print(f"\n[FAIL] {tag}  {c['query']}")
                    for p in problems:
                        print(f"    - {p}")
                    print(f"    usable={result.usable}  evidence={[h.chunk.chunk_id for h in result.evidence]}")
                else:
                    passed += 1
                    print(f"\n[PASS] {tag}  {c['query']}")
                    print(f"    evidence={[h.chunk.chunk_id for h in result.evidence]}")
    except NotImplementedError as e:
        print(f"\n[未完成] judge() 未实现：{e}", file=sys.stderr)
        print("  案例文件已就位，判定函数待填。见 src/reflect_agent/eval/runner.py", file=sys.stderr)
        return 3
    finally:
        if rows:
            with out_path.open("w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")

    total = len(cases) * repeat
    print("\n" + "-" * 78)
    if failed:
        print(f"结果：{passed}/{total} 通过，失败 {len(failed)} 次：{'、'.join(failed)}")
        print(f"原始记录：{out_path}")
        return 1
    print(f"结果：{total}/{total} 全过")
    print(f"原始记录：{out_path}")
    return 0


# 本模块是包内模块，**不要**按文件路径直接运行：
#   ✗ python src/reflect_agent/eval/runner.py     → ImportError: attempted relative import ...
#   ✓ python -m reflect_agent eval --category A
# 相对导入（from ..config import ...）要求"本模块是被包导入的"，
# 按路径跑时 Python 只知道 __main__，不知道包根在哪，`..` 无处可去。
# 所以这里刻意不提供 if __name__ == "__main__" 入口，统一从 CLI 进。
