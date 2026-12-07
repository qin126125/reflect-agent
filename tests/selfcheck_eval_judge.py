"""评测器自检：故障注入，验证 judge() 真的会失败。

为什么必须有这个文件：
  judge() 跑出「6/6 全过」只能证明它**没有冤枉**任何一条真实案例；
  一个永远 `return []` 的空函数同样能拿到 6/6。
  要证明判据有效，必须反过来喂它**已知错误**，看它抓不抓得住。
  抓不住 = 断言在空转，绿得很漂亮，等于没测。

做法：拿真实检索结果 result，篡改 case 的期望值制造已知错误，
断言 judge 必须返回非空 problems。

运行：
    .venv\\Scripts\\python.exe tests\\selfcheck_eval_judge.py
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from reflect_agent.eval.runner import judge, load_cases  # noqa: E402
from reflect_agent.rag.retriever import search, SearchResult  # noqa: E402

CASES = {c["cid"]: c for c in load_cases("A")}


def _case(cid: str, **override) -> dict:
    c = copy.deepcopy(CASES[cid])
    c.update(override)
    return c


def _hit_non_evidence(result: SearchResult) -> str | None:
    """找一个「进了 Top-K 但没进 evidence」的块，用来验证分支区分。"""
    ev = {h.chunk.chunk_id for h in result.evidence}
    for h in result.hits:
        if h.chunk.chunk_id not in ev:
            return h.chunk.chunk_id
    return None


def main() -> int:
    print("=" * 78)
    print("评测器自检：给 judge() 喂已知错误，它必须全部抓住")
    print("=" * 78)

    checks: list[tuple[str, dict, SearchResult, str]] = []

    # 注入 1：可用性反转。A4 实际不可用，却期望可用 → 必须报「可用性判错」
    r_a4 = search(CASES["A4"]["query"])
    checks.append((
        "可用性反转（A4 期望可用，实际不可用）",
        _case("A4", expect_usable=True),
        r_a4,
        "可用性判错",
    ))

    # 注入 2：期望来源根本不存在 → 必须报「Top-K 未命中」
    r_a1 = search(CASES["A1"]["query"])
    checks.append((
        "期望来源不存在（塞入 rv-999#s9#c9）",
        _case("A1", expected_sources=["rv-999#s9#c9"]),
        r_a1,
        "Top-K 未命中",
    ))

    # 注入 3：期望来源在 hits 里但被筛掉 → 必须报「被可用性判据筛掉」
    non_ev = _hit_non_evidence(r_a1)
    if non_ev is None:
        print("[SKIP] 注入 3：A1 的 Top-K 全部进了 evidence，无法构造该情形")
    else:
        checks.append((
            f"期望来源被筛掉（塞入 {non_ev}，在 hits 不在 evidence）",
            _case("A1", expected_sources=[non_ev]),
            r_a1,
            "被可用性判据筛掉",
        ))

    # 注入 4：禁止来源确实进了 evidence → 必须报「禁止来源被交付」
    ev_a1 = [h.chunk.chunk_id for h in r_a1.evidence]
    if not ev_a1:
        print("[SKIP] 注入 4：A1 的 evidence 为空，无法构造该情形")
    else:
        checks.append((
            f"禁止来源被交付（把 {ev_a1[0]} 设为禁止）",
            _case("A1", forbidden_sources=[ev_a1[0]]),
            r_a1,
            "禁止来源被交付",
        ))

    # 注入 5：冲突类只交付一篇 → 必须报「冲突只剩一方」
    r_a2 = search(CASES["A2"]["query"])   # rv-005 单篇三块
    checks.append((
        "冲突只剩一方（用单篇结果冒充冲突类）",
        _case("A6", expected_sources=[], subtype="conflict"),
        r_a2,
        "冲突只剩一方",
    ))

    # 注入 6：案例漏写必填字段 → 必须显式失败，不许静默当成「期望不可用」
    #   案例文件是手写的，漏字段是真实风险。`case.get("expect_usable")` 会把
    #   缺失键静默变成 None→False，恰好与「期望不可用」同值，错误被吃掉。
    case_missing = _case("A4")
    del case_missing["expect_usable"]
    checks.append((
        "案例缺 expect_usable 键（静默变 False 还是显式失败）",
        case_missing,
        r_a4,
        None,   # None = 要求抛异常，或至少返回非空 problems
    ))

    passed = 0
    for name, case, result, must_contain in checks:
        raised: Exception | None = None
        try:
            problems = judge(case, result)
        except Exception as e:            # noqa: BLE001 —— 缺字段就该炸，炸了算合格
            problems, raised = [], e

        if must_contain is None:
            ok = raised is not None or bool(problems)
            detail = f"抛异常 {type(raised).__name__}" if raised else (problems[0][:70] if problems else "静默通过")
        else:
            ok = bool(problems) and any(must_contain in p for p in problems)
            detail = problems[0][:70] if problems else "空列表（断言没起作用）"

        if ok:
            passed += 1
            print(f"\n[PASS] {name}")
            print(f"    结果：{detail}")
        else:
            print(f"\n[FAIL] {name}")
            want = f"含「{must_contain}」的失败原因" if must_contain else "抛异常或非空 problems"
            print(f"    期望{want}，实际：{detail}")

    print("\n" + "-" * 78)
    total = len(checks)
    if passed == total:
        print(f"结果：{total}/{total} 全过 —— judge 会抓错，不是空转")
        return 0
    print(f"结果：{passed}/{total} 通过 —— 有断言在空转，先补 judge 再用它出评测结论")
    return 1


if __name__ == "__main__":
    sys.exit(main())
