"""提交前自检一键跑。

存在的理由：2026-12-08 立的规矩是「每次更改都 commit，提交前跑自检」。
五组自检分散在四个文件 + 一行 -c 里，手敲必然漏一项，漏掉的那项恰好是
最容易坏的那项。所以收成一条命令：

    .venv\\Scripts\\python.exe tests\\run_all_selfcheck.py            # 全部
    .venv\\Scripts\\python.exe tests\\run_all_selfcheck.py --fast     # 跳过 eval（省 30s）

退出码：0 全过，1 有失败。可直接串进 `&&` 里当提交门禁。

口径提醒：跑绿只证明没冤枉真实案例。每个校验器都必须配故障注入——
所以这里跑的不是"能不能通过"，是"能不能判负"。少了故障注入那一组，
`return True` 的空函数也能全绿。
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def _run(name: str, argv: list[str], note: str) -> tuple[str, bool, str]:
    """跑一个自检，返回 (名字, 是否通过, 摘要行)。

    摘要不能直接取末行：embedding 加载时 tqdm 把 "Loading weights: 100%" 刷在最后，
    汇总表就会显示成进度条。要么抓判定行，要么抓不到就退回末行。
    """
    print(f"\n{'=' * 76}\n{name}\n{note}\n{'=' * 76}", flush=True)
    proc = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = (proc.stdout or "") + (proc.stderr or "")
    print(out.rstrip() if out.strip() else "（无输出）", flush=True)
    lines = [ln.strip() for ln in out.strip().splitlines() if ln.strip()]
    verdict = next(
        (ln for ln in reversed(lines) if any(k in ln for k in ("结果", "全过", "通过", "PASS", "FAIL"))),
        lines[-1] if lines else "",
    )
    return name, proc.returncode == 0, verdict


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="提交前自检一键跑")
    ap.add_argument("--fast", action="store_true", help="跳过 A 类评测（要加载 embedding，约 30s）")
    args = ap.parse_args(argv)

    checks: list[tuple[str, list[str], str]] = [
        ("1/7 骨架自检", [PY, "tests/selfcheck_skeleton.py"],
         "假模型零 token。验 store schema、参数校验、异常分支。"),
        ("2/7 工具层自检", [PY, "tests/selfcheck_tools.py"],
         "search_knowledge 的边界：注册、契约、空 query、非字符串、无路径参数。零 token。"),
        ("3/7 cmd_ask 接线自检", [PY, "tests/selfcheck_ask_wiring.py"],
         "假模型 + 假检索：验工具真被 dispatch、轨迹只写五类事件、截断返回非 0。零 token。"),
        ("4/7 评测器故障注入", [PY, "tests/selfcheck_eval_judge.py"],
         "喂已知错误答案，验 judge 会判负而不是空转。"),
        ("5/7 引用闸门自检", [PY, "-c",
          "import sys;sys.path.insert(0,'src');"
          "from reflect_agent.verify import selfcheck;"
          "ok,f= selfcheck(verbose=True);"
          "print('\\n结果:', '全过' if ok else 'FAILED');"
          "[print(' -',x) for x in f];"
          "sys.exit(0 if ok else 1)"],
         "8 组输入，6 组已知必败。这组挂了说明闸门在放行假引用。"),
        ("6/7 LangGraph API 探针", [PY, "tests/probe_langgraph_api.py"],
         "教材按 0.2 写，本机 1.2.25。验条件边循环、interrupt、recursion_limit 行为。"),
    ]
    if not args.fast:
        checks.append((
            "7/7 A 类固定案例", [PY, "-m", "reflect_agent", "eval", "--category", "A"],
            "6 条冻结案例。约 30s，首次要加载 embedding（CPU，16s）。",
        ))
    else:
        print("\n[fast] 已跳过 7/7 A 类固定案例\n")

    results = [_run(name, argv_, note) for name, argv_, note in checks]

    print(f"\n{'=' * 76}\n汇总\n{'=' * 76}")
    failed = 0
    for name, ok, tail in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {name:<22} {tail[:52]}")
        failed += 0 if ok else 1

    if failed:
        print(f"\n{failed} 组失败 —— 不许提交。")
        return 1
    print(f"\n{len(results)} 组全过。可以提交。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
