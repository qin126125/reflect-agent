"""命令行入口：三个核心任务 + 评测，全部从同一个程序进。

设计要点（需求冻结 §4）：
  - 启动命令与评测命令分开，README 写清执行顺序；
  - 写操作的授权只来自 CLI 用户输入（`input()`），不接受模型传 `confirmed=true`；
  - 只读命令（actions list）不检查 API Key —— 没网没 key 也该能查本地状态。

今天（12-06）是入口草案：命令骨架与参数已定，链路实现按逐日计划落位。
未实现的命令**明确报出交付日期**，不做"看起来能跑其实返回空"的假实现。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import DATA_DIR, MAX_STEPS, MODEL, REVIEWS_DIR
from .store.actions_store import StoreError, load_actions


def _todo(what: str, when: str) -> int:
    print(f"[未实现] {what}")
    print(f"  计划交付：{when}（内推加速学习计划第五节）")
    print(f"  当前状态：骨架已就位，链路未接入。见 docs/需求冻结-v1-2026-12-06.md")
    return 3


# ---------------------------------------------------------------- ask
def cmd_ask(args) -> int:
    """链路 A：有来源的历史问答（12-08 交付）。"""
    if not args.question.strip():
        print("错误：问题不能为空", file=sys.stderr)
        return 2
    return _todo(f"有来源问答：{args.question!r}", "2026-12-08")


# -------------------------------------------------------------- review
def cmd_review(args) -> int:
    """链路 B：结构化复盘（12-09 交付）。"""
    if args.file:
        p = Path(args.file)
        if not p.exists():
            print(f"错误：文件不存在：{p}", file=sys.stderr)
            return 2
        text = p.read_text(encoding="utf-8")
    else:
        text = args.text or ""
    if not text.strip():
        print("错误：输入为空，请用 --text 或 --file 提供一段经历", file=sys.stderr)
        return 2
    return _todo(f"结构化复盘（输入 {len(text)} 字）", "2026-12-09")


# ------------------------------------------------------------- actions
def cmd_actions(args) -> int:
    """链路 C：行动查询（只读，今天就可用）/ 更新（12-10 交付）。"""
    if args.action_sub == "update":
        return _todo(f"两段式更新 {args.action_id} → {args.status}", "2026-12-10")

    try:
        data = load_actions()
    except StoreError as e:
        print(f"错误：{e}", file=sys.stderr)
        return 2

    rows = data["actions"]
    if args.status:
        rows = [a for a in rows if a["status"] == args.status]

    if not rows:
        # 空结果必须说清楚是"没有数据"还是"筛选后为空"，不能只印个空行
        reason = "该状态下没有行动事项" if args.status else "行动库为空"
        print(f"（{reason}）")
        return 0

    print(f"共 {len(rows)} 条：")
    for a in rows:
        due = a.get("due") or "-"
        src = a.get("source_record_id") or "-"
        print(f"  {a['id']}  [{a['status']:<11}]  来源 {src:<8} 截止 {due}")
        print(f"      {a['content']}")
    return 0


# ---------------------------------------------------------------- eval
def cmd_eval(args) -> int:
    """固定案例评测：A 类 12-07 起可用，B/C/D 按日扩展，12-11 合并成 20 条总表。"""
    from .eval.runner import run

    try:
        return run(category=args.category or "A", repeat=args.repeat)
    except (FileNotFoundError, ValueError) as e:
        print(f"错误：{e}", file=sys.stderr)
        return 2


# ---------------------------------------------------------------- main
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="reflect_agent",
        description="ReflectAgent —— 可溯源的个人复盘与行动跟进 Agent",
    )
    parser.add_argument("--model", default=MODEL, help=f"模型名（默认 {MODEL}）")
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS, help="主循环最大步数")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ask = sub.add_parser("ask", help="查历史复盘，回答带来源")
    p_ask.add_argument("question", help="要问的问题")
    p_ask.set_defaults(func=cmd_ask)

    p_rev = sub.add_parser("review", help="把一段经历整理成结构化复盘")
    g = p_rev.add_mutually_exclusive_group(required=True)
    g.add_argument("--text", help="直接给一段经历文本")
    g.add_argument("--file", help="从文件读入经历文本")
    p_rev.set_defaults(func=cmd_review)

    p_act = sub.add_parser("actions", help="查询 / 更新行动事项")
    act_sub = p_act.add_subparsers(dest="action_sub", required=True)
    p_list = act_sub.add_parser("list", help="列出行动事项（只读）")
    p_list.add_argument("--status", choices=["pending", "in_progress", "done", "dropped"])
    p_list.set_defaults(func=cmd_actions)
    p_upd = act_sub.add_parser("update", help="发起一次状态更新（需在终端确认）")
    p_upd.add_argument("action_id", help="行动 ID，形如 act-001")
    p_upd.add_argument("status", choices=["pending", "in_progress", "done", "dropped"])
    p_upd.set_defaults(func=cmd_actions)

    p_eval = sub.add_parser("eval", help="跑固定案例评测")
    p_eval.add_argument("--category", choices=["A", "B", "C", "D"], help="只跑某一类")
    p_eval.add_argument("--repeat", type=int, default=1, help="每条重复次数")
    p_eval.set_defaults(func=cmd_eval)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    print(f"[reflect_agent] 项目根目录：{DATA_DIR.parent}")
    print(f"[reflect_agent] 语料目录：{REVIEWS_DIR}（{len(list(REVIEWS_DIR.glob('*.md'))) if REVIEWS_DIR.exists() else 0} 份）")
    return args.func(args)
