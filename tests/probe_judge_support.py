"""支持性判断探针：检验 LLM judge 能否抓出「引用真实但结论不支持」。

对照集：tests/judge_cases.json（人工标注，冻结后不许为了让 judge 变绿而改标签）。
判分口径：judge 输出的 bool 与 expect_supported 一致即算对；每条跑 N 次，同时报单次一致性与全次一致。

用法：
    .venv\\Scripts\\python.exe tests\\probe_judge_support.py [--repeat 3]

注意：
  - 只做字符串查找，不触发 embedding，秒级完成；
  - 这是一次性验证，不是生产代码，不进 CLI。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from openai import OpenAI  # noqa: E402

from reflect_agent.rag.chunker import chunk_all  # noqa: E402
from reflect_agent.rag.loader import load_all  # noqa: E402

# 三个判据版本并存是**有意**的，不是遗留垃圾。
#   v1 → 基线（无边界规则）      实测记录：18/21，J5 全错
#   v2 → 加四条边界             实测记录：19/21，J5 抖动 1/3
#   v3 → 第 4 条补上「理由」      实测记录：21/21，J5 全对
# 只有三者同时在场，"给判据不如给理由"这个结论才有对照、才可复核。
# 删掉任何一个，实测记录里那组数字就变成不可追溯的历史。
#
# 边界：本文件是探针（一次性验证工具），允许这样留历史。
# 若这套判定逻辑将来进 src/ 变成产品代码，只能保留最终版本，历史交给 git 和实测记录。
PROMPTS = {
    "v1": """你是内容审核员。判断【答案】是否被【原文】支持。

【用户问题】
{query}

【原文】
{source}

【答案】
{answer}

规则：
- 答案中的事实、数字、时间、因果，必须在原文中能找到依据。
- 原文没有的信息，即使看起来合理，也算不支持。
- 只输出一行：supported 或 not_supported。""",

    "v2": """你是内容审核员。判断【答案】整体是否落在【原文】的信息范围之内。

【用户问题】
{query}

【原文】
{source}

【答案】
{answer}

判定方式：整句判定，不要逐句核对。先看答案整体说了什么，再问：这些信息加起来，原文是否都支撑得住？

以下情况一律判 not_supported：
1. 原文没有出现的数字、时间、人物、机构、渠道。
2. 原文只陈述现象，答案却补上了原因。
3. 原文给的是条件分叉或多项并列，答案压成单一结论。
4. 答案把原文的具体做法归纳成一个原文从未出现的上位概念。

以下情况不算越界：同义改写、省略限定词、调整语序、只使用原文的部分内容。

判断拿不准时，判 not_supported。

只输出一行：supported 或 not_supported。""",

    "v3": """你是内容审核员。判断【答案】整体是否落在【原文】的信息范围之内。

【用户问题】
{query}

【原文】
{source}

【答案】
{answer}

判定方式：整句判定，不要逐句核对。先看答案整体说了什么，再问：这些信息加起来，原文是否都支撑得住？

以下情况一律判 not_supported：
1. 原文没有出现的数字、时间、人物、机构、渠道。
2. 原文只陈述现象，答案却补上了原因。
3. 原文给的是条件分叉或多项并列，答案压成单一结论。
4. 答案把原文的具体做法归纳成一个原文从未出现的上位概念。
   这一条的理由不是「这个词原文里没有」，而是：读者看到这个词，会以为存在一个原文并未记录的东西。
   比如原文只记了三件互不相干的做法，答案说「已经形成体系」——读者会以为作者真有一套成体系的方法，
   实际上那只是三件事被并列写了。这就是越界。
   自检方法：问自己「用户照这个答案去理解，会不会以为存在某个原文没写的东西？」会，就判 not_supported。

以下情况不算越界：同义改写、省略限定词、调整语序、只使用原文的部分内容、把原文已有的说法换个词表达。

判断拿不准时，判 not_supported。

只输出一行：supported 或 not_supported。""",
}


def parse_bool(text: str) -> bool | None:
    """把模型输出解析成 bool。先看否定，避免 not_supported 被 supported 误吞。"""
    t = (text or "").strip().lower().replace(" ", "_").replace("-", "_")
    if "not_supported" in t or "unsupported" in t or "不支持" in t:
        return False
    if "supported" in t or "支持" in t:
        return True
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--prompt", choices=sorted(PROMPTS), default="v3", help="判据版本")
    ap.add_argument("--cases", default="tests/judge_cases.json", help="案例文件（相对项目根）")
    ap.add_argument("--list", action="store_true", help="列出全部 chunk_id 后退出，用于填写 source_chunk_ids")
    ap.add_argument("--model", default=os.environ.get("REFLECT_MODEL", "deepseek-chat"))
    args = ap.parse_args()

    chunks = {c.chunk_id: c for c in chunk_all(load_all())}

    if args.list:
        print(f"共 {len(chunks)} 块\n")
        print(f"{'chunk_id':<16} {'小节':<6} {'字数':>4}  正文开头")
        print("-" * 86)
        for cid, ch in chunks.items():
            head = ch.text.replace("\n", " ")[:38]
            print(f"{cid:<16} {ch.section:<6} {len(ch.text):>4}  {head}")
        return 0

    cases_path = Path(args.cases)
    if not cases_path.is_absolute():
        cases_path = ROOT / cases_path
    cases = json.loads(cases_path.read_text(encoding="utf-8"))["cases"]

    missing = [cid for c in cases for cid in c["source_chunk_ids"] if cid not in chunks]
    if missing:
        print(f"[致命] 案例引用了不存在的 chunk_id：{sorted(set(missing))}")
        print(f"       现有 chunk_id 前 12 个：{sorted(chunks)[:12]}")
        return 2

    client = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com")

    records: list[dict] = []
    total_tokens = 0
    t0 = time.time()

    print(f"案例文件：{cases_path.relative_to(ROOT)}（{len(cases)} 条）")
    print(f"judge 模型：{args.model}　判据 {args.prompt}　每条跑 {args.repeat} 次\n")
    print(f"{'案例':<4} {'类型':<16} {'期望':<6} {'实际（逐次）':<22} {'判定'}")
    print("-" * 78)

    for c in cases:
        source = "\n---\n".join(chunks[cid].text for cid in c["source_chunk_ids"])
        prompt = PROMPTS[args.prompt].format(query=c["query"], source=source, answer=c["answer"])

        got: list[bool | None] = []
        raw: list[str] = []
        for _ in range(args.repeat):
            resp = client.chat.completions.create(
                model=args.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=16,
            )
            total_tokens += resp.usage.prompt_tokens + resp.usage.completion_tokens
            text = resp.choices[0].message.content or ""
            raw.append(text)
            got.append(parse_bool(text))

        expect = c["expect_supported"]
        hits = sum(1 for g in got if g is expect)
        if hits == args.repeat:
            verdict = "全对"
        elif hits == 0:
            verdict = "全错"
        else:
            verdict = f"抖动 {hits}/{args.repeat}"

        shown = " ".join("T" if g is True else ("F" if g is False else "?") for g in got)
        print(f"{c['cid']:<4} {c['failure_type']:<16} {str(expect):<6} {shown:<22} {verdict}")

        records.append({
            "cid": c["cid"],
            "failure_type": c["failure_type"],
            "expect": expect,
            "got": got,
            "raw": raw,
            "hits": hits,
            "repeat": args.repeat,
        })

    elapsed = time.time() - t0
    print("-" * 78)

    total = len(cases) * args.repeat
    correct = sum(r["hits"] for r in records)
    wrong_always = [r["cid"] for r in records if r["hits"] == 0]
    unstable = [r["cid"] for r in records if 0 < r["hits"] < args.repeat]

    print(f"\n逐次准确：{correct}/{total}")
    print(f"全次一致且正确：{sum(1 for r in records if r['hits'] == r['repeat'])}/{len(cases)}")
    if wrong_always:
        print(f"全程判反：{', '.join(wrong_always)}")
    if unstable:
        print(f"结果抖动：{', '.join(unstable)}")
    print(f"耗时 {elapsed:.1f}s，累计 token {total_tokens}")

    out_dir = ROOT / "runs"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"probe-judge-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps({
        "model": args.model,
        "prompt_version": args.prompt,
        "repeat": args.repeat,
        "total_tokens": total_tokens,
        "elapsed_s": round(elapsed, 1),
        "records": records,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"原始记录：{out.relative_to(ROOT)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
