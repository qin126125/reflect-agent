"""引用校验：一档代码闸门 + 二档 LLM judge。

依据 `docs/adr/ADR-001-引用支持校验放在哪一层.md` §4.1（判定分三档，已决）：
  一档 · 代码闸门（零语义，纯字符串比对）—— 本文件 `check_citations`
  二档 · LLM judge（语义判定）—— 本文件 `judge_support`，判据 v3 原样搬自
        `tests/probe_judge_support.py`，11 条样本验证过，**不得再拿留出集调它**
  三档 · 人工兜底 —— 不在代码里

为什么一档必须是代码：LLM 判"存在性"会说"看起来没问题"，代码判可完全测试。
ADR §2 列的 S2 五条空转有一个共同点 —— **校验器失效时，输出与"通过"完全一样**。
所以本模块自带 `selfcheck()`：喂已知必败的输入，看它是否判失败。
跑绿不等于通过，能判负才算通过。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# ---------------------------------------------------------------- 判据常量
# 规范引用：[rv-001#s2#c1]
CHUNK_ID_RE = re.compile(r"^rv-\d{3}#s\d+#c\d+$")
# 方括号内的任意内容（用来捞候选引用，再逐个校验格式）
BRACKET_RE = re.compile(r"\[([^\[\]\n]{1,80})\]")
# 规范 chunk_id 的裸形式（不带方括号）——出现即格式违规
BARE_CHUNK_RE = re.compile(r"rv-\d{3}#s\d+#c\d+")
# 全角方括号写法 —— 模型常见的偷懒写法
CJK_BRACKET_RE = re.compile(r"【([^】\n]{1,80})】")

# 支持性 judge 用哪个版本。只有 v3 过线（21/21 + 留出集 10/12），
# v1/v2 留在探针里作对照，不参与生产判定。
JUDGE_VERSION = "v3"

JUDGE_PROMPT = """你是内容审核员。判断【答案】整体是否落在【原文】的信息范围之内。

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

只输出一行：supported 或 not_supported。"""


@dataclass
class VerifyResult:
    """一档闸门的判定结果。"""

    ok: bool = False
    cited: list[str] = field(default_factory=list)          # 答案里出现的规范引用
    problems: list[str] = field(default_factory=list)       # 人话形式的失败原因
    format_violations: list[str] = field(default_factory=list)  # 格式不合规的写法

    def reason(self) -> str:
        if self.ok:
            return f"引用 {len(self.cited)} 个，全部真实存在"
        return "；".join(self.problems)


def extract_citations(answer: str, deliverable: set[str],
                      all_hits: set[str] | None = None) -> VerifyResult:
    """从答案里抽引用并逐条核对。deliverable 是本次真正交给模型的 chunk_id 集合。

    四个必查项（ADR §4.1 一档）：
      ① 引用列表为空                  —— 零引用 = 零违规 = 全绿，必须单独判负
      ② 引用的 id 不在交付集合里        —— 编造，S0 阻断
      ③ 引用的 id 在 hits 里但被 evidence 筛掉 —— 看得见但没交付，等于伪造依据
      ④ 引用格式不合规                —— 【】、裸 id、双层括号，都是绕开校验的写法
    """
    res = VerifyResult()
    text = answer or ""

    # ④ 格式违规：全角括号、裸 id
    for m in CJK_BRACKET_RE.finditer(text):
        if "rv-" in m.group(1):
            res.format_violations.append(f"引用用了全角括号：{m.group(0)}")

    # 先把「方括号段」和「全角括号段」都挖掉，剩下的裸 chunk_id 才算"没加括号"。
    # 不挖的话 [rv-001#s2#c1] 里的 id 会被当成裸 id，把合规写法判成违规。
    stripped = CJK_BRACKET_RE.sub(" ", BRACKET_RE.sub(" ", text))
    for m in BARE_CHUNK_RE.finditer(stripped):
        res.format_violations.append(f"引用未加方括号：{m.group(0)}")

    # ①②③ 规范引用
    seen: list[str] = []
    for m in BRACKET_RE.finditer(text):
        inner = m.group(1).strip()
        if not CHUNK_ID_RE.match(inner):
            # 方括号里有 rv- 但不是合法 chunk_id：算格式违规，不算引用
            if "rv-" in inner:
                res.format_violations.append(f"引用格式不合规：{m.group(0)}")
            continue
        if inner not in seen:
            seen.append(inner)

    res.cited = seen

    if res.format_violations:
        res.problems.extend(res.format_violations)

    # ① 空引用
    if not seen:
        res.problems.append(
            "答案里没有任何规范引用（形如 [rv-001#s2#c1]）。"
            "无引用不等于无违规——没有引用就没有依据，不能放行"
        )
        res.ok = False
        return res

    # ② 编造
    fabricated = [cid for cid in seen if cid not in deliverable]
    if fabricated:
        hit_only = [cid for cid in fabricated if all_hits and cid in all_hits]
        if hit_only:
            # ③ 命中但被证据门槛筛掉 —— 比编造更隐蔽
            res.problems.append(
                f"引用了「检索到但未交付」的块：{'、'.join(hit_only)}"
                f"（这些块被可用性判据筛掉，模型不该看到它们的内容）"
            )
        others = [cid for cid in fabricated if cid not in hit_only]
        if others:
            res.problems.append(
                f"引用了不存在的块：{'、'.join(others)}（本次检索结果中根本没有这些 id）"
            )

    res.ok = not res.problems
    return res


# ------------------------------------------------------------ 二档 · judge
def judge_support(client, model: str, query: str, source: str, answer: str) -> tuple[bool | None, str]:
    """二档：LLM 判「原文是否支持该结论」。返回 (是否支持, 原始输出)。

    None 表示模型没吐可解析的结果 —— 调用方**不许**把 None 当成 True。
    ADR §4.1：判整句不判逐句（逐句会让「三句都对、合起来虚构」全过）。
    """
    prompt = JUDGE_PROMPT.format(query=query, source=source, answer=answer)
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    raw = (resp.choices[0].message.content or "").strip()
    return parse_support(raw), raw


def parse_support(text: str) -> bool | None:
    """先看否定，避免 not_supported 被 supported 误吞。"""
    t = (text or "").strip().lower().replace(" ", "_").replace("-", "_")
    if "not_supported" in t or "unsupported" in t or "不支持" in t:
        return False
    if "supported" in t or "支持" in t:
        return True
    return None


# ------------------------------------------------------------- 自检（必备）
_SELFCHECK_CASES = [
    # (名字, 答案, 期望通过?, 说明)
    ("合规引用", "投递基数太小，先补项目再投 [rv-002#s2#c1]。", True, "正常路径"),
    ("空引用", "投递基数太小，先补项目再投。", False, "S2-1 零引用"),
    ("编造 id", "投递基数太小 [rv-999#s9#c9]。", False, "S0 编造 chunk_id"),
    ("命中未交付", "投递基数太小 [rv-008#s1#c1]。", False, "S0 引用被筛掉的块"),
    ("全角括号", "投递基数太小【rv-002#s2#c1】。", False, "S2-2 格式绕开"),
    ("裸 id", "投递基数太小，见 rv-002#s2#c1。", False, "S2-2 格式绕开"),
    ("缺 c 段", "投递基数太小 [rv-002#s2]。", False, "格式不合规"),
    ("大小写混写", "投递基数太小 [RV-002#s2#c1]。", False, "非法 id"),
]

_DELIVERABLE = {"rv-002#s2#c1", "rv-006#s3#c1"}
_ALL_HITS = {"rv-002#s2#c1", "rv-006#s3#c1", "rv-008#s1#c1"}

# parse_support 的判别顺序坑：`not_supported` 里同时含子串 `supported`，
# 先判"支持"会把否定判成肯定。这组用例里三条专门钓这个。
_PARSE_CASES = [
    ("supported", True, "标准肯定"),
    ("not_supported", False, "否定含 supported 子串，必须先判否定"),
    ("Supernot_supported", False, "同上，否定嵌在长串里"),
    ("不支持", False, "中文否定含「支持」子串"),
    ("支持", True, "中文肯定"),
    ("not supported", False, "空格写法"),
    ("Supported.", True, "尾随标点"),
    ("我看了一下，是 supported", True, "自然语言包裹"),
    ("看不出来", None, "无法解析必须是 None，不许当 True"),
]


def selfcheck(verbose: bool = False) -> tuple[bool, list[str]]:
    """故障注入自检：喂已知必败的输入，看闸门是否判负。

    跑绿只证明没冤枉真实案例；`return True` 的空函数也能全绿。
    必须喂已知错误验证断言会抓 —— 这是 12-07 `.get()` 坑的教训。

    覆盖两块：
      一档 extract_citations —— 8 组，其中 7 组必败
      解析 parse_support    —— 9 组，其中 4 组是"该判负"的
    """
    failures: list[str] = []

    for name, answer, expect_ok, note in _SELFCHECK_CASES:
        got = extract_citations(answer, _DELIVERABLE, _ALL_HITS)
        if got.ok != expect_ok:
            failures.append(
                f"{name}：期望 ok={expect_ok}，实际 ok={got.ok}（{note}）"
                f"｜problems={got.problems}"
            )
        elif verbose:
            print(f"  [ok] {name:<10} ok={got.ok}  {note}")

    for raw, expect, note in _PARSE_CASES:
        got_val = parse_support(raw)
        if got_val is not expect:
            failures.append(f"parse_support({raw!r})：期望 {expect}，实际 {got_val}（{note}）")
        elif verbose:
            print(f"  [ok] parse {raw!r:<24} -> {got_val}  {note}")

    return (not failures), failures


# 包内模块不设 __main__ 入口（项目纪律）：
#   ✗ python src/reflect_agent/verify.py  → ImportError: attempted relative import
#   ✓ python -m reflect_agent selfcheck --verify

