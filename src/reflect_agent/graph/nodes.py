"""链路 A 的节点函数库 —— **只有零件，没有流程。**

本文件提供 5 个可单独调用的节点 + 2 个假件，**不规定谁接谁**。
拓扑（哪些节点上线、边怎么连、条件边返回什么）由本人设计，见
`docs/LangGraph-链路A-流程设计任务书-2026-12-08.md`。
所以这里故意不写 `add_edge`、不写 `route_*` 函数 —— 一旦写了，
流程就被代码偷偷定死了，设计者只能在别人的答案上改标点。

契约（所有节点遵守，LangGraph 的机制决定，不可协商）：
  - 入参是当前 state，返回值是**要更新的字段 dict**，不是整个 state。
    框架会把返回值合并进去，没返回的键保持原值；返回整个 state 会让
    reducer 语义不可预测。
  - 节点里**不 new 客户端**，一律工厂注入。成本纪律要求主循环与异常分支
    用假模型跑（需求冻结 §5），节点里硬连 SDK 就断了这条路。

零件清单（谁能烧 token）：
  检索节点    纯函数，调本地检索      零 token
  拒答节点    纯函数，不调模型       零 token —— 库里没答案时模型多说一个字都是风险
  生成节点    调模型               1 次调用 / 轮
  校验节点    一档零 token；二档 +1 次调用
  降级节点    纯函数，不调模型       零 token —— 校验失败再让模型解释自己为什么错，只会更错
"""

from __future__ import annotations

import json
from typing import Callable

from ..verify import extract_citations

ANSWER_SYSTEM = """你是一个基于个人复盘记录回答问题的助手。

铁律（违反任何一条都算失败）：
1. 只能陈述【资料】里写明的内容。资料里没有的时间、数字、人名、机构、渠道、结论，一律不许补。
2. 每一句有实质内容的陈述后面必须紧跟引用，格式为 [chunk_id]，例如 [rv-001#s2#c1]。
   chunk_id 只能从【资料】里方括号中的原样复制，不许拼接、不许推测、不许改写。
3. 如果【资料】之间对同一问题给出相反结论，必须并列呈现双方的结论与日期，不许合并成唯一结论，
   也不许抹掉较早的那一次。
4. 如果【资料】不足以回答，直接说"记录里没有相关内容"，不要用常识补齐。

只输出答案正文，不要输出"根据资料"之类的开场白。"""


# ------------------------------------------------------------------ 检索
def make_retrieve_node(search_fn: Callable) -> Callable:
    """注入检索函数，便于用假检索跑图测试。"""

    def retrieve_node(state: dict) -> dict:
        result = search_fn(state["question"])
        hits = [h.to_dict() for h in result.hits]
        evidence = [h.to_dict() for h in result.evidence]
        return {
            "hits": hits,
            "evidence": evidence,
            "deliverable": [h["chunk_id"] for h in evidence],
            "hit_ids": [h["chunk_id"] for h in hits],
            "usable": bool(result.usable),
            "search_reason": result.reason,
        }

    return retrieve_node


# -------------------------------------------------------------------- 拒答
def refuse_node(state: dict) -> dict:
    """库里没有答案：不调模型，直接给一个可核对的拒绝。

    必须报出最高分与阈值 —— 不报的话，"阈值设错了"和"库里真没有"
    在用户眼里长得一模一样，调参时无从下手（需求冻结 §3 链路 A 低相关一行）。
    """
    top = state["hits"][0]["score"] if state.get("hits") else 0.0
    n = len(state.get("hits") or [])
    text = (
        f"记录里没有相关内容。\n"
        f"（检索到 {n} 条候选，最高相似度 {top:.4f}，均未通过可用性判据。）\n"
        f"判据说明：{state.get('search_reason') or '（空）'}"
    )
    return {"answer": text, "stop_reason": "answered", "outcome": "refused"}


# -------------------------------------------------------------------- 生成
def make_answer_node(llm_chat: Callable) -> Callable:
    """llm_chat(messages) -> str，注入后可用假模型替换。

    重试时把上一轮失败原因贴进 prompt，这是 LangGraph 条件边循环**唯一有意义的用法**：
    不让模型知道上次错在哪，重试就是原地赌博，白烧 token。
    """

    def answer_node(state: dict) -> dict:
        materials = "\n\n".join(
            f"[{h['chunk_id']}] {h['record_title']}（{h['record_date']}）· {h['section']}\n{h['text']}"
            for h in state["evidence"]
        )
        user = f"【资料】\n{materials}\n\n【问题】\n{state['question']}"

        problems = state.get("last_problems") or []
        if problems:
            user += (
                "\n\n【上一版答案被驳回的原因，本次必须修正】\n"
                + "\n".join(f"- {p}" for p in problems)
            )

        content = llm_chat([
            {"role": "system", "content": ANSWER_SYSTEM},
            {"role": "user", "content": user},
        ])
        return {"answer": content, "attempts": state.get("attempts", 0) + 1}

    return answer_node


# -------------------------------------------------------------------- 校验
def make_verify_node(judge_fn: Callable | None) -> Callable:
    """一档必跑；二档由 judge_fn 是否为 None 决定开关。

    二档默认开，理由：A1~A3 的通过条件是「引用存在」**且**「原文支持」，
    只跑一档等于把 ADR §2 那条 S0 阻断（引用真实但结论不支持）直接放行。
    judge_fn=None 仅在成本敏感的自检里使用。
    """

    def verify_node(state: dict) -> dict:
        deliverable = set(state.get("deliverable") or [])
        hit_ids = set(state.get("hit_ids") or [])
        gate = extract_citations(state.get("answer", ""), deliverable, hit_ids)

        problems = list(gate.problems)

        # 二档只在格式与存在性都过了之后才跑：一档都没过的答案，
        # 语义判定没有意义，还把一次模型调用烧在必然失败的输入上。
        if gate.ok and judge_fn is not None:
            source = "\n\n".join(h["text"] for h in state["evidence"])
            supported, raw = judge_fn(state["question"], source, state["answer"])
            if supported is None:
                problems.append(f"支持性判定无法解析（模型输出：{raw[:80]!r}），按不支持处理")
            elif not supported:
                problems.append(
                    "支持性判定不通过：答案整体超出原文信息范围"
                    "（数字/时间/归因/过度简化/概括越界五类之一）"
                )

        return {
            "verify_ok": not problems,
            "verify_problems": problems,
            "cited": gate.cited,
        }

    return verify_node


# -------------------------------------------------------------------- 降级
def fallback_node(state: dict) -> dict:
    """校验始终不过：**不许抛异常**（ADR §2 的 S3），也不许照原样输出。

    输出原文摘录 + 明确的失败标注。用户拿到的是"没被加工过的事实"，
    而不是一句"系统错误"——他没得到答案，但至少知道库里到底写了什么。
    """
    excerpts = "\n\n".join(
        f"[{h['chunk_id']}] {h['record_title']}（{h['record_date']}）· {h['section']}\n{h['text']}"
        for h in state["evidence"]
    )
    problems = "\n".join(f"- {p}" for p in (state.get("verify_problems") or []))
    text = (
        f"生成失败：{state.get('attempts', 0)} 次尝试均未通过引用校验，"
        f"以下直接给出检索到的原文，未经模型加工。\n\n"
        f"【未通过原因】\n{problems}\n\n"
        f"【原文片段】\n{excerpts}"
    )
    return {"answer": text, "stop_reason": "answered", "outcome": "unverified"}


# ---------------------------------------------------- 假模型（自检专用）
def fake_llm(answer: str | Callable[[list], str]) -> Callable:
    """返回一个固定答复的假模型。answer 可为字符串或 callable(messages)->str。"""

    def _chat(messages: list) -> str:
        return answer(messages) if callable(answer) else answer

    return _chat


def fake_judge(supported: bool | None = True) -> Callable:
    def _judge(query: str, source: str, answer: str):
        return supported, "supported" if supported else "not_supported"

    return _judge


def dump_state(state: dict) -> str:
    """只留可读字段，Hit 正文太长，轨迹里按 chunk_id 记。"""
    slim = {
        k: (v if k not in ("hits", "evidence") else [h["chunk_id"] for h in v])
        for k, v in state.items()
    }
    return json.dumps(slim, ensure_ascii=False, default=str)
