"""链路 A 的全局状态。

两条设计约束，决定了字段形态：

1. **State 里只放可序列化数据（dict / str / int / bool / list）。**
   retriever 的 `Hit` 是 dataclass，直接塞进 State 后图能跑，但一旦挂 checkpointer
   要做序列化就当场炸；而 checkpointer 是链路 A 日后支持"多轮追问"的唯一入口。
   所以检索节点出口一律走 `Hit.to_dict()`，State 里永远只有 dict。

2. **`stop_reason` 与 `outcome` 是两件事，不许合并。**
   `stop_reason` 沿用需求冻结 §2.4 的四值（answered / max_steps / error / pending_write），
   回答的是**循环怎么停的**；
   `outcome` 是图自己算出来的**交付算不算成功**（verified / refused / unverified）。
   合并会退回到"没报错 = 成功"的老坑——模型吐了一段带假引用的答案，
   stop_reason 也是 answered，但那是失败。
"""

from __future__ import annotations

from typing import TypedDict


class AskState(TypedDict, total=False):
    # ---------- 输入 ----------
    question: str

    # ---------- 检索（retrieve 节点写入）----------
    hits: list[dict]            # Top-K 候选（含未交付的），Hit.to_dict()
    evidence: list[dict]        # 真正交付给模型的块，hits 的子集
    deliverable: list[str]      # evidence 的 chunk_id，校验用
    hit_ids: list[str]          # hits 的 chunk_id，区分"编造"与"被筛掉"
    usable: bool                # 库中有没有能支撑回答的片段
    search_reason: str          # 判据说明，写进轨迹

    # ---------- 生成 ----------
    answer: str
    attempts: int               # 已生成次数，重试上限靠它
    last_problems: list[str]    # 上一轮校验失败原因，喂回下一轮 prompt

    # ---------- 校验 ----------
    verify_ok: bool
    verify_problems: list[str]
    cited: list[str]            # 答案里出现的引用 id

    # ---------- 结局 ----------
    stop_reason: str            # 四值，与手写循环引擎口径一致
    outcome: str                # verified / refused / unverified


def new_state(question: str) -> AskState:
    return AskState(
        question=question,
        hits=[],
        evidence=[],
        deliverable=[],
        hit_ids=[],
        usable=False,
        search_reason="",
        answer="",
        attempts=0,
        last_problems=[],
        verify_ok=False,
        verify_problems=[],
        cited=[],
        stop_reason="not_started",
        outcome="",
    )
