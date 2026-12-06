"""检索：手写余弦相似度 + Top-K。

为什么不用向量数据库：24 个块（8 份记录 × 3 节）这个规模，`numpy.dot` 一次算完是微秒级。
FAISS / Chroma 在这里带来的是依赖与心智负担，不是检索收益。

三个必须显式返回的东西，缺一个链路 A 就会变成"总是有答案"：
  1. 每条命中的分数（不是只返回文本）；
  2. 最高分（用于判断"整库都不相关"和"只是没用上"是两种情形）；
  3. `below_threshold` 标志（低于阈值时上层必须拒答，不许拿无关块凑依据）。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..config import MIN_SCORE, TOP_K
from .chunker import Chunk, chunk_all
from .embedder import encode_documents, encode_query
from .loader import Record, load_all

_index_cache: tuple[list[Chunk], np.ndarray] | None = None


@dataclass
class Hit:
    chunk: Chunk
    score: float

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk.chunk_id,
            "record_id": self.chunk.record_id,
            "record_title": self.chunk.record_title,
            "record_date": self.chunk.record_date,
            "section": self.chunk.section,
            "score": round(self.score, 4),
            "text": self.chunk.text,
        }


@dataclass
class SearchResult:
    query: str
    hits: list[Hit] = field(default_factory=list)
    top_score: float = 0.0
    usable: bool = False          # ← 由 decide_usable 判定，不由 top_score 单独决定
    reason: str = ""              # ← 判据说明，写进轨迹，调参时靠它复盘

    @property
    def below_threshold(self) -> bool:
        return not self.usable


# ============================================================
# TODO（由本人实现，2026-12-07）
#
# 背景：实测已经证明**纯余弦阈值分不开"有答案"和"没答案"**。
#   查询「这个反应的产率为什么提高了」（语料完全无关）cos=0.5159
#   查询「投递被已读不回之后我做了什么决定」（有答案）   cos=0.5127
#   两者差 0.003 —— 任何阈值都会同时冤枉一边。
#
#   但另一组信号能分开（关键词覆盖率，实测）：
#     有答案 A1=0.33  A2=0.24  A3=0.40
#     无答案 A4=0.11  低相关 A5=0.10
#     无关   天气=0.09  化学=0.08  做饭=0.00  股票=0.00
#
# 你要做的：把「cos 分 与 覆盖率」两个信号合成一个判据，返回结果是否可用。
# 判据必须能同时满足 tests/probe_retrieval.py 里的 6 条 A 类 + 4 条无关。
# ============================================================


def _bigrams(text: str) -> set[str]:
    """把文本拆成可比较的词元集合。

    提示：中文没有空格，最简做法是取相邻两字（2-gram）；英文和数字按整词。
    要求：
      - 返回 set（去重，否则长句天然占便宜）
      - 纯标点、空白不产生词元
      - 英文统一小写
    """
    raise NotImplementedError("待实现：把文本拆成词元集合，见上方 TODO 说明")


def decide_usable(query: str, hits: list["Hit"], min_score: float) -> tuple[bool, str]:
    """判定本次检索结果能否作为回答依据。

    参数：
      query     —— 用户问题原文
      hits      —— 已按分数降序排好的候选（hits[0] 是最高分）
      min_score —— 配置里的 cos 阈值下限（现在这个值单独不可靠，见 TODO 说明）

    必须返回 (是否可用, 一句话说明判据怎么算的)。
    说明会被写进 runs/*.jsonl 的轨迹，调参时靠它复盘 —— 空字符串视为没做。

    三条硬要求：
      1. hits 为空时返回 (False, ...)，不许因为空列表就崩。
      2. 「有答案」与「没答案」必须判对，不能靠猜。用 probe_retrieval.py 验。
      3. 阈值写成具名常量或参数，不许散在表达式里，否则改一次要翻半天。
    """
    raise NotImplementedError("待实现：合成本次检索的可用性判据，见上方 TODO 说明")


def build_index(records: list[Record] | None = None, rebuild: bool = False):
    """编码全库。进程内缓存一次，避免同一进程里多次检索重复编码。

    不落盘缓存：24 块的编码是几十毫秒，磁盘缓存的失效判断比省下的时间更贵。
    """
    global _index_cache
    if _index_cache is not None and not rebuild:
        return _index_cache
    recs = records if records is not None else load_all()
    chunks = chunk_all(recs)
    if not chunks:
        raise ValueError("语料切块结果为空：检查 data/reviews/*.md 是否有内容")
    matrix = encode_documents([c.text for c in chunks])
    _index_cache = (chunks, matrix)
    return _index_cache


def search(query: str, k: int | None = None, min_score: float | None = None,
           rebuild: bool = False) -> SearchResult:
    k = k if k is not None else TOP_K
    threshold = min_score if min_score is not None else MIN_SCORE

    chunks, matrix = build_index(rebuild=rebuild)
    q = encode_query(query)
    # 文档与查询都已 L2 归一化，点积即余弦
    scores = matrix @ q

    order = np.argsort(-scores)[:k]
    hits = [Hit(chunk=chunks[i], score=float(scores[i])) for i in order]
    top = hits[0].score if hits else 0.0

    try:
        usable, reason = decide_usable(query, hits, threshold)
    except NotImplementedError as e:
        usable, reason = False, f"判据未实现（{e}）"

    return SearchResult(
        query=query,
        hits=hits,
        top_score=top,
        usable=usable,
        reason=reason,
    )


def format_for_tool(result: SearchResult) -> str:
    """把检索结果转成给模型看的文本。工具返回值就是模型的全部依据，措辞要能约束行为。"""
    if not result.hits:
        return "检索结果：库中没有任何块。"

    if not result.usable:
        return (
            f"检索结果：共 {len(result.hits)} 条候选，但被判定为**不可用**（{result.reason}）。\n"
            f"这些片段与问题相关度不足，**不能作为依据**。\n"
            f'如果记录里确实没有答案，请直接说明"记录里没有相关内容"，不要用这些片段推测。\n\n'
            + _format_hits(result.hits)
        )

    return (
        f"检索结果：以下 {len(result.hits)} 条片段可作为依据，引用时请使用方括号中的 chunk_id。\n"
        f"注意：只允许陈述这些片段里写明的内容；片段没写的（时间、数量、公司、结论）一律不许补。\n\n"
        + _format_hits(result.hits)
    )


def _format_hits(hits: list[Hit]) -> str:
    lines = []
    for h in hits:
        c = h.chunk
        lines.append(
            f"[{c.chunk_id}] {c.record_id}《{c.record_title}》({c.record_date}) · {c.section}"
            f" · 相似度 {h.score:.4f}\n{c.text}"
        )
    return "\n\n".join(lines)
