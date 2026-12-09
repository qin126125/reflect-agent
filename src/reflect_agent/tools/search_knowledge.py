"""工具：`search_knowledge(query)` —— 只读检索。

边界（需求冻结 §4）：

- **只读白名单目录**：函数没有路径参数，检索目标固定为 `data/reviews/*.md`
  （加载器把目录写死在 `REVIEWS_DIR`）。想换目录只能改代码，模型无从指定。
- **空 query 显式报错**，不返回空字符串。返回 `""` 会让模型以为「检索成功但什么
  都没找到」，接着用自己的常识编答案 —— 上游制造虚构诱因，下游再靠校验器去抓。
- **无结果显式返回「无命中」并报出最高分与阈值**。不报分数的话，
  「阈值设错了」和「库里真没有」在用户眼里长得一模一样，调参时无从下手。

返回值一律是字符串（`registry.dispatch` 会再 `str()` 兜底），且**不抛异常**：
预期内的业务错误用错误串回给模型，让它改写查询重试；程序 bug 才允许炸出去
（异常边界在调用层）。
"""

from __future__ import annotations


def search_knowledge(query: str) -> str:
    """检索个人复盘记录，返回可作为回答依据的片段及其 chunk_id。

    Args:
        query: 自然语言问题原文，中文句子即可，不需要关键词化。
    """
    if not isinstance(query, str):
        # 模型走 JSON 传参时一定是 str；到这儿说明调用方直接传了对象。
        # 需求冻结 §4 的边界：形状不对就明确说，不做隐式 str() ——
        # 静默转换会让「传了个 dict」变成「查了一个字符串化的 dict」，结果为空但不报错。
        return (
            f"错误：query 必须是字符串，实际收到 {type(query).__name__}。"
            f"请按 JSON 字符串传参。"
        )

    q = query.strip()
    if not q:
        return (
            "错误：query 不能为空。请给出要检索的问题原文，"
            "例如「投递被已读不回之后我做了什么决定」。"
        )

    # 惰性导入：retriever → embedder 会拉起 sentence-transformers（首次约 16s），
    # 放在模块顶部会让 `actions list` 这类只读命令也陪着等。
    from ..rag.retriever import format_for_tool, search

    result = search(q)
    return format_for_tool(result)
