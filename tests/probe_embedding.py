"""embedding 最小调用验证（2026-12-06 交付项）。

要回答三个问题，答案都要有数字，不能"感觉能跑"：
  1. 模型能不能在无 GPU 的本机加载，耗时多少？
  2. 语义相近的句子，余弦分数是否真的高于无关句子？
  3. 分数分布落在什么区间？—— 这个直接决定 12-07 的 MIN_SCORE 阈值起点。

跑法（reflect-agent 目录下）：
    .venv\\Scripts\\python.exe tests\\probe_embedding.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np  # noqa: E402

from reflect_agent.rag.embedder import encode_documents, encode_query  # noqa: E402

# 用一个真实会出现的查询，而不是随便一句话：分数才有参考价值
QUERY = "投递之后没有回复应该怎么办"

DOCS = [
    ("相关-同主题", "11-10 投了 4 家 AI 应用岗，11-13 前全部显示已查看，无一家回复。同期同一渠道投的化工岗有 2 家回复。"),
    ("相关-行动建议", "先补齐一个端到端项目再二次投递同类岗位，一周内不再批量投递，避免用同一份简历消耗岗位额度。"),
    ("弱相关-求职但不同事", "面试时被问到 RAG 的实现细节，回答含糊，事后发现是对切块策略没想清楚。"),
    ("无关-天气", "北京今天晴，气温 8 度，西北风 3 级，适合出门。"),
    ("无关-实验", "本次合成反应的产率 78%，比上次提高了 6 个百分点，主要来自温度控制。"),
]


def cosine(a, b) -> float:
    return float(np.dot(a, b))


def main() -> int:
    print("=" * 72)
    print("embedding 最小调用验证")
    print("=" * 72)

    t0 = time.time()
    docs_matrix = encode_documents([d for _, d in DOCS])
    t_load_and_encode = time.time() - t0
    print(f"\n[1] 加载模型 + 编码 {len(DOCS)} 条文档：{t_load_and_encode:.2f}s")
    print(f"    向量维度：{docs_matrix.shape[1]}，dtype={docs_matrix.dtype}")
    print("    （首次调用含模型下载，本次已缓存则仅为加载+推理耗时）")

    t0 = time.time()
    q = encode_query(QUERY)
    t_query = time.time() - t0
    print(f"\n[2] 编码 1 条查询：{t_query*1000:.0f}ms")

    print(f"\n[3] 与查询「{QUERY}」的余弦相似度：")
    scored = []
    for (label, text), vec in zip(DOCS, docs_matrix):
        s = cosine(q, vec)
        scored.append((s, label, text))
        print(f"    {s:.4f}  [{label}]  {text[:38]}...")

    scored.sort(reverse=True)
    print(f"\n[4] Top-3（用手写排序，不用库）：")
    for rank, (s, label, text) in enumerate(scored[:3], 1):
        print(f"    #{rank} {s:.4f}  {label}")

    # 判据：最相关的两条必须排在两条无关之前
    top2_labels = [label for _, label, _ in scored[:2]]
    bottom2_labels = [label for _, label, _ in scored[-2:]]
    related_ok = all(l.startswith("相关") for l in top2_labels)
    unrelated_ok = all(l.startswith("无关") for l in bottom2_labels)

    gap = scored[0][0] - scored[-1][0]
    print(f"\n[5] 判据：")
    print(f"    最相关两条都在前二：{'PASS' if related_ok else 'FAIL'}（实际 {top2_labels}）")
    print(f"    两条无关都在末二：{'PASS' if unrelated_ok else 'FAIL'}（实际 {bottom2_labels}）")
    print(f"    最高分与最低分差距：{gap:.4f}")
    print(f"    相关组分数区间：[{min(s for s,l,_ in scored if l.startswith('相关')):.4f}, "
          f"{max(s for s,l,_ in scored if l.startswith('相关')):.4f}]")
    print(f"    无关组分数区间：[{min(s for s,l,_ in scored if l.startswith('无关')):.4f}, "
          f"{max(s for s,l,_ in scored if l.startswith('无关')):.4f}]")

    ok = related_ok and unrelated_ok
    print("\n" + "-" * 72)
    print(f"结论：{'PASS —— 语义区分成立，向量可用' if ok else 'FAIL —— 分数不区分语义，先别往下做 RAG'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
