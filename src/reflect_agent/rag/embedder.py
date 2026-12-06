"""向量化：把中文文本编码成向量。

选型：`BAAI/bge-small-zh-v1.5`，CPU 推理，无需 GPU。
  为什么不用 DeepSeek：**DeepSeek 官方 API 没有 embeddings 端点**，
  向量化必须另找本地或免费模型。
  为什么不用向量数据库：首版块数 30~60，手写余弦足够；多一个依赖不会让检索更准。

BGE 系列是检索专用模型，官方建议**查询侧**加指令前缀、文档侧不加。
加不加这条前缀会实际影响分数，所以它写在这里，而不是散在调用处。
"""

from __future__ import annotations

import os
from pathlib import Path

from ..config import EMBEDDING_MODEL, MODELS_DIR

# BGE 中文检索模型的官方查询指令（document 侧不加）
QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："

_model = None


def get_model():
    """惰性加载：`actions list` 这类只读命令不该为了一个向量模型等 20 秒。"""
    global _model
    if _model is None:
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        from sentence_transformers import SentenceTransformer

        Path(MODELS_DIR).mkdir(parents=True, exist_ok=True)
        _model = SentenceTransformer(EMBEDDING_MODEL, cache_folder=str(MODELS_DIR))
    return _model


def encode_documents(texts: list[str]):
    """编码文档块。返回 float32 的 (n, dim) 数组，已做 L2 归一化。"""
    if not texts:
        raise ValueError("texts 为空：没有可编码的内容")
    vecs = get_model().encode(
        texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
    )
    return vecs


def encode_query(text: str):
    """编码查询。加 BGE 指令前缀，与文档侧区分开。"""
    if not text or not text.strip():
        raise ValueError("query 为空：检索前应拦截空查询")
    vec = get_model().encode(
        [QUERY_INSTRUCTION + text],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return vec[0]
