"""集中配置：路径、模型、阈值。

所有"魔法数字"只在这里出现一次。12-07 校准阈值时改这里并记进 docs/实测记录.md，
不允许散落在各模块里各写一份。
"""

from __future__ import annotations

import os
from pathlib import Path

# ---------- 路径 ----------
PKG_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PKG_DIR.parent.parent

DATA_DIR = PROJECT_ROOT / "data"
REVIEWS_DIR = DATA_DIR / "reviews"
ACTIONS_PATH = DATA_DIR / "actions.json"
RUNS_DIR = PROJECT_ROOT / "runs"
CASES_DIR = PKG_DIR / "eval" / "cases"
MODELS_DIR = PROJECT_ROOT / ".models"          # embedding 缓存，不入库

# ---------- 模型 ----------
MODEL = os.environ.get("REFLECT_MODEL", "deepseek-chat")
# DeepSeek 走 OpenAI SDK 兼容接口。base_url 只在这里写一次：
# 散在 cli / 节点 / 评测脚本里各写一份，换供应商时必然漏一处。
API_BASE = os.environ.get("REFLECT_API_BASE", "https://api.deepseek.com")
EMBEDDING_MODEL = os.environ.get("REFLECT_EMBEDDING", "BAAI/bge-small-zh-v1.5")

# 国内直连 huggingface.co 不通（2026-12-06 实测 SSL 握手失败），必须走镜像。
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

# 本机 D 盘 `os.symlink` 不抛异常但会建出 0 字节普通文件（2026-12-06 实测），
# huggingface_hub 的探测逻辑据此误判"支持符号链接"，结果所有缓存文件都是空的，
# 加载时报 `JSONDecodeError: Expecting value: line 1 column 1`。
# 必须显式禁用，让它改为复制文件。
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

# ---------- 检索参数（12-07 实测后校准）----------
TOP_K = int(os.environ.get("REFLECT_TOP_K", "5"))
MIN_SCORE = float(os.environ.get("REFLECT_MIN_SCORE", "0.45"))
CHUNK_MAX_CHARS = int(os.environ.get("REFLECT_CHUNK_MAX_CHARS", "300"))

# ---------- 循环 ----------
MAX_STEPS = int(os.environ.get("REFLECT_MAX_STEPS", "8"))

# ---------- 写操作 ----------
ACTION_STATUSES = ("pending", "in_progress", "done", "dropped")
ACTION_TRANSITIONS = {
    "pending": {"in_progress", "done", "dropped"},
    "in_progress": {"done", "dropped"},
    "done": set(),
    "dropped": set(),
}


def require_api_key() -> str:
    """API Key 只在需要真模型时检查，`actions list` 这类只读命令不该被它拦住。"""
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        raise RuntimeError(
            "缺少环境变量 DEEPSEEK_API_KEY。设置方法：set DEEPSEEK_API_KEY=sk-xxx"
        )
    return key
