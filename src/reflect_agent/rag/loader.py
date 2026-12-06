"""读取复盘记录（data/reviews/*.md）。

front matter 手写解析，不用 yaml 库：格式完全可控，且**缺字段时能指出是哪一篇的哪个键**。
引入 yaml 只省了 5 行代码，却让错误信息变成一句通用解析异常。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from ..config import REVIEWS_DIR

REQUIRED_KEYS = ("id", "date", "title", "tags")
ID_PATTERN = re.compile(r"^rv-\d{3}$")
DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")
FENCE = "---"


class LoadError(Exception):
    """记录文件本身不合规（缺 front matter / 缺字段 / 格式不对）。"""


@dataclass
class Record:
    id: str
    date: str
    title: str
    tags: list[str]
    body: str          # front matter 之后的正文（含 ## 标题行）
    body_start: int    # body 在 raw 中的起始偏移
    raw: str           # 完整文件内容，用于把 chunk 偏移映射回原文
    path: Path


def parse_front_matter(raw: str, path: Path) -> tuple[dict, int]:
    """返回 (元数据字典, 正文起始偏移)。"""
    if not raw.startswith(FENCE):
        raise LoadError(f"{path.name}：缺少 front matter（文件应以 --- 开头）")
    lines = raw.splitlines(keepends=True)
    end_idx = None
    offset = len(lines[0])
    for i in range(1, len(lines)):
        if lines[i].strip() == FENCE:
            end_idx = i
            break
        offset += len(lines[i])
    if end_idx is None:
        raise LoadError(f"{path.name}：front matter 没有闭合的 ---")

    meta: dict[str, str | list[str]] = {}
    for line in lines[1:end_idx]:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" not in line:
            raise LoadError(f"{path.name}：front matter 行格式应为 `键: 值`，实际是 {line!r}")
        key, value = line.split(":", 1)
        key, value = key.strip(), value.strip()
        if key == "tags":
            if not (value.startswith("[") and value.endswith("]")):
                raise LoadError(f"{path.name}：tags 应为数组形式，如 [求职, 投递]")
            inner = value[1:-1].strip()
            meta[key] = [t.strip() for t in inner.split(",") if t.strip()]
        else:
            meta[key] = value

    # 正文起始：闭合 --- 那一行之后的第一个字符
    body_start = 0
    for i in range(end_idx + 1):
        body_start += len(lines[i])
    return meta, body_start


def load_record(path: Path) -> Record:
    raw = path.read_text(encoding="utf-8")
    meta, body_start = parse_front_matter(raw, path)

    missing = [k for k in REQUIRED_KEYS if k not in meta]
    if missing:
        raise LoadError(f"{path.name}：front matter 缺字段 {missing}")

    rid = str(meta["id"])
    if not ID_PATTERN.match(rid):
        raise LoadError(f"{path.name}：id 格式应为 rv-三位数字，实际是 {rid!r}")
    if not DATE_PATTERN.match(str(meta["date"])):
        raise LoadError(f"{path.name}：date 格式应为 YYYY-MM-DD，实际是 {meta['date']!r}")
    if not str(meta["title"]).strip():
        raise LoadError(f"{path.name}：title 不能为空")

    body = raw[body_start:]
    if not body.strip():
        raise LoadError(f"{path.name}：正文为空")

    return Record(
        id=rid,
        date=str(meta["date"]),
        title=str(meta["title"]),
        tags=list(meta["tags"]),
        body=body,
        body_start=body_start,
        raw=raw,
        path=path,
    )


def load_all(review_dir: Path | None = None) -> list[Record]:
    """按文件名排序读入全部记录，重复 id 直接报错（静默覆盖会让引用指向错记录）。"""
    d = Path(review_dir or REVIEWS_DIR)
    if not d.exists():
        raise LoadError(f"语料目录不存在：{d}")
    paths = sorted(d.glob("*.md"))
    if not paths:
        raise LoadError(f"语料目录为空：{d}")

    records, seen = [], {}
    for p in paths:
        rec = load_record(p)
        if rec.id in seen:
            raise LoadError(f"id 重复：{rec.id} 同时出现在 {seen[rec.id]} 和 {p.name}")
        seen[rec.id] = p.name
        records.append(rec)
    return records
