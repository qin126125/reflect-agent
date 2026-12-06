"""行动数据的读写层。

应用层是唯一写入口（模型拿不到文件句柄）。今天只实现读取与 schema 校验，
两段式写入在 12-10 实现 —— 但**校验先写好**：格式不对的数据必须当场报错，
而不是等写盘失败才知道。

写盘纪律（12-10 落实）：临时文件 + `os.replace`，失败不留半截文件；
读盘发现损坏时抛可解释错误，**不静默重建空库**（静默重建 = 数据丢失伪装成成功）。
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from ..config import ACTIONS_PATH, ACTION_STATUSES

ID_PATTERN = re.compile(r"^act-\d{3}$")


class StoreError(Exception):
    """数据文件本身有问题（不存在 / 坏 JSON / schema 不符）。"""


def load_actions(path: Path | None = None) -> dict:
    p = Path(path or ACTIONS_PATH)
    if not p.exists():
        raise StoreError(f"行动数据文件不存在：{p}。首版数据在 data/actions.json，见 docs/需求冻结-v1。")
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise StoreError(f"行动数据不是合法 JSON：{p}\n  第 {e.lineno} 行第 {e.colno} 列：{e.msg}") from e
    return validate_actions(raw)


def validate_actions(data) -> dict:
    """逐条校验，返回规范化后的数据；有问题就抛 StoreError 并指出**哪一条、哪个字段**。"""
    if not isinstance(data, dict):
        raise StoreError(f"行动数据顶层应为对象，实际是 {type(data).__name__}")
    if data.get("version") != 1:
        raise StoreError(f"不支持的 version：{data.get('version')!r}，本版只认 1")
    actions = data.get("actions")
    if not isinstance(actions, list):
        raise StoreError(f"actions 应为数组，实际是 {type(actions).__name__}")

    seen: set[str] = set()
    for i, item in enumerate(actions):
        where = f"actions[{i}]"
        if not isinstance(item, dict):
            raise StoreError(f"{where} 应为对象，实际是 {type(item).__name__}")
        aid = item.get("id")
        if not isinstance(aid, str) or not ID_PATTERN.match(aid):
            raise StoreError(f"{where}.id 格式应为 act-三位数字，实际是 {aid!r}")
        if aid in seen:
            raise StoreError(f"{where}.id 重复：{aid}")
        seen.add(aid)
        content = item.get("content")
        if not isinstance(content, str) or not content.strip():
            raise StoreError(f"{where}.content 必须是非空字符串")
        if len(content) > 200:
            raise StoreError(f"{where}.content 超过 200 字（当前 {len(content)}）")
        status = item.get("status")
        if status not in ACTION_STATUSES:
            raise StoreError(f"{where}.status 非法：{status!r}，合法值 {list(ACTION_STATUSES)}")
    return data


def find_action(data: dict, action_id: str) -> dict | None:
    for item in data["actions"]:
        if item["id"] == action_id:
            return item
    return None
