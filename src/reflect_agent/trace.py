"""执行轨迹。

设计约束（来自需求冻结 §2.4）：
  - 一行一个事件，事件类型固定五种；
  - `stop_reason` 必须能区分 answered / max_steps / error / pending_write ——
    "没报错"与"任务成功"分开判定，这是评测脚本判负的依据；
  - 轨迹是过程证据，**不替代业务状态存储**（行动状态以 actions.json 为准）。
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .config import RUNS_DIR


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Trace:
    """一个任务的轨迹文件。用完必须 close（或用 with）。"""

    def __init__(self, task_type: str, task: str, run_dir: Path | None = None):
        self.run_id = uuid.uuid4().hex[:12]
        self.task_type = task_type
        self.task = task
        self.started_at = _now()
        base = run_dir or RUNS_DIR
        base.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.path = base / f"{stamp}-{task_type}-{self.run_id}.jsonl"
        self._fh = self.path.open("a", encoding="utf-8")
        self.write("run_start", {
            "run_id": self.run_id,
            "task_type": task_type,
            "task": task,
            "started_at": self.started_at,
        })

    def write(self, event: str, payload: dict) -> None:
        record = {"event": event, "run_id": self.run_id, "ts": _now(), **payload}
        # default=str：模型对象、异常对象都可能混进来，宁可写成字符串也不能让轨迹写入崩掉
        self._fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        self._fh.flush()

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()

    def __enter__(self) -> "Trace":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def read_trace(path: Path) -> list[dict]:
    """读回轨迹，供评测与自检断言用。"""
    events = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                events.append(json.loads(line))
    return events
