"""切块：把一篇记录切成可检索、可定位的块。

规则来自 `docs/需求冻结-v1-2026-12-06.md` §2.2：
  - 先按 `##` 小节切，小节内按空行切段落，再合并相邻段落至不超过 CHUNK_MAX_CHARS；
  - 单个段落自身超限时不强切（宁可超长也不切断句子，否则引用对不上原文）；
  - chunk_id = `<record_id>#s<小节序号>#c<块序号>`，小节序号从 1 起。

两个容易写错的地方，这里显式处理：
  1. **text 必须取自原文切片**，不能用 "\n\n".join(段落) 拼。段落间若有多个空行，
     拼接结果会短于原文区间，char_start/char_end 就还原不出原文。
  2. **按顺序推进游标定位**，不用 raw.index(text)。同一个句子在文中出现两次时，
     index 永远返回第一个，第二块的偏移就错了。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..config import CHUNK_MAX_CHARS
from .loader import Record

SECTION_RE = re.compile(r"^##\s+(.+?)\s*$", re.M)
PARA_SEP = re.compile(r"\n\s*\n")
EXPECTED_SECTIONS = ("事实", "规律", "行动")


@dataclass
class Chunk:
    chunk_id: str
    record_id: str
    record_title: str
    record_date: str
    section: str
    para_index: int
    char_start: int
    char_end: int
    text: str

    def source_label(self) -> str:
        return f"{self.record_id}《{self.record_title}》{self.record_date} {self.section}"


def split_sections(record: Record) -> list[tuple[str, int, int]]:
    """返回 [(小节名, 起始偏移, 结束偏移)]，偏移相对整篇 raw。"""
    matches = list(SECTION_RE.finditer(record.raw, record.body_start))
    out = []
    for i, m in enumerate(matches):
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(record.raw)
        out.append((m.group(1).strip(), start, end))
    return out


def split_paragraphs(raw: str, start: int, end: int) -> list[tuple[int, int]]:
    """把 [start, end) 区间按空行切成段落，返回去空白后的 (起, 止) 偏移列表。"""
    text = raw[start:end]
    spans, cursor = [], 0
    for piece in PARA_SEP.split(text):
        seg_start = start + cursor
        seg_end = seg_start + len(piece)
        cursor += len(piece)
        # 跳过被切走的空行
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        # 去掉段落首尾空白，但保持偏移指向真实字符
        while seg_start < seg_end and raw[seg_start].isspace():
            seg_start += 1
        while seg_end > seg_start and raw[seg_end - 1].isspace():
            seg_end -= 1
        if seg_end > seg_start:
            spans.append((seg_start, seg_end))
    return spans


def chunk_record(record: Record, max_chars: int | None = None) -> list[Chunk]:
    limit = max_chars if max_chars is not None else CHUNK_MAX_CHARS
    chunks: list[Chunk] = []

    for s_idx, (section, s_start, s_end) in enumerate(split_sections(record), start=1):
        spans = split_paragraphs(record.raw, s_start, s_end)
        if not spans:
            continue

        block: list[tuple[int, int]] = []
        c_idx = 0

        def flush():
            nonlocal block, c_idx
            if not block:
                return
            c_idx += 1
            b_start, b_end = block[0][0], block[-1][1]
            chunks.append(Chunk(
                chunk_id=f"{record.id}#s{s_idx}#c{c_idx}",
                record_id=record.id,
                record_title=record.title,
                record_date=record.date,
                section=section,
                para_index=c_idx,
                char_start=b_start,
                char_end=b_end,
                text=record.raw[b_start:b_end],   # ← 取原文切片，不拼接
            ))
            block = []

        for span in spans:
            if not block:
                block = [span]
                continue
            merged_len = span[1] - block[0][0]
            if merged_len <= limit:
                block.append(span)
            else:
                flush()
                block = [span]
        flush()

    return chunks


def chunk_all(records: list[Record], max_chars: int | None = None) -> list[Chunk]:
    out: list[Chunk] = []
    for rec in records:
        out.extend(chunk_record(rec, max_chars))
    return out


def section_warnings(records: list[Record]) -> list[str]:
    """缺失固定小节不报错，但要留告警——结构化复盘依赖这三个名字。"""
    warns = []
    for rec in records:
        present = {name for name, _, _ in split_sections(rec)}
        missing = [s for s in EXPECTED_SECTIONS if s not in present]
        if missing:
            warns.append(f"{rec.id}《{rec.title}》缺少小节：{missing}")
    return warns
