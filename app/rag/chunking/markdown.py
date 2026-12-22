"""Structure-aware chunking for Markdown.

1. Split the document into sections at headings (headings inside code blocks are ignored).
2. Split each section into blocks: paragraphs, lists and tables, and fenced code blocks.
3. Pack whole blocks into chunks up to max_tokens, never crossing a heading.
4. A block too big for one chunk is split: prose by sentences, then words; code by lines,
   with each part re-wrapped in its fence so it stays valid Markdown.
5. Each chunk starts with its heading path (e.g. "Guide > Streaming > Errors"),
   so it still makes sense when read alone.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field

from app.core.types import Chunk, Document
from app.rag.chunking.tokens import approx_token_count

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE = re.compile(r"^\s*(`{3,}|~{3,})")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass
class _Block:
    text: str
    is_code: bool


@dataclass
class _Section:
    path: list[str]
    blocks: list[_Block] = field(default_factory=list)


def parse_sections(text: str) -> list[_Section]:
    sections: list[_Section] = []
    path: list[str] = []
    blocks: list[_Block] = []
    paragraph: list[str] = []
    code: list[str] | None = None
    fence = ""

    def flush_paragraph() -> None:
        if paragraph:
            blocks.append(_Block("\n".join(paragraph).strip(), is_code=False))
            paragraph.clear()

    def flush_section() -> None:
        flush_paragraph()
        if blocks:
            sections.append(_Section(list(path), list(blocks)))
            blocks.clear()

    for line in text.splitlines():
        if code is not None:
            code.append(line)
            if line.strip().startswith(fence):
                blocks.append(_Block("\n".join(code), is_code=True))
                code = None
            continue
        if fence_match := _FENCE.match(line):
            flush_paragraph()
            fence = fence_match.group(1)
            code = [line]
        elif heading := _HEADING.match(line):
            flush_section()
            level = len(heading.group(1))
            path = path[: level - 1] + [heading.group(2)]
        elif not line.strip():
            flush_paragraph()
        else:
            paragraph.append(line)

    if code is not None:  # unclosed fence: keep what we have
        blocks.append(_Block("\n".join(code), is_code=True))
    flush_section()
    return sections


class MarkdownChunker:
    def __init__(
        self,
        max_tokens: int = 512,
        count_tokens: Callable[[str], int] = approx_token_count,
        include_heading_path: bool = True,
    ):
        self.max_tokens = max_tokens
        self.count = count_tokens
        self.include_heading_path = include_heading_path

    def chunk(self, document: Document) -> list[Chunk]:
        chunks: list[Chunk] = []
        for section in parse_sections(document.text):
            header = " > ".join(section.path)
            prefix = f"{header}\n\n" if header and self.include_heading_path else ""
            budget = max(self.max_tokens - self.count(prefix), self.max_tokens // 4)
            pieces = [p for block in section.blocks for p in self._fit(block, budget)]
            for body in self._pack(pieces, budget, "\n\n"):
                chunks.append(
                    Chunk(
                        id=f"{document.id}#{len(chunks)}",
                        document_id=document.id,
                        text=prefix + body,
                        metadata={**document.metadata, "heading_path": section.path, "chunk_index": len(chunks)},
                    )
                )
        return chunks

    def _pack(self, units: list[str], budget: int, joiner: str) -> list[str]:
        """Greedily join units into groups that fit the budget. A unit bigger than the budget stays alone."""
        groups: list[str] = []
        current: list[str] = []
        for unit in units:
            if current and self.count(joiner.join([*current, unit])) > budget:
                groups.append(joiner.join(current))
                current = []
            current.append(unit)
        if current:
            groups.append(joiner.join(current))
        return groups

    def _fit(self, block: _Block, budget: int) -> list[str]:
        if self.count(block.text) <= budget:
            return [block.text]
        if block.is_code:
            return self._split_code(block.text, budget)
        return self._split_prose(block.text, budget)

    def _split_prose(self, text: str, budget: int) -> list[str]:
        pieces: list[str] = []
        for sentence in _SENTENCE_END.split(text):
            if self.count(sentence) <= budget:
                pieces.append(sentence)
            else:
                pieces.extend(self._pack(sentence.split(), budget, " "))
        return self._pack(pieces, budget, " ")

    def _split_code(self, text: str, budget: int) -> list[str]:
        lines = text.splitlines()
        opening = lines[0]
        fence = _FENCE.match(opening).group(1)  # type: ignore[union-attr]
        closed = len(lines) > 1 and lines[-1].strip().startswith(fence)
        inner = lines[1:-1] if closed else lines[1:]
        inner_budget = max(budget - self.count(f"{opening}\n\n{fence}"), 1)
        units: list[str] = []
        for line in inner:
            if self.count(line) <= inner_budget:
                units.append(line)
            else:
                units.extend(self._pack(line.split(" "), inner_budget, " "))
        return [f"{opening}\n{part}\n{fence}" for part in self._pack(units, inner_budget, "\n")]
