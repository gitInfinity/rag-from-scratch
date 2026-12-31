"""Structure-aware chunking for Markdown.

1. Split the document into sections at headings, remembering the heading path
   (e.g. ["Guide", "Streaming"]). Lines inside ``` code blocks are never headings.
2. Each section is a list of blocks: paragraphs, lists, tables and whole code blocks.
3. Join blocks into chunks of at most max_tokens, never mixing two sections.
4. A block too big for one chunk is split by lines, then sentences, then words,
   then characters. Each piece of a split code block is wrapped in its own ``` fence.
5. Each chunk starts with its heading path, e.g. "Guide > Streaming".
   A path that would use over half of max_tokens is left out (it stays in the metadata).
"""

import re
from collections.abc import Callable

from app.core.types import Chunk, Document
from app.rag.chunking.tokens import approx_token_count

HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
# Three or more ` or ~. A line like ```code``` is inline code, not a fence.
FENCE = re.compile(r"\s*(`{3,}(?!.*`)|~{3,})")
# How to split text that is too big, tried in order: (pattern to split on, text to re-join with).
SPLITS = [(r"\n", "\n"), (r"(?<=[.!?])\s+", " "), (r"\s+", " "), ("", "")]


def closes(line: str, fence: str) -> bool:
    """A code block ends at a line of only the same character, at least as long as its opening fence."""
    line = line.strip()
    return line.startswith(fence) and not line.strip(fence[0])


def split_sections(text: str) -> list[tuple[list[str], list[str]]]:
    """Return (heading path, blocks) for every section that has content."""
    sections: list[tuple[list[str], list[str]]] = []
    path: list[str] = []
    blocks: list[str] = []
    lines: list[str] = []
    fence = ""  # the opening fence while inside a code block

    def end_block() -> None:
        if lines:
            blocks.append("\n".join(lines).strip())
            lines.clear()

    def end_section() -> None:
        end_block()
        if blocks:
            sections.append((path, blocks.copy()))
            blocks.clear()

    for line in text.splitlines():
        if fence:
            lines.append(line)
            if closes(line, fence):
                fence = ""
                end_block()
        elif match := FENCE.match(line):
            end_block()
            lines.append(line)
            fence = match.group(1)
        elif match := HEADING.match(line):
            end_section()
            level = len(match.group(1))
            path = path[: level - 1] + [match.group(2)]
        elif not line.strip():
            end_block()
        else:
            lines.append(line)
    end_section()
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
        chunks = []
        for path, blocks in split_sections(document.text):
            prefix = " > ".join(path) + "\n\n" if path and self.include_heading_path else ""
            if self.count(prefix) > self.max_tokens // 2:
                prefix = ""
            budget = self.max_tokens - self.count(prefix)
            pieces = [piece for block in blocks for piece in self.split_block(block, budget)]
            for body in self.join(pieces, budget, "\n\n"):
                chunks.append(
                    Chunk(
                        id=f"{document.id}#{len(chunks)}",
                        document_id=document.id,
                        text=prefix + body,
                        metadata={**document.metadata, "heading_path": path, "chunk_index": len(chunks)},
                    )
                )
        return chunks

    def join(self, pieces: list[str], budget: int, separator: str) -> list[str]:
        """Join pieces in order into as few groups as fit the budget."""
        groups: list[str] = []
        current = ""
        for piece in pieces:
            candidate = current + separator + piece if current else piece
            if current and self.count(candidate) > budget:
                groups.append(current)
                current = piece
            else:
                current = candidate
        if current:
            groups.append(current)
        return groups

    def split(self, text: str, budget: int, level: int = 0) -> list[str]:
        """Split text that is over budget: by lines, then sentences, then words, then characters."""
        if self.count(text) <= budget or level == len(SPLITS):
            return [text]
        pattern, separator = SPLITS[level]
        parts = [p for part in re.split(pattern, text) for p in self.split(part, budget, level + 1)]
        return self.join(parts, budget, separator)

    def split_block(self, block: str, budget: int) -> list[str]:
        if self.count(block) <= budget:
            return [block]
        match = FENCE.match(block)
        if not match:
            return self.split(block, budget)
        # Code block: split the code inside, then put each piece back inside the fences.
        lines = block.split("\n")
        opening, fence = lines[0], match.group(1)
        closed = len(lines) > 1 and closes(lines[-1], fence)
        code = "\n".join(lines[1:-1] if closed else lines[1:])
        code_budget = budget - self.count(f"{opening}\n\n{fence}")
        if code_budget < budget // 2:  # the fences themselves take too much room
            return self.split(block, budget)
        return [f"{opening}\n{piece}\n{fence}" for piece in self.split(code, code_budget)]
