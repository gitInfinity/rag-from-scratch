from app.core.types import Document
from app.rag.chunking.markdown import MarkdownChunker, split_sections

DOC = """Intro text before any heading.

# Guide

Welcome to the guide.

## Streaming

Streaming sends events as they are generated.

```python
# this is a comment, not a heading
for event in stream:
    print(event)
```

### Errors

Errors arrive as an error event.

## Caching

Caching lowers cost.
"""


def words(n: int) -> str:
    return " ".join(f"word{i}" for i in range(n))


def test_sections_follow_heading_hierarchy():
    paths = [path for path, _ in split_sections(DOC)]
    assert paths == [[], ["Guide"], ["Guide", "Streaming"], ["Guide", "Streaming", "Errors"], ["Guide", "Caching"]]


def test_heading_inside_code_block_is_not_a_heading():
    _, blocks = split_sections(DOC)[2]
    code = [b for b in blocks if b.startswith("```")]
    assert len(code) == 1
    assert "# this is a comment" in code[0]
    assert code[0].startswith("```python") and code[0].endswith("```")


def test_chunks_start_with_heading_path_and_never_cross_headings():
    chunks = MarkdownChunker(max_tokens=512).chunk(Document(id="doc", text=DOC))
    assert [c.metadata["heading_path"] for c in chunks][-1] == ["Guide", "Caching"]
    errors = next(c for c in chunks if c.metadata["heading_path"] == ["Guide", "Streaming", "Errors"])
    assert errors.text == "Guide > Streaming > Errors\n\nErrors arrive as an error event."
    assert all(
        "Caching lowers cost" not in c.text for c in chunks if c.metadata["heading_path"] != ["Guide", "Caching"]
    )
    assert [c.id for c in chunks] == [f"doc#{i}" for i in range(len(chunks))]


def test_small_blocks_in_one_section_share_a_chunk():
    chunks = MarkdownChunker(max_tokens=512).chunk(Document(id="d", text=DOC))
    streaming = [c for c in chunks if c.metadata["heading_path"] == ["Guide", "Streaming"]]
    assert len(streaming) == 1
    assert "Streaming sends events" in streaming[0].text and "for event in stream" in streaming[0].text


def test_long_section_is_split_within_budget():
    text = "# Big\n\n" + "\n\n".join(f"Paragraph {i}. {words(40)}." for i in range(20))
    chunker = MarkdownChunker(max_tokens=200)
    chunks = chunker.chunk(Document(id="d", text=text))
    assert len(chunks) > 1
    assert all(chunker.count(c.text) <= 200 for c in chunks)
    assert all(c.text.startswith("Big\n\n") for c in chunks)


def test_oversized_paragraph_splits_by_sentence():
    text = "# S\n\n" + " ".join(f"Sentence number {i} has some words in it." for i in range(60))
    chunker = MarkdownChunker(max_tokens=100)
    chunks = chunker.chunk(Document(id="d", text=text))
    assert len(chunks) > 1
    assert all(chunker.count(c.text) <= 100 for c in chunks)
    assert all(c.text.rstrip().endswith(".") for c in chunks)  # cut between sentences


def test_oversized_code_block_is_split_and_each_part_stays_fenced():
    code = "```python\n" + "\n".join(f"x_{i} = {i}  # line {i}" for i in range(80)) + "\n```"
    chunker = MarkdownChunker(max_tokens=120)
    chunks = chunker.chunk(Document(id="d", text=f"# Code\n\n{code}"))
    assert len(chunks) > 1
    for c in chunks:
        body = c.text.removeprefix("Code\n\n")
        assert body.startswith("```python\n") and body.endswith("\n```")
        assert chunker.count(c.text) <= 120
    all_lines = "\n".join(c.text for c in chunks)
    assert all(f"x_{i} = {i}" in all_lines for i in range(80))  # nothing lost


def test_heading_path_can_be_left_out():
    chunks = MarkdownChunker(include_heading_path=False).chunk(Document(id="d", text="# A\n\nBody."))
    assert chunks[0].text == "Body."
    assert chunks[0].metadata["heading_path"] == ["A"]


def test_empty_document_gives_no_chunks():
    assert MarkdownChunker().chunk(Document(id="d", text="")) == []
    assert MarkdownChunker().chunk(Document(id="d", text="# Only a heading")) == []


def test_oversized_text_without_punctuation_splits_by_word():
    chunker = MarkdownChunker(max_tokens=50)
    text = words(200)
    chunks = chunker.chunk(Document(id="d", text=text))
    assert len(chunks) > 1
    assert all(chunker.count(c.text) <= 50 for c in chunks)
    assert " ".join(c.text for c in chunks) == text  # nothing lost, no word cut


def test_unclosed_code_block_keeps_its_content():
    [chunk] = MarkdownChunker().chunk(Document(id="d", text="# A\n\n```python\n# comment\nx = 1"))
    assert chunk.text == "A\n\n```python\n# comment\nx = 1"


def test_tilde_fences_are_code_blocks():
    [(path, blocks)] = split_sections("# A\n\n~~~\n# not a heading\n~~~")
    assert path == ["A"] and blocks == ["~~~\n# not a heading\n~~~"]


def test_custom_token_counter_and_document_metadata():
    chunker = MarkdownChunker(max_tokens=3, count_tokens=lambda text: len(text.split()))
    chunks = chunker.chunk(Document(id="d", text="one two\n\nthree four", metadata={"path": "x.md"}))
    assert [c.text for c in chunks] == ["one two", "three four"]
    assert chunks[1].metadata == {"path": "x.md", "heading_path": [], "chunk_index": 1}


def test_text_without_spaces_is_cut_to_fit():
    chunker = MarkdownChunker(max_tokens=50)
    chunks = chunker.chunk(Document(id="d", text="x" * 450))
    assert all(chunker.count(c.text) <= 50 for c in chunks)
    assert "".join(c.text for c in chunks) == "x" * 450


def test_heading_path_over_half_the_budget_is_left_out_of_the_text():
    heading = "h" * 80
    [chunk] = MarkdownChunker(max_tokens=10).chunk(Document(id="d", text=f"# {heading}\n\none two three"))
    assert chunk.text == "one two three"
    assert chunk.metadata["heading_path"] == [heading]


def test_longer_fence_can_contain_a_shorter_one():
    code = "````md\n```py\n# comment\n```\n# inner\n````"
    assert split_sections(f"{code}\n\n# Real\n\nbody") == [([], [code]), (["Real"], ["body"])]


def test_split_code_block_keeps_its_longer_fence():
    code = "````md\n" + "\n".join(f"line {i}" for i in range(80)) + "\n````"
    chunks = MarkdownChunker(max_tokens=50).chunk(Document(id="d", text=code))
    assert len(chunks) > 1
    assert all(c.text.startswith("````md\n") and c.text.endswith("\n````") for c in chunks)


def test_inline_code_with_three_backticks_does_not_open_a_block():
    assert split_sections("```x = 1``` is code\n\n# Next\n\nbody")[-1] == (["Next"], ["body"])


def test_fence_line_too_long_for_the_budget_still_fits():
    chunker = MarkdownChunker(max_tokens=20)
    chunks = chunker.chunk(Document(id="d", text="```" + "a" * 200 + "\ncode\n```"))
    assert all(chunker.count(c.text) <= 20 for c in chunks)
