import pytest

from app.rag.chunking.tokens import approx_token_count


@pytest.mark.parametrize(("text", "tokens"), [("", 0), ("a", 1), ("abcd", 1), ("abcde", 2), ("x" * 400, 100)])
def test_counts_four_characters_per_token_rounded_up(text, tokens):
    assert approx_token_count(text) == tokens
