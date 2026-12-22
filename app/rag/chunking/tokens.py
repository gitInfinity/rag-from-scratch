"""Token counting for chunk sizes. Swap in a real tokenizer when the embedding model is chosen."""

import math


def approx_token_count(text: str) -> int:
    """About 4 characters per token for English text and code."""
    return math.ceil(len(text) / 4)
