from typing import Protocol


class Generator(Protocol):
    """Sends a prompt to a language model and returns its text."""

    def generate(self, prompt: str) -> str: ...
