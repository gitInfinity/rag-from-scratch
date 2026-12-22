"""Stand-ins for the stages that need a model, so the pipeline runs offline in tests."""


class BagOfLettersEmbedder:
    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[t.lower().count(ch) for ch in "abcdefghijklmnopqrstuvwxyz"] for t in texts]


class EchoGenerator:
    def __init__(self) -> None:
        self.last_prompt = ""

    def generate(self, prompt: str) -> str:
        self.last_prompt = prompt
        return "stub answer"
