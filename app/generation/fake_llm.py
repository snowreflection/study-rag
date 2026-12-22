from app.generation.llm import LLMError


class FakeLLM:
    """Deterministic LLM implementation for offline tests and development."""

    def __init__(
        self,
        default_response: str = "这是一个确定性的测试回答。",
        responses: dict[str, str] | None = None,
    ) -> None:
        self.default_response = default_response
        self.responses = responses or {}
        self.call_history: list[str] = []

    def generate(self, prompt: str) -> str:
        if not prompt or not prompt.strip():
            raise LLMError("prompt cannot be empty")

        self.call_history.append(prompt)
        return self.responses.get(prompt, self.default_response)
