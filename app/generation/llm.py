from typing import Protocol


class LLMError(Exception):
    """Raised when an LLM provider fails to generate a response."""


class LLMTimeoutError(LLMError):
    """Raised when an LLM provider exceeds its network timeout."""


class LLMProvider(Protocol):
    """Protocol for language model text generation."""

    def generate(self, prompt: str) -> str:
        """Generate a text completion given a prompt."""
        ...
