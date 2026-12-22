from app.generation.llm import LLMProvider


class ExampleLLM:
    def generate(self, prompt: str) -> str:
        return f"Echo: {prompt}"


def _generate_answer(provider: LLMProvider, prompt: str) -> str:
    return provider.generate(prompt)


def test_business_code_accepts_a_compatible_llm_provider() -> None:
    answer = _generate_answer(ExampleLLM(), "什么是RAG？")
    assert answer == "Echo: 什么是RAG？"
