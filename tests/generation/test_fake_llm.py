import pytest

from app.generation.fake_llm import FakeLLM
from app.generation.llm import LLMError


def test_fake_llm_returns_default_response() -> None:
    llm = FakeLLM()
    response = llm.generate("你好，请介绍一下你自己。")
    assert response == "这是一个确定性的测试回答。"


def test_fake_llm_is_deterministic() -> None:
    llm = FakeLLM()
    first = llm.generate("同一个问题")
    second = llm.generate("同一个问题")
    assert first == second


def test_fake_llm_returns_mapped_response() -> None:
    responses = {
        "什么是RAG？": "RAG是检索增强生成。",
    }
    llm = FakeLLM(responses=responses)
    assert llm.generate("什么是RAG？") == "RAG是检索增强生成。"
    assert llm.generate("其他问题") == "这是一个确定性的测试回答。"


def test_fake_llm_records_call_history() -> None:
    llm = FakeLLM()
    llm.generate("问题一")
    llm.generate("问题二")
    assert llm.call_history == ["问题一", "问题二"]


@pytest.mark.parametrize("empty_prompt", ["", "   ", "\n\t"])
def test_fake_llm_rejects_empty_prompt(empty_prompt: str) -> None:
    llm = FakeLLM()
    with pytest.raises(LLMError, match="prompt cannot be empty"):
        llm.generate(empty_prompt)
