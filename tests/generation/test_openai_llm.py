import io
import json
import urllib.error
from unittest.mock import MagicMock, patch

import pytest
from pydantic import SecretStr

from app.generation.llm import LLMError, LLMTimeoutError
from app.generation.openai_llm import OpenAICompatibleLLM


def _make_mock_response(status_code: int, body_dict: dict) -> MagicMock:
    mock_resp = MagicMock()
    mock_resp.getcode.return_value = status_code
    body_bytes = json.dumps(body_dict).encode("utf-8")
    mock_resp.read.return_value = body_bytes
    mock_resp.__enter__.return_value = mock_resp
    return mock_resp


def test_openai_llm_successful_generation() -> None:
    llm = OpenAICompatibleLLM(
        api_key="test-key",
        base_url="https://api.deepseek.com/v1",
        model="deepseek-chat",
    )

    mock_resp_body = {
        "id": "chatcmpl-123",
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "DeepSeek生成的回答",
                }
            }
        ],
    }

    with patch(
        "urllib.request.urlopen",
        return_value=_make_mock_response(200, mock_resp_body),
    ) as mock_urlopen:
        result = llm.generate("你好！")

        assert result == "DeepSeek生成的回答"
        assert mock_urlopen.called
        req = mock_urlopen.call_args[0][0]
        assert req.full_url == "https://api.deepseek.com/v1/chat/completions"
        assert req.headers["Authorization"] == "Bearer test-key"


def test_openai_llm_rejects_empty_prompt() -> None:
    llm = OpenAICompatibleLLM(api_key="test-key")
    with pytest.raises(LLMError, match="prompt cannot be empty"):
        llm.generate("   ")


def test_openai_llm_rejects_empty_api_key() -> None:
    llm = OpenAICompatibleLLM(api_key="")
    with pytest.raises(LLMError, match="API key cannot be empty"):
        llm.generate("你好")


def test_openai_llm_handles_http_error() -> None:
    llm = OpenAICompatibleLLM(api_key="test-key")

    http_err = urllib.error.HTTPError(
        url="https://api.openai.com/v1/chat/completions",
        code=401,
        msg="Unauthorized",
        hdrs={},
        fp=io.BytesIO(b'{"error": {"message": "Invalid API key"}}'),
    )

    with patch("urllib.request.urlopen", side_effect=http_err):
        with pytest.raises(LLMError, match="status 401"):
            llm.generate("你好")


def test_openai_llm_handles_empty_choices() -> None:
    llm = OpenAICompatibleLLM(api_key="test-key")
    mock_resp_body = {"choices": []}

    with patch(
        "urllib.request.urlopen",
        return_value=_make_mock_response(200, mock_resp_body),
    ):
        with pytest.raises(LLMError, match="did not contain any choices"):
            llm.generate("你好")


def test_openai_llm_handles_invalid_json_response() -> None:
    llm = OpenAICompatibleLLM(api_key="test-key")
    mock_resp = MagicMock()
    mock_resp.read.return_value = b"invalid json text"
    mock_resp.__enter__.return_value = mock_resp

    with patch("urllib.request.urlopen", return_value=mock_resp):
        with pytest.raises(LLMError, match="Failed to parse LLM response JSON"):
            llm.generate("你好")


def test_openai_llm_classifies_timeout_for_retry() -> None:
    llm = OpenAICompatibleLLM(api_key="test-key")

    with patch("urllib.request.urlopen", side_effect=TimeoutError("timed out")):
        with pytest.raises(LLMTimeoutError, match="timed out"):
            llm.generate("你好")
