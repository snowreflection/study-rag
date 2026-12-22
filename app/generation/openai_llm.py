import json
import urllib.error
import urllib.request
from pydantic import SecretStr

from app.generation.llm import LLMError, LLMTimeoutError


class OpenAICompatibleLLM:
    """OpenAI-compatible LLM provider supporting multiple backend vendors."""

    def __init__(
        self,
        api_key: SecretStr | str,
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4o-mini",
        temperature: float = 0.0,
        timeout: float = 30.0,
    ) -> None:
        self.api_key = (
            api_key if isinstance(api_key, SecretStr) else SecretStr(api_key)
        )
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.timeout = timeout

    def generate(self, prompt: str) -> str:
        if not prompt or not prompt.strip():
            raise LLMError("prompt cannot be empty")

        secret_value = self.api_key.get_secret_value()
        if not secret_value.strip():
            raise LLMError("API key cannot be empty")

        url = f"{self.base_url}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {secret_value}",
        }
        payload = {
            "model": self.model,
            "messages": [
                {"role": "user", "content": prompt},
            ],
            "temperature": self.temperature,
        }

        try:
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=data,
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                response_body = resp.read().decode("utf-8")
        except urllib.error.HTTPError as err:
            error_body = err.read().decode("utf-8", errors="replace")
            raise LLMError(
                f"LLM API request failed with status {err.code}: {error_body}"
            ) from err
        except urllib.error.URLError as err:
            if isinstance(err.reason, TimeoutError):
                raise LLMTimeoutError("LLM API request timed out") from err
            raise LLMError(f"LLM connection error: {err.reason}") from err
        except TimeoutError as err:
            raise LLMTimeoutError("LLM API request timed out") from err
        except Exception as err:
            raise LLMError(
                f"Unexpected error during LLM generation: {err}"
            ) from err

        try:
            result = json.loads(response_body)
            choices = result.get("choices", [])
            if not choices:
                raise LLMError("LLM response did not contain any choices")
            content = choices[0].get("message", {}).get("content", "")
            return content
        except json.JSONDecodeError as err:
            raise LLMError(f"Failed to parse LLM response JSON: {err}") from err
