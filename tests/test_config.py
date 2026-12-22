import pytest
from pydantic import ValidationError

from app.core.config import Settings


def test_settings_read_environment_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("TOP_K", "7")

    settings = Settings(_env_file=None)

    assert settings.openai_api_key.get_secret_value() == "test-key"
    assert settings.top_k == 7


def test_top_k_defaults_to_five(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.delenv("TOP_K", raising=False)

    settings = Settings(_env_file=None)

    assert settings.top_k == 5


def test_api_key_is_masked_in_settings_repr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    settings = Settings(_env_file=None)

    assert "test-key" not in repr(settings)
    assert "**********" in repr(settings)


def test_openai_api_key_is_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


@pytest.mark.parametrize("invalid_top_k", ["0", "-3"])
def test_top_k_must_be_positive(
    monkeypatch: pytest.MonkeyPatch,
    invalid_top_k: str,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("TOP_K", invalid_top_k)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)
