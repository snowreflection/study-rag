import json
from io import StringIO

from app.core.logging import configure_logging


def test_structured_log_contains_debugging_fields() -> None:
    stream = StringIO()
    logger = configure_logging(stream=stream).getChild("retrieval")

    logger.info(
        "retrieval completed",
        extra={"request_id": "req-001", "duration_ms": 125},
    )

    entry = json.loads(stream.getvalue())
    assert entry["time"].endswith("Z")
    assert entry["level"] == "INFO"
    assert entry["module"] == "study_rag.retrieval"
    assert entry["message"] == "retrieval completed"
    assert entry["request_id"] == "req-001"
    assert entry["duration_ms"] == 125


def test_structured_log_ignores_unapproved_context_fields() -> None:
    stream = StringIO()
    logger = configure_logging(stream=stream)

    logger.info(
        "request received",
        extra={"request_id": "req-002", "api_key": "sk-do-not-log"},
    )

    output = stream.getvalue()
    assert "sk-do-not-log" not in output
    assert "api_key" not in json.loads(output)
