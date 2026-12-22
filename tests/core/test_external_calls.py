import asyncio
from threading import Event
from time import perf_counter

import pytest

from app.core.external_calls import (
    ExternalCallPolicy,
    ExternalCallTimeoutError,
    call_sync_with_retry,
)


def test_timeout_is_retried_until_an_attempt_succeeds() -> None:
    call_count = 0

    def operation() -> str:
        nonlocal call_count
        call_count += 1
        if call_count < 3:
            raise TimeoutError("temporary timeout")
        return "done"

    result = asyncio.run(
        call_sync_with_retry(
            operation,
            operation_name="test operation",
            policy=ExternalCallPolicy(
                timeout_seconds=1,
                max_attempts=3,
                retry_delay_seconds=0,
            ),
        )
    )

    assert result == "done"
    assert call_count == 3


def test_timeout_exhaustion_raises_one_stable_error() -> None:
    call_count = 0

    def operation() -> None:
        nonlocal call_count
        call_count += 1
        raise TimeoutError("temporary timeout")

    with pytest.raises(
        ExternalCallTimeoutError,
        match="timed out after 2 attempts",
    ):
        asyncio.run(
            call_sync_with_retry(
                operation,
                operation_name="test operation",
                policy=ExternalCallPolicy(
                    timeout_seconds=1,
                    max_attempts=2,
                    retry_delay_seconds=0,
                ),
            )
        )

    assert call_count == 2


def test_non_retryable_error_is_not_retried() -> None:
    call_count = 0

    def operation() -> None:
        nonlocal call_count
        call_count += 1
        raise ValueError("permanent failure")

    with pytest.raises(ValueError, match="permanent failure"):
        asyncio.run(
            call_sync_with_retry(
                operation,
                operation_name="test operation",
                policy=ExternalCallPolicy(),
            )
        )

    assert call_count == 1


def test_blocking_operation_does_not_block_the_event_loop() -> None:
    operation_started = Event()
    release_operation = Event()

    def operation() -> str:
        operation_started.set()
        if not release_operation.wait(timeout=0.5):
            raise RuntimeError("event loop did not continue")
        return "done"

    async def run_scenario() -> str:
        task = asyncio.create_task(
            call_sync_with_retry(
                operation,
                operation_name="test operation",
                policy=ExternalCallPolicy(timeout_seconds=1, max_attempts=1),
            )
        )
        while not operation_started.is_set():
            await asyncio.sleep(0)
        release_operation.set()
        return await task

    assert asyncio.run(run_scenario()) == "done"


def test_slow_operation_returns_timeout_without_waiting_indefinitely() -> None:
    release_operation = Event()

    def slow_operation() -> None:
        release_operation.wait(timeout=1)

    async def run_scenario() -> float:
        started_at = perf_counter()
        try:
            with pytest.raises(ExternalCallTimeoutError):
                await call_sync_with_retry(
                    slow_operation,
                    operation_name="slow operation",
                    policy=ExternalCallPolicy(
                        timeout_seconds=0.02,
                        max_attempts=2,
                        retry_delay_seconds=0,
                    ),
                )
        finally:
            release_operation.set()
        return perf_counter() - started_at

    assert asyncio.run(run_scenario()) < 0.3


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("timeout_seconds", 0),
        ("max_attempts", 0),
        ("max_attempts", 1.5),
        ("retry_delay_seconds", -0.1),
    ],
)
def test_policy_rejects_invalid_values(field: str, value: object) -> None:
    with pytest.raises(ValueError):
        ExternalCallPolicy(**{field: value})
