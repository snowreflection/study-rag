import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from time import perf_counter
from typing import TypeVar

from app.core.logging import LOGGER_NAME


T = TypeVar("T")
logger = logging.getLogger(f"{LOGGER_NAME}.external_calls")


class ExternalCallTimeoutError(TimeoutError):
    """Raised after an external call exhausts its timeout attempts."""


@dataclass(frozen=True)
class ExternalCallPolicy:
    timeout_seconds: float = 30.0
    max_attempts: int = 3
    retry_delay_seconds: float = 0.1

    def __post_init__(self) -> None:
        if (
            isinstance(self.timeout_seconds, bool)
            or not isinstance(self.timeout_seconds, (int, float))
            or not isfinite(self.timeout_seconds)
            or self.timeout_seconds <= 0
        ):
            raise ValueError("timeout_seconds must be a finite positive number")
        if (
            isinstance(self.max_attempts, bool)
            or not isinstance(self.max_attempts, int)
            or self.max_attempts < 1
        ):
            raise ValueError("max_attempts must be at least 1")
        if (
            isinstance(self.retry_delay_seconds, bool)
            or not isinstance(self.retry_delay_seconds, (int, float))
            or not isfinite(self.retry_delay_seconds)
            or self.retry_delay_seconds < 0
        ):
            raise ValueError(
                "retry_delay_seconds must be a finite non-negative number"
            )


async def call_sync_with_retry(
    operation: Callable[[], T],
    *,
    operation_name: str,
    policy: ExternalCallPolicy,
    retry_exceptions: tuple[type[Exception], ...] = (),
) -> T:
    """Run one blocking call off the event loop with timeout retries."""
    retryable_types = (TimeoutError, *retry_exceptions)
    last_error: Exception | None = None

    for attempt in range(policy.max_attempts):
        attempt_number = attempt + 1
        started_at = perf_counter()
        context = {
            "operation": operation_name,
            "attempt": attempt_number,
            "max_attempts": policy.max_attempts,
        }
        logger.info("external_call.started", extra=context)
        try:
            result = await asyncio.wait_for(
                asyncio.to_thread(operation),
                timeout=policy.timeout_seconds,
            )
        except Exception as error:
            failure_context = {
                **context,
                "duration_ms": (perf_counter() - started_at) * 1000,
                "error_type": type(error).__name__,
            }
            if not isinstance(error, retryable_types):
                logger.error("external_call.failed", extra=failure_context)
                raise
            last_error = error
            if attempt == policy.max_attempts - 1:
                logger.error("external_call.exhausted", extra=failure_context)
                break
            logger.warning("external_call.retry", extra=failure_context)
            if policy.retry_delay_seconds > 0:
                await asyncio.sleep(policy.retry_delay_seconds)
        else:
            logger.info(
                "external_call.completed",
                extra={
                    **context,
                    "duration_ms": (perf_counter() - started_at) * 1000,
                },
            )
            return result

    raise ExternalCallTimeoutError(
        f"{operation_name} timed out after {policy.max_attempts} attempts"
    ) from last_error
