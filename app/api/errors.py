from collections.abc import Sequence

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api.models import ErrorBody, ErrorDetail, ErrorResponse


class ApiError(Exception):
    def __init__(
        self,
        *,
        status_code: int,
        code: str,
        message: str,
        details: Sequence[ErrorDetail] = (),
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.details = list(details)


def _error_response(
    *,
    status_code: int,
    code: str,
    message: str,
    details: Sequence[ErrorDetail] = (),
) -> JSONResponse:
    body = ErrorResponse(
        error=ErrorBody(code=code, message=message, details=list(details))
    )
    return JSONResponse(status_code=status_code, content=body.model_dump())


async def _handle_api_error(request: Request, error: ApiError) -> JSONResponse:
    del request
    return _error_response(
        status_code=error.status_code,
        code=error.code,
        message=error.message,
        details=error.details,
    )


async def _handle_request_validation_error(
    request: Request,
    error: RequestValidationError,
) -> JSONResponse:
    del request
    details = [
        ErrorDetail(
            location=list(item["loc"]),
            type=item["type"],
            message=item["msg"],
        )
        for item in error.errors()
    ]
    return _error_response(
        status_code=422,
        code="validation_error",
        message="request validation failed",
        details=details,
    )


async def _handle_http_error(
    request: Request,
    error: StarletteHTTPException,
) -> JSONResponse:
    del request
    message = error.detail if isinstance(error.detail, str) else "request failed"
    return _error_response(
        status_code=error.status_code,
        code="http_error",
        message=message,
    )


def register_exception_handlers(app: FastAPI) -> None:
    app.add_exception_handler(ApiError, _handle_api_error)
    app.add_exception_handler(RequestValidationError, _handle_request_validation_error)
    app.add_exception_handler(StarletteHTTPException, _handle_http_error)
