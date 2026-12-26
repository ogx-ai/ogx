# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.
import httpx2
from fastapi import HTTPException
from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError

from ogx.core.exceptions.mapping import translate_exception_to_http
from ogx_api.common.errors import OGXError
from ogx_api.router_utils import EnvelopedHTTPException


def translate_exception(exc: Exception) -> HTTPException:
    """Translate an exception to an HTTPException."""
    if isinstance(exc, ValidationError):
        exc = RequestValidationError(exc.errors())

    if isinstance(exc, RequestValidationError):
        return HTTPException(
            status_code=httpx2.codes.BAD_REQUEST,
            detail={
                "errors": [
                    {
                        "loc": list(error.get("loc", [])),
                        "msg": error.get("msg", "Validation error"),
                        "type": error.get("type", "unknown"),
                    }
                    for error in exc.errors()
                ]
            },
        )

    if isinstance(exc, HTTPException):
        return exc

    if isinstance(exc, OGXError):
        return EnvelopedHTTPException(
            status_code=exc.status_code,
            detail=str(exc),
            error_type=exc.error_type,
            code=exc.code,
            param=exc.param,
        )

    # Translate generic exceptions to HTTPException
    http_exc = translate_exception_to_http(exc)
    if http_exc:
        return http_exc

    if hasattr(exc, "status_code") and isinstance(getattr(exc, "status_code", None), int):
        # Handle provider SDK exceptions (e.g., OpenAI's APIStatusError and subclasses)
        # These include AuthenticationError (401), PermissionDeniedError (403), etc.
        # This preserves the actual HTTP status code from the provider
        status_code = getattr(exc, "status_code", httpx2.codes.INTERNAL_SERVER_ERROR)
        detail = str(exc)
        return HTTPException(status_code=status_code, detail=detail)

    return HTTPException(
        status_code=httpx2.codes.INTERNAL_SERVER_ERROR,
        detail="Internal server error: An unexpected error occurred.",
    )
