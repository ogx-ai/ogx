# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

import contextvars
import json
import os
from collections.abc import MutableMapping
from contextlib import AbstractContextManager
from types import TracebackType
from typing import TYPE_CHECKING, Any, cast

from starlette.types import Scope

from ogx.core.access_control.conditions import User
from ogx.log import get_logger

from .utils.dynamic import instantiate_class_type

if TYPE_CHECKING:
    from ogx_api import ProviderSpec

log = get_logger(name=__name__, category="core")

# Context variable for request provider data and auth attributes
PROVIDER_DATA_VAR: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar("provider_data", default=None)


class RequestProviderDataContext(AbstractContextManager[None]):
    """Context manager for request provider data"""

    def __init__(self, provider_data: dict[str, Any] | None = None, user: User | None = None) -> None:
        if provider_data is not None and not isinstance(provider_data, dict):
            log.error("Provider data must be a JSON object")
            provider_data = None
        self.provider_data = provider_data or {}
        if user:
            self.provider_data["__authenticated_user"] = user

        self.token: contextvars.Token[dict[str, Any] | None] | None = None

    def __enter__(self) -> None:
        # Save the current value and set the new one
        self.token = PROVIDER_DATA_VAR.set(self.provider_data)

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        # Restore the previous value
        if self.token is not None:
            PROVIDER_DATA_VAR.reset(self.token)


class NeedsRequestProviderData:
    """Mixin for providers that require per-request provider data from request headers."""

    __provider_spec__: "ProviderSpec"

    def get_request_provider_data(self, quiet: bool = False) -> Any:
        spec = self.__provider_spec__
        if not spec:
            raise ValueError(f"Provider spec not set on {self.__class__}")

        provider_type = spec.provider_type
        validator_class = spec.provider_data_validator
        if not validator_class:
            raise ValueError(f"Provider {provider_type} does not have a validator")

        val = PROVIDER_DATA_VAR.get()
        if not val:
            return None

        validator = instantiate_class_type(validator_class)
        try:
            provider_data = validator(**val)
            return provider_data
        except Exception as e:
            # quiet=True for providers where a missing per-request key is a normal
            # condition (e.g. web search backends, which fall back to their config
            # key) rather than a misconfiguration to flag on every request.
            if not quiet:
                log.error("Error parsing provider data", error=str(e))
            return None


def parse_request_provider_data(headers: dict[str, str]) -> dict[str, Any] | None:
    """Parse provider data from request headers"""
    keys = [
        "X-OGX-Provider-Data",
        "x-ogx-provider-data",
    ]
    val = None
    for key in keys:
        val = headers.get(key, None)
        if val:
            break

    if not val:
        return None

    try:
        parsed = json.loads(val)
    except json.JSONDecodeError:
        log.error("Provider data not encoded as a JSON object!")
        return None

    if parsed is None:
        return None

    if not isinstance(parsed, dict):
        log.error("Provider data must be encoded as a JSON object")
        return None

    reserved_keys = {"__authenticated_user"}
    for key in reserved_keys:
        if key in parsed:
            log.warning("Stripping reserved key from provider data", key=key)
            del parsed[key]

    return cast(dict[str, Any], parsed)


def stamp_test_id_into_headers(headers: MutableMapping[str, str]) -> None:
    """Stamp the active test's ID into `headers`'s provider-data value, in place.

    Shared by real HTTP requests (api_recorder.py's _inject_test_id, used for server mode
    and any other real-HTTP client) and the in-process library-client call paths
    (library_client.py), so the parse/merge logic for the header can't drift between the
    two -- only how each caller reaches the request's headers and its own mode gating (if
    any) differ. Reuses parse_request_provider_data()'s handling of a missing, invalid-JSON,
    or non-object existing header, since that's what a downstream
    request_provider_data_context() call does with this same header anyway.

    A no-op outside an active test context.
    """
    from ogx.core.testing_context import get_test_context  # deferred: that module imports this one

    test_id = get_test_context()
    if not test_id:
        return

    provider_data = parse_request_provider_data(dict(headers)) or {}
    provider_data["__test_id"] = test_id

    existing_key = next((key for key in ("X-OGX-Provider-Data", "x-ogx-provider-data") if key in headers), None)
    headers[existing_key or "X-OGX-Provider-Data"] = json.dumps(provider_data)


def request_provider_data_context(headers: dict[str, str], user: User | None = None) -> AbstractContextManager[None]:
    """Context manager that sets request provider data from headers and user for the duration of the context"""
    provider_data = parse_request_provider_data(headers)
    if user is None and provider_data is not None:
        user = _test_authenticated_user_from_provider_data(provider_data)
    return RequestProviderDataContext(provider_data, user)


def _test_authenticated_user_from_provider_data(provider_data: dict[str, Any]) -> User | None:
    if not os.environ.get("OGX_TEST_INFERENCE_MODE"):
        return None

    raw_user = provider_data.get("__test_authenticated_user")
    if raw_user is None:
        return None
    if isinstance(raw_user, User):
        return raw_user
    if not isinstance(raw_user, dict):
        log.warning("Ignoring invalid test authenticated user provider data")
        return None

    try:
        return User(raw_user["principal"], raw_user.get("attributes"))
    except (KeyError, TypeError, ValueError) as e:
        log.warning("Ignoring invalid test authenticated user provider data", error=str(e))
        return None


def get_authenticated_user() -> User | None:
    """Helper to retrieve auth attributes from the provider data context"""
    provider_data = PROVIDER_DATA_VAR.get()
    if not provider_data:
        return None
    return provider_data.get("__authenticated_user")


def user_from_scope(scope: Scope) -> User | None:
    """Create a User object from ASGI scope data (set by authentication middleware)"""
    user_attributes = scope.get("user_attributes", {})
    principal = scope.get("principal", "")

    # auth not enabled
    if not principal and not user_attributes:
        return None

    tenant_id = scope.get("tenant_id")
    return User(principal=principal, attributes=user_attributes, tenant_id=tenant_id)
