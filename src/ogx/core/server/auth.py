# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.


import httpx2
from starlette.types import ASGIApp, Receive, Scope, Send

from ogx.core.access_control.datatypes import RouteAccessRule
from ogx.core.access_control.route_access import is_route_allowed
from ogx.core.datatypes import AuthenticationConfig, TenancyConfig, TenancyMode
from ogx.core.request_headers import user_from_scope
from ogx.core.server.auth_providers import create_auth_provider
from ogx.core.server.routes import (
    RouteImpls,
    build_route_impls_from_routes,
    find_matching_route,
)
from ogx.log import get_logger
from ogx_api.common.errors import (
    AuthServiceUnavailableError,
    OpenAIErrorResponse,
    TokenValidationError,
    UntrustedProxyError,
)

logger = get_logger(name=__name__, category="core::auth")


class AuthenticationMiddleware:
    """Middleware that authenticates requests using configured authentication provider.

    This middleware:
    1. Extracts the Bearer token from the Authorization header
    2. Uses the configured auth provider to validate the token
    3. Extracts user attributes from the provider's response
    4. Makes these attributes available to the route handlers for access control

    Unauthenticated Access:
    Endpoints can opt out of authentication by setting openapi_extra={PUBLIC_ROUTE_KEY: True}
    on their FastAPI route. This is typically used for operational endpoints like /health
    and /version to support monitoring, load balancers, and observability tools.

    The middleware supports multiple authentication providers through the AuthProvider interface:
    - Kubernetes: Validates tokens against the Kubernetes API server
    - Custom: Validates tokens against a custom endpoint

    Authentication Request Format for Custom Auth Provider:
    ```json
    {
        "api_key": "the-api-key-extracted-from-auth-header",
        "request": {
            "path": "/models/list",
            "headers": {
                "content-type": "application/json",
                "user-agent": "..."
                // All headers except Authorization
            },
            "params": {
                "limit": ["100"],
                "offset": ["0"]
                // Query parameters as key -> list of values
            }
        }
    }
    ```

    Expected Auth Endpoint Response Format:
    ```json
    {
        "access_attributes": {    // Structured attribute format
            "roles": ["admin", "user"],
            "teams": ["ml-team", "nlp-team"],
            "projects": ["llama-3", "project-x"],
            "namespaces": ["research"]
        },
        "message": "Optional message about auth result"
    }
    ```

    Token Validation:
    Each provider implements its own token validation logic:
    - Kubernetes: Uses TokenReview API to validate service account tokens
    - Custom: Sends token to custom endpoint for validation

    Attribute-Based Access Control:
    The attributes returned by the auth provider are used to determine which
    resources the user can access. Resources can specify required attributes
    using the access_attributes field. For a user to access a resource:

    1. All attribute categories specified in the resource must be present in the user's attributes
    2. For each category, the user must have at least one matching value

    If the auth provider doesn't return any attributes, the user will only be able to
    access resources that don't have access_attributes defined.
    """

    def __init__(self, app: ASGIApp, auth_config: AuthenticationConfig) -> None:
        self.app = app
        self.auth_provider = create_auth_provider(auth_config)
        self._route_impls: RouteImpls | None = None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        # Authenticate both HTTP requests and WebSocket handshakes. WebSocket
        # connections carry their bearer token in the handshake headers just like
        # HTTP, but skip this middleware unless we handle the "websocket" scope
        # type explicitly (otherwise they reach the app unauthenticated).
        if scope["type"] in ("http", "websocket"):
            is_websocket = scope["type"] == "websocket"
            # Find the route and check if authentication is required
            path = scope.get("path", "")
            method = scope.get("method", "GET")

            if self._route_impls is None:
                top_app = scope.get("app")
                assert top_app is not None, "scope must contain the FastAPI app under the 'app' key"
                self._route_impls = build_route_impls_from_routes(top_app.router.routes)

            # WebSocket routes are not part of the generated webmethod table, so
            # the require_authentication opt-out only applies to HTTP routes.
            webmethod = None
            if not is_websocket:
                try:
                    _, _, _, webmethod = find_matching_route(method, path, self._route_impls)
                except ValueError:
                    # If no matching endpoint is found, pass here to run auth anyways
                    pass

                # If webmethod explicitly sets require_authentication=False, allow without auth
                if webmethod and webmethod.require_authentication is False:
                    logger.debug("Allowing unauthenticated access to endpoint", path=path)
                    return await self.app(scope, receive, send)

            # Handle authentication
            if self.auth_provider.requires_http_bearer:
                headers = dict(scope.get("headers", []))
                auth_header = headers.get(b"authorization", b"").decode()

                if not auth_header:
                    error_msg = self.auth_provider.get_auth_error_message(scope)
                    return await self._send_auth_error(send, error_msg, is_websocket=is_websocket)

                # The auth scheme name is case-insensitive (RFC 9110 section 11.1),
                # so "bearer" and "BEARER" are as valid as "Bearer".
                scheme, separator, token = auth_header.partition(" ")
                if not separator or scheme.lower() != "bearer":
                    return await self._send_auth_error(
                        send, "Invalid Authorization header format", is_websocket=is_websocket
                    )
            else:
                token = ""

            # Validate token and get access attributes
            try:
                validation_result = await self.auth_provider.validate_token(token, scope)
            except UntrustedProxyError as e:
                logger.warning("Untrusted proxy rejected", error=str(e))
                return await self._send_auth_error(send, str(e), status=403, is_websocket=is_websocket)
            except AuthServiceUnavailableError as e:
                logger.warning("Authentication service unavailable", error=str(e))
                return await self._send_auth_error(send, str(e), status=503, is_websocket=is_websocket)
            except httpx2.TimeoutException:
                logger.warning("Authentication request timed out")
                return await self._send_auth_error(
                    send, "Authentication service timeout", status=503, is_websocket=is_websocket
                )
            except TokenValidationError as e:
                logger.warning("Token validation failed", error=str(e))
                return await self._send_auth_error(send, str(e), is_websocket=is_websocket)
            except ValueError as e:
                logger.warning("Authentication error", error=str(e))
                return await self._send_auth_error(send, str(e), is_websocket=is_websocket)
            except Exception:
                logger.exception("Error during authentication")
                return await self._send_auth_error(send, "Authentication service error", is_websocket=is_websocket)

            # Store the client ID in the request scope for downstream use
            # (e.g., access control, logging, per-client context).
            scope["authenticated_client_id"] = token or validation_result.principal

            # Store attributes in request scope
            scope["principal"] = validation_result.principal
            if validation_result.attributes:
                scope["user_attributes"] = validation_result.attributes
            if validation_result.tenant_id:
                scope["tenant_id"] = validation_result.tenant_id
            logger.debug(
                "Authentication successful: with attributes",
                principal=validation_result.principal,
                attributes_count=len(validation_result.attributes) if validation_result.attributes else 0,
                tenant_id=validation_result.tenant_id,
            )

        return await self.app(scope, receive, send)

    async def _send_auth_error(self, send: Send, message: str, status: int = 401, is_websocket: bool = False) -> None:
        if is_websocket:
            # Reject the handshake before it is accepted. 4401 is the WebSocket
            # convention for "unauthorized" (4000-4999 is the app-defined range).
            await send({"type": "websocket.close", "code": 4401})
            return
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [[b"content-type", b"application/json"]],
            }
        )
        error_msg = OpenAIErrorResponse.from_message(message).to_bytes()
        await send({"type": "http.response.body", "body": error_msg})


class RouteAuthorizationMiddleware:
    """Middleware that enforces route-level access control.

    This middleware runs after authentication and checks if the authenticated user
    has permission to access the requested API route based on route_policy rules.

    """

    def __init__(self, app: ASGIApp, route_policy: list[RouteAccessRule]) -> None:
        self.app = app
        self.route_policy = route_policy

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        # Authorize HTTP requests and WebSocket handshakes; everything else
        # (e.g. lifespan) passes through untouched.
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)

        # If no route policy configured, allow all routes (backward compatible)
        if not self.route_policy:
            return await self.app(scope, receive, send)

        is_websocket = scope["type"] == "websocket"
        route = scope.get("path", "")
        # Normalize route: remove trailing slash (except for root "/")
        if route != "/" and route.endswith("/"):
            route = route.rstrip("/")

        # Get authenticated user from scope (set by AuthenticationMiddleware if present)
        user = user_from_scope(scope)

        # Check if user has permission to access this route. Delegates to the same
        # evaluation used outside the HTTP layer (see access_control.route_access)
        # so a route forbidden here can't be reached indirectly, e.g. through
        # in-process background processing.
        if not is_route_allowed(route, user, self.route_policy):
            return await self._send_error(
                send,
                f"Access denied: insufficient permissions for route {route}",
                status=403,
                is_websocket=is_websocket,
            )

        return await self.app(scope, receive, send)

    async def _send_error(self, send: Send, message: str, status: int = 403, is_websocket: bool = False) -> None:
        """Send an error response."""
        if is_websocket:
            # 4403 mirrors the HTTP 403 forbidden in the app-defined close range.
            await send({"type": "websocket.close", "code": 4403})
            return
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [[b"content-type", b"application/json"]],
            }
        )
        error_msg = OpenAIErrorResponse.from_message(message).to_bytes()
        await send({"type": "http.response.body", "body": error_msg})


class TenancyMiddleware:
    """Middleware that enforces tenancy mode after authentication.

    In disabled mode, this is a no-op passthrough.
    In single mode, overrides tenant_id to default_tenant_id on every request.
    In multi mode, rejects requests that have no tenant_id after auth resolution.
    """

    def __init__(self, app: ASGIApp, tenancy_config: TenancyConfig) -> None:
        self.app = app
        self.tenancy_config = tenancy_config
        self._route_impls: RouteImpls | None = None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)

        if self.tenancy_config.mode == TenancyMode.DISABLED:
            return await self.app(scope, receive, send)

        is_websocket = scope["type"] == "websocket"
        if not is_websocket and self._is_public_route(scope):
            return await self.app(scope, receive, send)

        if self.tenancy_config.mode == TenancyMode.SINGLE:
            scope["tenant_id"] = self.tenancy_config.default_tenant_id
            if not scope.get("principal"):
                scope["principal"] = "system"
        elif self.tenancy_config.mode == TenancyMode.MULTI:
            if not scope.get("tenant_id"):
                return await self._send_error(
                    send,
                    "Tenant context required but not resolved from authentication",
                    is_websocket=is_websocket,
                )

        return await self.app(scope, receive, send)

    def _is_public_route(self, scope: Scope) -> bool:
        if self._route_impls is None:
            top_app = scope.get("app")
            assert top_app is not None, "scope must contain the FastAPI app under the 'app' key"
            self._route_impls = build_route_impls_from_routes(top_app.router.routes)

        path = scope.get("path", "")
        method = scope.get("method", "GET")
        try:
            _, _, _, webmethod = find_matching_route(method, path, self._route_impls)
        except ValueError:
            return False
        return webmethod.require_authentication is False

    async def _send_error(self, send: Send, message: str, is_websocket: bool = False) -> None:
        if is_websocket:
            await send({"type": "websocket.close", "code": 4401})
            return
        await send(
            {
                "type": "http.response.start",
                "status": 401,
                "headers": [[b"content-type", b"application/json"]],
            }
        )
        error_msg = OpenAIErrorResponse.from_message(message).to_bytes()
        await send({"type": "http.response.body", "body": error_msg})
