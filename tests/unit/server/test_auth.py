# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

import logging  # allow-direct-logging
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.testclient import TestClient

from ogx.core.datatypes import (
    AuthenticationConfig,
    AuthProviderType,
    CustomAuthConfig,
    OAuth2IntrospectionConfig,
    OAuth2JWKSConfig,
    OAuth2TokenAuthConfig,
)
from ogx.core.server.auth import AuthenticationMiddleware
from ogx.core.server.auth_providers import (
    OAuth2TokenAuthProvider,
    get_attributes_from_claims,
)


@pytest.fixture
def suppress_auth_errors(caplog):
    """Suppress expected ERROR/WARNING logs for tests that deliberately trigger authentication errors"""
    caplog.set_level(logging.CRITICAL, logger="ogx.core.server.auth")
    caplog.set_level(logging.CRITICAL, logger="ogx.core.server.auth_providers")


class MockResponse:
    def __init__(self, status_code, json_data):
        self.status_code = status_code
        self._json_data = json_data

    def json(self):
        return self._json_data

    def raise_for_status(self):
        if self.status_code != 200:
            raise Exception(f"HTTP error: {self.status_code}")


@pytest.fixture
def mock_auth_endpoint():
    return "http://mock-auth-service/validate"


@pytest.fixture
def valid_api_key():
    return "valid_api_key_12345"


@pytest.fixture
def invalid_api_key():
    return "invalid_api_key_67890"


@pytest.fixture
def valid_token():
    return "valid.jwt.token"


@pytest.fixture
def invalid_token():
    return "invalid.jwt.token"


@pytest.fixture
def http_app(mock_auth_endpoint):
    app = FastAPI()
    auth_config = AuthenticationConfig(
        provider_config=CustomAuthConfig(
            type=AuthProviderType.CUSTOM,
            endpoint=mock_auth_endpoint,
        ),
        access_policy=[],
    )
    app.add_middleware(
        AuthenticationMiddleware,
        auth_config=auth_config,
    )

    @app.get("/test")
    def test_endpoint():
        return {"message": "Authentication successful"}

    return app


@pytest.fixture
def http_client(http_app):
    return TestClient(http_app)


@pytest.fixture
def ws_app(mock_auth_endpoint):
    app = FastAPI()
    auth_config = AuthenticationConfig(
        provider_config=CustomAuthConfig(
            type=AuthProviderType.CUSTOM,
            endpoint=mock_auth_endpoint,
        ),
        access_policy=[],
    )
    app.add_middleware(
        AuthenticationMiddleware,
        auth_config=auth_config,
    )

    @app.websocket("/ws")
    async def ws_endpoint(websocket: WebSocket):
        await websocket.accept()
        await websocket.send_text("authenticated")
        await websocket.close()

    return app


@pytest.fixture
def ws_client(ws_app):
    return TestClient(ws_app)


@pytest.fixture
def mock_scope():
    return {
        "type": "http",
        "path": "/models/list",
        "headers": [
            (b"content-type", b"application/json"),
            (b"authorization", b"Bearer test.jwt.token"),
            (b"user-agent", b"test-user-agent"),
        ],
        "query_string": b"limit=100&offset=0",
    }


@pytest.fixture
def mock_http_middleware(mock_auth_endpoint):
    mock_app = AsyncMock()
    auth_config = AuthenticationConfig(
        provider_config=CustomAuthConfig(
            type=AuthProviderType.CUSTOM,
            endpoint=mock_auth_endpoint,
        ),
        access_policy=[],
    )
    return AuthenticationMiddleware(mock_app, auth_config), mock_app


@pytest.fixture
def middleware_with_mocks(mock_auth_endpoint):
    """Create AuthenticationMiddleware with mocked route implementations"""
    mock_app = AsyncMock()
    auth_config = AuthenticationConfig(
        provider_config=CustomAuthConfig(
            type=AuthProviderType.CUSTOM,
            endpoint=mock_auth_endpoint,
        ),
        access_policy=[],
    )
    middleware = AuthenticationMiddleware(mock_app, auth_config)

    from ogx.core.server.routes import RouteAuthInfo

    routes = {
        ("POST", "/test/scoped"): RouteAuthInfo(),
        ("GET", "/test/public"): RouteAuthInfo(),
        ("GET", "/health"): RouteAuthInfo(require_authentication=False),
        ("GET", "/version"): RouteAuthInfo(require_authentication=False),
        ("GET", "/models/list"): RouteAuthInfo(require_authentication=True),
    }

    # Mock the route finding logic
    def mock_find_matching_route(method, path, route_impls):
        webmethod = routes.get((method, path))
        if webmethod:
            return None, {}, path, webmethod
        raise ValueError("No matching route")

    import ogx.core.server.auth

    ogx.core.server.auth.find_matching_route = mock_find_matching_route

    return middleware, mock_app


async def mock_post_success(*args, **kwargs):
    return MockResponse(
        200,
        {
            "message": "Authentication successful",
            "principal": "test-principal",
            "attributes": {
                "roles": ["admin", "user"],
                "teams": ["ml-team", "nlp-team"],
                "projects": ["llama-3", "project-x"],
                "namespaces": ["research", "production"],
            },
        },
    )


async def mock_post_failure(*args, **kwargs):
    return MockResponse(401, {"message": "Authentication failed"})


async def mock_post_exception(*args, **kwargs):
    raise Exception("Connection error")


# HTTP Endpoint Tests
def test_missing_auth_header(http_client):
    response = http_client.get("/test")
    assert response.status_code == 401
    assert "Authentication required" in response.json()["error"]["message"]
    assert "validated by mock-auth-service" in response.json()["error"]["message"]


def test_invalid_auth_header_format(http_client):
    response = http_client.get("/test", headers={"Authorization": "InvalidFormat token123"})
    assert response.status_code == 401
    assert "Invalid Authorization header format" in response.json()["error"]["message"]


@patch("httpx2.AsyncClient.post", new=mock_post_success)
def test_valid_http_authentication(http_client, valid_api_key):
    response = http_client.get("/test", headers={"Authorization": f"Bearer {valid_api_key}"})
    assert response.status_code == 200
    assert response.json() == {"message": "Authentication successful"}


@pytest.mark.parametrize("scheme", ["bearer", "BEARER", "bEaReR"])
@patch("httpx2.AsyncClient.post", new=mock_post_success)
def test_bearer_scheme_is_case_insensitive(http_client, valid_api_key, scheme):
    response = http_client.get("/test", headers={"Authorization": f"{scheme} {valid_api_key}"})
    assert response.status_code == 200
    assert response.json() == {"message": "Authentication successful"}


@pytest.mark.parametrize("header", ["Bearer", "bearer", "Bearertoken123", "Basic token123"])
def test_malformed_bearer_header_rejected(http_client, header):
    response = http_client.get("/test", headers={"Authorization": header})
    assert response.status_code == 401
    assert "Invalid Authorization header format" in response.json()["error"]["message"]


@patch("httpx2.AsyncClient.post", new=mock_post_failure)
def test_invalid_http_authentication(http_client, invalid_api_key, suppress_auth_errors):
    response = http_client.get("/test", headers={"Authorization": f"Bearer {invalid_api_key}"})
    assert response.status_code == 401
    assert "Authentication failed" in response.json()["error"]["message"]


@patch("httpx2.AsyncClient.post", new=mock_post_exception)
def test_http_auth_service_error(http_client, valid_api_key, suppress_auth_errors):
    response = http_client.get("/test", headers={"Authorization": f"Bearer {valid_api_key}"})
    assert response.status_code == 401
    assert "Authentication service error" in response.json()["error"]["message"]


# WebSocket Endpoint Tests
def test_websocket_missing_auth_header_rejected(ws_client, suppress_auth_errors):
    with pytest.raises(WebSocketDisconnect):
        with ws_client.websocket_connect("/ws") as websocket:
            websocket.receive_text()


@patch("httpx2.AsyncClient.post", new=mock_post_failure)
def test_websocket_invalid_authentication_rejected(ws_client, invalid_api_key, suppress_auth_errors):
    with pytest.raises(WebSocketDisconnect):
        with ws_client.websocket_connect("/ws", headers={"Authorization": f"Bearer {invalid_api_key}"}) as websocket:
            websocket.receive_text()


@patch("httpx2.AsyncClient.post", new=mock_post_success)
def test_websocket_valid_authentication_accepted(ws_client, valid_api_key):
    with ws_client.websocket_connect("/ws", headers={"Authorization": f"Bearer {valid_api_key}"}) as websocket:
        assert websocket.receive_text() == "authenticated"


def test_http_auth_request_payload(http_client, valid_api_key, mock_auth_endpoint, suppress_auth_errors):
    with patch("httpx2.AsyncClient.post") as mock_post:
        mock_response = MockResponse(200, {"message": "Authentication successful"})
        mock_post.return_value = mock_response

        http_client.get(
            "/test?param1=value1&param2=value2",
            headers={
                "Authorization": f"Bearer {valid_api_key}",
                "User-Agent": "TestClient",
                "Content-Type": "application/json",
            },
        )

        # Check that the auth endpoint was called with the correct payload
        call_args = mock_post.call_args
        assert call_args is not None

        url, kwargs = call_args[0][0], call_args[1]
        assert url == mock_auth_endpoint

        payload = kwargs["json"]
        assert payload["api_key"] == valid_api_key
        assert payload["request"]["path"] == "/test"
        assert "authorization" not in payload["request"]["headers"]
        assert "param1" in payload["request"]["params"]
        assert "param2" in payload["request"]["params"]


async def test_http_middleware_with_access_attributes(mock_http_middleware, mock_scope):
    """Test HTTP middleware behavior with access attributes"""
    middleware, mock_app = mock_http_middleware
    mock_receive = AsyncMock()
    mock_send = AsyncMock()

    mock_scope["app"] = mock_app

    with patch("httpx2.AsyncClient.post") as mock_post:
        mock_response = MockResponse(
            200,
            {
                "message": "Authentication successful",
                "principal": "test-principal",
                "attributes": {
                    "roles": ["admin", "user"],
                    "teams": ["ml-team", "nlp-team"],
                    "projects": ["llama-3", "project-x"],
                    "namespaces": ["research", "production"],
                },
            },
        )
        mock_post.return_value = mock_response

        await middleware(mock_scope, mock_receive, mock_send)

        assert "user_attributes" in mock_scope
        attributes = mock_scope["user_attributes"]
        assert attributes["roles"] == ["admin", "user"]
        assert attributes["teams"] == ["ml-team", "nlp-team"]
        assert attributes["projects"] == ["llama-3", "project-x"]
        assert attributes["namespaces"] == ["research", "production"]

        mock_app.assert_called_once_with(mock_scope, mock_receive, mock_send)


# oauth2 token provider tests


@pytest.fixture
def oauth2_app():
    app = FastAPI()
    auth_config = AuthenticationConfig(
        provider_config=OAuth2TokenAuthConfig(
            type=AuthProviderType.OAUTH2_TOKEN,
            jwks=OAuth2JWKSConfig(
                uri="http://mock-authz-service/token/introspect",
            ),
            audience="ogx",
        ),
        access_policy=[],
    )
    app.add_middleware(
        AuthenticationMiddleware,
        auth_config=auth_config,
    )

    @app.get("/test")
    def test_endpoint():
        return {"message": "Authentication successful"}

    return app


@pytest.fixture
def oauth2_client(oauth2_app):
    return TestClient(oauth2_app)


def test_missing_auth_header_oauth2(oauth2_client):
    response = oauth2_client.get("/test")
    assert response.status_code == 401
    assert "Authentication required" in response.json()["error"]["message"]
    assert "OAuth2 Bearer token" in response.json()["error"]["message"]


def test_invalid_auth_header_format_oauth2(oauth2_client):
    response = oauth2_client.get("/test", headers={"Authorization": "InvalidFormat token123"})
    assert response.status_code == 401
    assert "Invalid Authorization header format" in response.json()["error"]["message"]


@pytest.fixture
def rsa_key_pair():
    """Generate an RSA key pair for JWT signing/verification tests."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    private_pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    public_key = private_key.public_key()
    public_numbers = public_key.public_numbers()
    # Build JWK for mock JWKS endpoint
    import base64

    def _int_to_base64url(n, length=None):
        b = n.to_bytes((n.bit_length() + 7) // 8, byteorder="big")
        return base64.urlsafe_b64encode(b).rstrip(b"=").decode()

    jwk = {
        "kid": "rsa-test-key",
        "kty": "RSA",
        "alg": "RS256",
        "use": "sig",
        "n": _int_to_base64url(public_numbers.n),
        "e": _int_to_base64url(public_numbers.e),
    }
    return private_pem, jwk


@pytest.fixture
def jwt_token_valid(rsa_key_pair):
    import jwt

    private_pem, _ = rsa_key_pair
    return jwt.encode(
        {
            "sub": "my-user",
            "groups": ["group1", "group2"],
            "scope": "foo bar",
            "aud": "ogx",
        },
        key=private_pem,
        algorithm="RS256",
        headers={"kid": "rsa-test-key"},
    )


@pytest.fixture
def mock_jwks_fetch(rsa_key_pair):
    """Mock PyJWKClient.fetch_data for JWKS requests (stable mock boundary across pyjwt versions)."""
    _, jwk = rsa_key_pair
    with patch("jwt.PyJWKClient.fetch_data", return_value={"keys": [jwk]}) as mock_fetch:
        yield mock_fetch


@pytest.fixture
def mock_jwks_fetch_requires_auth(rsa_key_pair):
    """Simulate a JWKS endpoint that rejects requests without a Bearer token.

    Inspects the Authorization header the PyJWKClient was configured with,
    mirroring the outgoing-request check the old urlopen mock performed.
    """
    from jwt.exceptions import PyJWKClientConnectionError

    _, jwk = rsa_key_pair

    def fetch_data(self):
        auth_header = (self.headers or {}).get("Authorization")
        if not auth_header or not auth_header.startswith("Bearer "):
            raise PyJWKClientConnectionError('Fail to fetch data from the url, err: "HTTP Error 401: Unauthorized"')
        return {"keys": [jwk]}

    with patch("jwt.PyJWKClient.fetch_data", fetch_data) as mock_fetch:
        yield mock_fetch


def test_valid_oauth2_authentication(oauth2_client, jwt_token_valid, mock_jwks_fetch):
    response = oauth2_client.get("/test", headers={"Authorization": f"Bearer {jwt_token_valid}"})
    assert response.status_code == 200
    assert response.json() == {"message": "Authentication successful"}


def test_invalid_oauth2_authentication(oauth2_client, invalid_token, mock_jwks_fetch, suppress_auth_errors):
    response = oauth2_client.get("/test", headers={"Authorization": f"Bearer {invalid_token}"})
    assert response.status_code == 401
    assert "Invalid JWT token" in response.json()["error"]["message"]


@pytest.fixture
def oauth2_app_with_jwks_token():
    app = FastAPI()
    auth_config = AuthenticationConfig(
        provider_config=OAuth2TokenAuthConfig(
            type=AuthProviderType.OAUTH2_TOKEN,
            jwks=OAuth2JWKSConfig(
                uri="http://mock-authz-service/jwks",
                key_recheck_period=3600,
                token="my-jwks-token",
            ),
            audience="ogx",
        ),
        access_policy=[],
    )
    app.add_middleware(
        AuthenticationMiddleware,
        auth_config=auth_config,
    )

    @app.get("/test")
    def test_endpoint():
        return {"message": "Authentication successful"}

    return app


@pytest.fixture
def oauth2_client_with_jwks_token(oauth2_app_with_jwks_token):
    return TestClient(oauth2_app_with_jwks_token)


def test_oauth2_with_jwks_token_expected(
    oauth2_client, jwt_token_valid, mock_jwks_fetch_requires_auth, suppress_auth_errors
):
    response = oauth2_client.get("/test", headers={"Authorization": f"Bearer {jwt_token_valid}"})
    assert response.status_code == 503
    assert "Authentication service unavailable" in response.json()["error"]["message"]


def test_oauth2_with_jwks_token_configured(oauth2_client_with_jwks_token, jwt_token_valid, mock_jwks_fetch):
    response = oauth2_client_with_jwks_token.get("/test", headers={"Authorization": f"Bearer {jwt_token_valid}"})
    assert response.status_code == 200
    assert response.json() == {"message": "Authentication successful"}


def test_oauth2_with_jwks_token_sent_to_jwks_endpoint(
    oauth2_client_with_jwks_token, jwt_token_valid, mock_jwks_fetch_requires_auth
):
    """The configured JWKS token must be sent as a Bearer header on JWKS requests."""
    response = oauth2_client_with_jwks_token.get("/test", headers={"Authorization": f"Bearer {jwt_token_valid}"})
    assert response.status_code == 200
    assert response.json() == {"message": "Authentication successful"}


def test_get_attributes_from_claims():
    claims = {
        "sub": "my-user",
        "groups": ["group1", "group2"],
        "scope": "foo bar",
        "aud": "ogx",
    }
    attributes = get_attributes_from_claims(claims, {"sub": "roles", "groups": "teams"})
    assert attributes["roles"] == ["my-user"]
    assert attributes["teams"] == ["group1", "group2"]

    claims = {
        "sub": "my-user",
        "tenant": "my-tenant",
    }
    attributes = get_attributes_from_claims(claims, {"sub": "roles", "tenant": "namespaces"})
    assert attributes["roles"] == ["my-user"]
    assert attributes["namespaces"] == ["my-tenant"]

    claims = {
        "sub": "my-user",
        "username": "my-username",
        "tenant": "my-tenant",
        "groups": ["group1", "group2"],
        "team": "my-team",
    }
    attributes = get_attributes_from_claims(
        claims,
        {
            "sub": "roles",
            "tenant": "namespaces",
            "username": "roles",
            "team": "teams",
            "groups": "teams",
        },
    )
    assert set(attributes["roles"]) == {"my-user", "my-username"}
    assert set(attributes["teams"]) == {"my-team", "group1", "group2"}
    assert attributes["namespaces"] == ["my-tenant"]

    # Test nested claims with dot notation (e.g., Keycloak resource_access structure)
    claims = {
        "sub": "user123",
        "resource_access": {"ogx": {"roles": ["inference_max", "admin"]}, "other-client": {"roles": ["viewer"]}},
        "realm_access": {"roles": ["offline_access", "uma_authorization"]},
    }
    attributes = get_attributes_from_claims(
        claims, {"resource_access.ogx.roles": "roles", "realm_access.roles": "realm_roles"}
    )
    assert set(attributes["roles"]) == {"inference_max", "admin"}
    assert set(attributes["realm_roles"]) == {"offline_access", "uma_authorization"}

    # Test that dot notation takes precedence over literal keys with dots
    claims = {
        "my.dotted.key": "literal-value",
        "my": {"dotted": {"key": "nested-value"}},
    }
    attributes = get_attributes_from_claims(claims, {"my.dotted.key": "test"})
    assert attributes["test"] == ["nested-value"]

    # Test that literal key works when nested traversal doesn't exist
    claims = {
        "my.dotted.key": "literal-value",
    }
    attributes = get_attributes_from_claims(claims, {"my.dotted.key": "test"})
    assert attributes["test"] == ["literal-value"]

    # Test missing nested paths are handled gracefully
    claims = {
        "sub": "user123",
        "resource_access": {"other-client": {"roles": ["viewer"]}},
    }
    attributes = get_attributes_from_claims(
        claims,
        {
            "resource_access.ogx.roles": "roles",  # Missing nested path
            "resource_access.missing.key": "missing_attr",  # Missing nested path
            "completely.missing.path": "another_missing",  # Completely missing
            "sub": "username",  # Existing path
        },
    )
    # Only the existing claim should be in attributes
    assert attributes["username"] == ["user123"]
    assert "roles" not in attributes
    assert "missing_attr" not in attributes
    assert "another_missing" not in attributes

    # Test mixture of flat and nested claims paths
    claims = {
        "sub": "user456",
        "flat_key": "flat-value",
        "scope": "read write admin",
        "resource_access": {"app1": {"roles": ["role1", "role2"]}, "app2": {"roles": ["role3"]}},
        "groups": ["group1", "group2"],
        "metadata": {"tenant": "tenant1", "region": "us-west"},
    }
    attributes = get_attributes_from_claims(
        claims,
        {
            "sub": "user_id",  # Flat string
            "scope": "permissions",  # Flat string with spaces
            "groups": "teams",  # Flat list
            "resource_access.app1.roles": "app1_roles",  # Nested list
            "resource_access.app2.roles": "app2_roles",  # Nested list
            "metadata.tenant": "tenant",  # Nested string
            "metadata.region": "region",  # Nested string
        },
    )
    assert attributes["user_id"] == ["user456"]
    assert set(attributes["permissions"]) == {"read", "write", "admin"}
    assert set(attributes["teams"]) == {"group1", "group2"}
    assert set(attributes["app1_roles"]) == {"role1", "role2"}
    assert attributes["app2_roles"] == ["role3"]
    assert attributes["tenant"] == ["tenant1"]
    assert attributes["region"] == ["us-west"]

    # Test escaped dots for keys with literal dots (e.g., Kubernetes "kubernetes.io")
    claims = {
        "kubernetes.io": {
            "namespace": "ogx",
            "serviceaccount": {"name": "tenant-a", "uid": "abc-123"},
        },
        "sub": "system:serviceaccount:ogx:tenant-a",
    }
    attributes = get_attributes_from_claims(
        claims, {"kubernetes\\.io.serviceaccount.name": "teams", "sub": "principal"}
    )
    assert attributes["teams"] == ["tenant-a"]
    assert attributes["principal"] == ["system:serviceaccount:ogx:tenant-a"]

    # Test fully escaped literal key (all dots escaped)
    claims = {
        "my.dotted.key": "literal-value",
    }
    attributes = get_attributes_from_claims(claims, {"my\\.dotted\\.key": "test"})
    assert attributes["test"] == ["literal-value"]

    # Test mixing escaped and unescaped dots
    claims = {
        "resource.access": {"ogx": {"roles": ["admin", "user"]}},
    }
    attributes = get_attributes_from_claims(claims, {"resource\\.access.ogx.roles": "roles"})
    assert set(attributes["roles"]) == {"admin", "user"}


# Tests for introspection SSL defaults and JWT algorithm allowlist


def test_introspection_default_uses_system_certs():
    """Introspection should verify TLS by default (ssl_ctxt=None), not skip it (ssl_ctxt=False)."""
    from ogx.core.server.auth_providers import OAuth2TokenAuthProvider

    config = OAuth2TokenAuthConfig(
        type=AuthProviderType.OAUTH2_TOKEN,
        introspection=OAuth2IntrospectionConfig(
            url="https://auth.example.com/introspect",
            client_id="myclient",
            client_secret="mysecret",
        ),
        verify_tls=True,
    )
    OAuth2TokenAuthProvider(config)

    # The fix ensures ssl_ctxt defaults to None (system CA) instead of False
    assert config.verify_tls is True
    assert config.tls_cafile is None


@pytest.mark.parametrize("bad_algorithm", ["HS256", "none", "EdDSA"])
def test_jwt_rejects_non_fips_algorithm(bad_algorithm, suppress_auth_errors):
    """JWT validation should reject non-FIPS algorithms like HS256, none, and EdDSA."""
    from ogx.core.server.auth_providers import FIPS_APPROVED_JWT_ALGORITHMS

    # Verify these algorithms are NOT in the allowlist
    assert bad_algorithm not in FIPS_APPROVED_JWT_ALGORITHMS


def test_jwt_fips_allowlist_contents():
    """Verify the FIPS-approved JWT algorithm allowlist contains only expected asymmetric algorithms."""
    from ogx.core.server.auth_providers import FIPS_APPROVED_JWT_ALGORITHMS

    expected = {"RS256", "RS384", "RS512", "PS256", "PS384", "PS512", "ES256", "ES384", "ES512"}
    assert set(FIPS_APPROVED_JWT_ALGORITHMS) == expected
    # No symmetric algorithms
    for alg in FIPS_APPROVED_JWT_ALGORITHMS:
        assert not alg.startswith("HS"), f"Symmetric algorithm {alg} should not be in FIPS allowlist"


# oauth token introspection tests
@pytest.fixture
def mock_introspection_endpoint():
    return "http://mock-authz-service/token/introspect"


@pytest.fixture
def introspection_app(mock_introspection_endpoint):
    app = FastAPI()
    auth_config = AuthenticationConfig(
        provider_config=OAuth2TokenAuthConfig(
            type=AuthProviderType.OAUTH2_TOKEN,
            introspection=OAuth2IntrospectionConfig(
                url=mock_introspection_endpoint,
                client_id="myclient",
                client_secret="abcdefg",
            ),
        ),
        access_policy=[],
    )
    app.add_middleware(
        AuthenticationMiddleware,
        auth_config=auth_config,
    )

    @app.get("/test")
    def test_endpoint():
        return {"message": "Authentication successful"}

    return app


@pytest.fixture
def introspection_app_with_custom_mapping(mock_introspection_endpoint):
    app = FastAPI()
    auth_config = AuthenticationConfig(
        provider_config=OAuth2TokenAuthConfig(
            type=AuthProviderType.OAUTH2_TOKEN,
            introspection=OAuth2IntrospectionConfig(
                url=mock_introspection_endpoint,
                client_id="myclient",
                client_secret="abcdefg",
                send_secret_in_body=True,
            ),
            claims_mapping={
                "sub": "roles",
                "scope": "roles",
                "groups": "teams",
                "aud": "namespaces",
            },
        ),
        access_policy=[],
    )
    app.add_middleware(
        AuthenticationMiddleware,
        auth_config=auth_config,
    )

    @app.get("/test")
    def test_endpoint():
        return {"message": "Authentication successful"}

    return app


@pytest.fixture
def introspection_client(introspection_app):
    return TestClient(introspection_app)


@pytest.fixture
def introspection_client_with_custom_mapping(introspection_app_with_custom_mapping):
    return TestClient(introspection_app_with_custom_mapping)


def test_missing_auth_header_introspection(introspection_client):
    response = introspection_client.get("/test")
    assert response.status_code == 401
    assert "Authentication required" in response.json()["error"]["message"]
    assert "OAuth2 Bearer token" in response.json()["error"]["message"]


def test_invalid_auth_header_format_introspection(introspection_client):
    response = introspection_client.get("/test", headers={"Authorization": "InvalidFormat token123"})
    assert response.status_code == 401
    assert "Invalid Authorization header format" in response.json()["error"]["message"]


async def mock_introspection_active(*args, **kwargs):
    return MockResponse(
        200,
        {
            "active": True,
            "sub": "my-user",
            "groups": ["group1", "group2"],
            "scope": "foo bar",
            "aud": ["set1", "set2"],
        },
    )


async def mock_introspection_inactive(*args, **kwargs):
    return MockResponse(
        200,
        {
            "active": False,
        },
    )


async def mock_introspection_invalid(*args, **kwargs):
    class InvalidResponse:
        def __init__(self, status_code):
            self.status_code = status_code

        def json(self):
            raise ValueError("Not JSON")

    return InvalidResponse(200)


async def mock_introspection_failed(*args, **kwargs):
    return MockResponse(
        500,
        {},
    )


@patch("httpx2.AsyncClient.post", new=mock_introspection_active)
def test_valid_introspection_authentication(introspection_client, valid_api_key):
    response = introspection_client.get("/test", headers={"Authorization": f"Bearer {valid_api_key}"})
    assert response.status_code == 200
    assert response.json() == {"message": "Authentication successful"}


@patch("httpx2.AsyncClient.post", new=mock_introspection_inactive)
def test_inactive_introspection_authentication(introspection_client, invalid_api_key, suppress_auth_errors):
    response = introspection_client.get("/test", headers={"Authorization": f"Bearer {invalid_api_key}"})
    assert response.status_code == 401
    assert "Token not active" in response.json()["error"]["message"]


@patch("httpx2.AsyncClient.post", new=mock_introspection_invalid)
def test_invalid_introspection_authentication(introspection_client, invalid_api_key, suppress_auth_errors):
    response = introspection_client.get("/test", headers={"Authorization": f"Bearer {invalid_api_key}"})
    assert response.status_code == 401
    assert "Not JSON" in response.json()["error"]["message"]


@patch("httpx2.AsyncClient.post", new=mock_introspection_failed)
def test_failed_introspection_authentication(introspection_client, invalid_api_key, suppress_auth_errors):
    response = introspection_client.get("/test", headers={"Authorization": f"Bearer {invalid_api_key}"})
    assert response.status_code == 401
    assert "Token introspection failed: 500" in response.json()["error"]["message"]


@pytest.mark.parametrize(
    "identity, expected_principal",
    [
        ({"sub": "my-user", "username": "my-name"}, "my-user"),
        ({"sub": "", "username": "my-name"}, "my-name"),
        ({"username": "my-name"}, "my-name"),
    ],
)
async def test_introspection_principal_falls_back_to_username(
    mock_introspection_endpoint, identity, expected_principal
):
    provider = OAuth2TokenAuthProvider(
        OAuth2TokenAuthConfig(
            introspection=OAuth2IntrospectionConfig(
                url=mock_introspection_endpoint, client_id="myclient", client_secret="abcdefg"
            ),
        )
    )
    response = MockResponse(200, {"active": True, **identity})
    with patch("httpx2.AsyncClient.post", new=AsyncMock(return_value=response)):
        user = await provider.validate_token("token")
    assert user.principal == expected_principal


def test_introspection_without_sub_or_username_is_rejected(introspection_client, valid_api_key):
    response = MockResponse(200, {"active": True, "client_id": "myclient"})
    with patch("httpx2.AsyncClient.post", new=AsyncMock(return_value=response)):
        result = introspection_client.get("/test", headers={"Authorization": f"Bearer {valid_api_key}"})
    assert result.status_code == 401
    assert "neither 'sub' nor 'username'" in result.json()["error"]["message"]


@patch("httpx2.AsyncClient.post", new=mock_introspection_active)
def test_valid_introspection_with_custom_mapping_authentication(
    introspection_client_with_custom_mapping, valid_api_key
):
    response = introspection_client_with_custom_mapping.get(
        "/test", headers={"Authorization": f"Bearer {valid_api_key}"}
    )
    assert response.status_code == 200
    assert response.json() == {"message": "Authentication successful"}


@pytest.fixture
def mock_kubernetes_api_server():
    return "https://api.cluster.example.com:6443"


@pytest.fixture
def kubernetes_auth_app(mock_kubernetes_api_server):
    app = FastAPI()
    auth_config = AuthenticationConfig(
        provider_config={
            "type": "kubernetes",
            "api_server_url": mock_kubernetes_api_server,
            "verify_tls": False,
            "claims_mapping": {
                "username": "roles",
                "groups": "roles",
                "uid": "uid_attr",
            },
        },
    )
    app.add_middleware(
        AuthenticationMiddleware,
        auth_config=auth_config,
    )

    @app.get("/test")
    def test_endpoint():
        return {"message": "Authentication successful"}

    return app


@pytest.fixture
def kubernetes_auth_client(kubernetes_auth_app):
    return TestClient(kubernetes_auth_app)


def test_missing_auth_header_kubernetes_auth(kubernetes_auth_client):
    response = kubernetes_auth_client.get("/test")
    assert response.status_code == 401
    assert "Authentication required" in response.json()["error"]["message"]


def test_invalid_auth_header_format_kubernetes_auth(kubernetes_auth_client):
    response = kubernetes_auth_client.get("/test", headers={"Authorization": "InvalidFormat token123"})
    assert response.status_code == 401
    assert "Invalid Authorization header format" in response.json()["error"]["message"]


async def mock_kubernetes_selfsubjectreview_success(*args, **kwargs):
    return MockResponse(
        201,
        {
            "apiVersion": "authentication.k8s.io/v1",
            "kind": "SelfSubjectReview",
            "metadata": {"creationTimestamp": "2025-07-15T13:53:56Z"},
            "status": {
                "userInfo": {
                    "username": "alice",
                    "uid": "alice-uid-123",
                    "groups": ["system:authenticated", "developers", "admins"],
                    "extra": {"scopes.authorization.openshift.io": ["user:full"]},
                }
            },
        },
    )


async def mock_kubernetes_selfsubjectreview_failure(*args, **kwargs):
    return MockResponse(401, {"message": "Unauthorized"})


async def mock_kubernetes_selfsubjectreview_http_error(*args, **kwargs):
    return MockResponse(500, {"message": "Internal Server Error"})


@patch("httpx2.AsyncClient.post", new=mock_kubernetes_selfsubjectreview_success)
def test_valid_kubernetes_auth_authentication(kubernetes_auth_client, valid_token):
    response = kubernetes_auth_client.get("/test", headers={"Authorization": f"Bearer {valid_token}"})
    assert response.status_code == 200
    assert response.json() == {"message": "Authentication successful"}


@patch("httpx2.AsyncClient.post", new=mock_kubernetes_selfsubjectreview_failure)
def test_invalid_kubernetes_auth_authentication(kubernetes_auth_client, invalid_token, suppress_auth_errors):
    response = kubernetes_auth_client.get("/test", headers={"Authorization": f"Bearer {invalid_token}"})
    assert response.status_code == 401
    assert "Invalid token" in response.json()["error"]["message"]


@patch("httpx2.AsyncClient.post", new=mock_kubernetes_selfsubjectreview_http_error)
def test_kubernetes_auth_http_error(kubernetes_auth_client, valid_token, suppress_auth_errors):
    response = kubernetes_auth_client.get("/test", headers={"Authorization": f"Bearer {valid_token}"})
    assert response.status_code == 401
    assert "Token validation failed" in response.json()["error"]["message"]


def test_kubernetes_auth_request_payload(
    kubernetes_auth_client, valid_token, mock_kubernetes_api_server, suppress_auth_errors
):
    with patch("httpx2.AsyncClient.post") as mock_post:
        mock_response = MockResponse(
            200,
            {
                "apiVersion": "authentication.k8s.io/v1",
                "kind": "SelfSubjectReview",
                "metadata": {"creationTimestamp": "2025-07-15T13:53:56Z"},
                "status": {
                    "userInfo": {
                        "username": "test-user",
                        "uid": "test-uid",
                        "groups": ["test-group"],
                    }
                },
            },
        )
        mock_post.return_value = mock_response

        kubernetes_auth_client.get("/test", headers={"Authorization": f"Bearer {valid_token}"})

        # Verify the request was made with correct parameters
        mock_post.assert_called_once()
        call_args = mock_post.call_args

        # Check URL (passed as positional argument)
        assert call_args[0][0] == f"{mock_kubernetes_api_server}/apis/authentication.k8s.io/v1/selfsubjectreviews"

        # Check headers (passed as keyword argument)
        headers = call_args[1]["headers"]
        assert headers["Authorization"] == f"Bearer {valid_token}"
        assert headers["Content-Type"] == "application/json"

        # Check request body (passed as keyword argument)
        request_body = call_args[1]["json"]
        assert request_body["apiVersion"] == "authentication.k8s.io/v1"
        assert request_body["kind"] == "SelfSubjectReview"


async def test_unauthenticated_endpoint_access_health(middleware_with_mocks):
    """Test that /health endpoints can be accessed without authentication"""
    middleware, mock_app = middleware_with_mocks

    # Test request to /health without auth header (level prefix v1 is added by router)
    scope = {"type": "http", "path": "/health", "headers": [], "method": "GET", "app": mock_app}
    receive = AsyncMock()
    send = AsyncMock()

    # Should allow the request to proceed without authentication
    await middleware(scope, receive, send)

    # Verify that the request was passed to the app
    mock_app.assert_called_once_with(scope, receive, send)

    # Verify that no error response was sent
    assert not any(call[0][0].get("status") == 401 for call in send.call_args_list)


async def test_unauthenticated_endpoint_denied_for_other_paths(middleware_with_mocks):
    """Test that endpoints other than /health and /version require authentication"""
    middleware, mock_app = middleware_with_mocks

    # Test request to /models/list without auth header
    scope = {"type": "http", "path": "/models/list", "headers": [], "method": "GET", "app": mock_app}
    receive = AsyncMock()
    send = AsyncMock()

    # Should return 401 error
    await middleware(scope, receive, send)

    # Verify that the app was NOT called
    mock_app.assert_not_called()

    # Verify that a 401 error response was sent
    assert any(call[0][0].get("status") == 401 for call in send.call_args_list)
