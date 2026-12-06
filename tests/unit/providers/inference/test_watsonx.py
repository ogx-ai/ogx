# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

import time

import httpx2
import pytest

from ogx.providers.remote.inference.watsonx.config import WatsonXConfig
from ogx.providers.remote.inference.watsonx.watsonx import WATSONX_API_VERSION, WatsonXInferenceAdapter


def _make_adapter() -> WatsonXInferenceAdapter:
    return WatsonXInferenceAdapter(config=WatsonXConfig(base_url="https://us-south.ml.cloud.ibm.com"))


# ---------------------------------------------------------------------------
# WatsonXConfig: the base_url default comes from the WATSONX_BASE_URL env var
# and is typed as HttpUrl (the default factory must construct it, not leak a
# bare str into the HttpUrl | None field).
# ---------------------------------------------------------------------------


def test_config_default_base_url(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("WATSONX_BASE_URL", raising=False)
    config = WatsonXConfig()

    assert str(config.base_url).rstrip("/") == "https://us-south.ml.cloud.ibm.com"


def test_config_base_url_reads_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("WATSONX_BASE_URL", "https://custom.example.com")
    config = WatsonXConfig()

    assert str(config.base_url).rstrip("/") == "https://custom.example.com"


# ---------------------------------------------------------------------------
# Adapter config narrowing: base_url / timeout / project_id live on WatsonXConfig
# and are accessed through the narrowed config attribute.
# ---------------------------------------------------------------------------


def test_get_base_url_appends_ml_v1():
    adapter = _make_adapter()

    assert adapter.get_base_url() == "https://us-south.ml.cloud.ibm.com/ml/v1"


def test_get_extra_client_params_includes_config_timeout():
    adapter = _make_adapter()

    params = adapter.get_extra_client_params()

    assert params["default_query"] == {"version": WATSONX_API_VERSION}
    assert isinstance(params["timeout"], httpx2.Timeout)


# ---------------------------------------------------------------------------
# Untyped SDK / HTTP responses are bound to annotated locals before return.
# ---------------------------------------------------------------------------


async def test_fetch_model_specs_returns_resource_list(monkeypatch: pytest.MonkeyPatch):
    adapter = _make_adapter()

    class _FakeResponse:
        def raise_for_status(self) -> None:
            pass

        def json(self):
            return {"resources": [{"model_id": "m1", "functions": []}]}

    class _FakeClient:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self) -> "_FakeClient":
            return self

        async def __aexit__(self, exc_type, exc, tb) -> None:
            return None

        async def get(self, *args, **kwargs):
            return _FakeResponse()

    monkeypatch.setattr("ogx.providers.remote.inference.watsonx.watsonx.httpx2.AsyncClient", _FakeClient)

    specs = await adapter._fetch_model_specs()

    assert specs == [{"model_id": "m1", "functions": []}]
    assert all(isinstance(spec, dict) for spec in specs)


async def test_refresh_iam_token_returns_access_token(monkeypatch: pytest.MonkeyPatch):
    adapter = _make_adapter()

    class _FakeIamResponse:
        def raise_for_status(self) -> None:
            pass

        def json(self):
            return {"access_token": "iam-token-123", "expiration": time.time() + 3600}

    class _FakeIamClient:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self) -> "_FakeIamClient":
            return self

        async def __aexit__(self, exc_type, exc, tb) -> None:
            return None

        async def post(self, *args, **kwargs):
            return _FakeIamResponse()

    monkeypatch.setattr("ogx.providers.remote.inference.watsonx.watsonx.httpx2.AsyncClient", _FakeIamClient)

    token = await adapter._refresh_iam_token("api-key")

    assert token == "iam-token-123"
    cached_token, _ = adapter._iam_token_cache["api-key"]
    assert cached_token == "iam-token-123"
