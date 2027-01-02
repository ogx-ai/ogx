# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

import os
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import yaml

from ogx.core.datatypes import ModelInput
from ogx.core.stack import EnvVarError, extract_env_var_references, register_resources, replace_env_vars
from ogx_api import Api


@pytest.fixture
def setup_env_vars():
    # Clear any existing environment variables we'll use in tests
    for var in ["TEST_VAR", "EMPTY_VAR", "ZERO_VAR"]:
        if var in os.environ:
            del os.environ[var]

    # Set up test environment variables
    os.environ["TEST_VAR"] = "test_value"
    os.environ["EMPTY_VAR"] = ""
    os.environ["ZERO_VAR"] = "0"

    yield

    # Cleanup after test
    for var in ["TEST_VAR", "EMPTY_VAR", "ZERO_VAR"]:
        if var in os.environ:
            del os.environ[var]


def test_simple_replacement(setup_env_vars):
    assert replace_env_vars("${env.TEST_VAR}") == "test_value"


def test_simple_replacement_raises_when_not_set(setup_env_vars):
    """Test that ${env.VAR} without operators raises EnvVarError when env var is not set."""
    with pytest.raises(EnvVarError) as exc_info:
        replace_env_vars("${env.NOT_SET}")
    assert exc_info.value.var_name == "NOT_SET"


def test_ignore_unresolved_returns_empty_for_bare_env_var(setup_env_vars):
    result = replace_env_vars("${env.NOT_SET}", ignore_unresolved=True)
    assert result is None


def test_ignore_unresolved_still_resolves_set_vars(setup_env_vars):
    assert replace_env_vars("${env.TEST_VAR}", ignore_unresolved=True) == "test_value"


def test_ignore_unresolved_skips_resource_with_bare_env_var(setup_env_vars):
    """Bare ${env.VAR} in a model_id should skip the item when ignore_unresolved=True."""
    data = {
        "models": [
            {"model_id": "${env.INFERENCE_MODEL}", "provider_id": "nvidia"},
            {"model_id": "always-present", "provider_id": "other"},
        ]
    }
    result = replace_env_vars(data, ignore_unresolved=True)
    assert len(result["models"]) == 1
    assert result["models"][0]["model_id"] == "always-present"


def test_ignore_unresolved_preserves_defaults_and_conditionals(setup_env_vars):
    data = {
        "url": "${env.BASE_URL:=https://example.com}",
        "key": "${env.API_KEY:=}",
        "opt": "${env.OPTIONAL:+enabled}",
    }
    result = replace_env_vars(data, ignore_unresolved=True)
    assert result["url"] == "https://example.com"
    assert result["key"] is None
    assert result["opt"] is None


def test_default_value_when_not_set(setup_env_vars):
    assert replace_env_vars("${env.NOT_SET:=default}") == "default"


def test_default_value_when_set(setup_env_vars):
    assert replace_env_vars("${env.TEST_VAR:=default}") == "test_value"


def test_default_value_when_empty(setup_env_vars):
    assert replace_env_vars("${env.EMPTY_VAR:=default}") == "default"


def test_none_value_when_empty(setup_env_vars):
    assert replace_env_vars("${env.EMPTY_VAR:=}") is None


def test_value_when_set(setup_env_vars):
    assert replace_env_vars("${env.TEST_VAR:=}") == "test_value"


def test_empty_var_no_default(setup_env_vars):
    assert replace_env_vars("${env.EMPTY_VAR_NO_DEFAULT:+}") is None


def test_conditional_value_when_set(setup_env_vars):
    assert replace_env_vars("${env.TEST_VAR:+conditional}") == "conditional"


def test_conditional_value_when_not_set(setup_env_vars):
    assert replace_env_vars("${env.NOT_SET:+conditional}") is None


def test_conditional_value_when_empty(setup_env_vars):
    assert replace_env_vars("${env.EMPTY_VAR:+conditional}") is None


def test_conditional_value_with_zero(setup_env_vars):
    assert replace_env_vars("${env.ZERO_VAR:+conditional}") == "conditional"


def test_mixed_syntax(setup_env_vars):
    assert replace_env_vars("${env.TEST_VAR:=default} and ${env.NOT_SET:+conditional}") == "test_value and "
    assert replace_env_vars("${env.NOT_SET:=default} and ${env.TEST_VAR:+conditional}") == "default and conditional"


def test_nested_structures(setup_env_vars):
    data = {
        "key1": "${env.TEST_VAR:=default}",
        "key2": ["${env.NOT_SET:=default}", "${env.TEST_VAR:+conditional}"],
        "key3": {"nested": "${env.NOT_SET:+conditional}"},
    }
    expected = {"key1": "test_value", "key2": ["default", "conditional"], "key3": {"nested": None}}
    assert replace_env_vars(data) == expected


def test_explicit_strings_preserved(setup_env_vars):
    # Explicit strings that look like numbers/booleans should remain strings
    data = {"port": "8080", "enabled": "true", "count": "123", "ratio": "3.14"}
    expected = {"port": "8080", "enabled": "true", "count": "123", "ratio": "3.14"}
    assert replace_env_vars(data) == expected


def test_resource_with_empty_vector_store_id_skipped(setup_env_vars):
    """Test that resources with empty vector_store_id from conditional env vars are skipped."""
    data = {
        "vector_stores": [
            {"vector_store_id": "${env.VECTOR_STORE_ID:+my-store}", "provider_id": "test-provider"},
            {"vector_store_id": "always-present", "provider_id": "another-provider"},
        ]
    }
    # VECTOR_STORE_ID is not set, so first vector store should be skipped
    result = replace_env_vars(data)
    assert len(result["vector_stores"]) == 1
    assert result["vector_stores"][0]["vector_store_id"] == "always-present"


def test_resource_with_set_vector_store_id_not_skipped(setup_env_vars):
    """Test that resources with set vector_store_id are not skipped."""
    os.environ["VECTOR_STORE_ID"] = "enabled"
    try:
        data = {
            "vector_stores": [
                {"vector_store_id": "${env.VECTOR_STORE_ID:+my-store}", "provider_id": "test-provider"},
                {"vector_store_id": "always-present", "provider_id": "another-provider"},
            ]
        }
        result = replace_env_vars(data)
        assert len(result["vector_stores"]) == 2
        assert result["vector_stores"][0]["vector_store_id"] == "my-store"
        assert result["vector_stores"][1]["vector_store_id"] == "always-present"
    finally:
        del os.environ["VECTOR_STORE_ID"]


def test_resource_with_empty_model_id_skipped(setup_env_vars):
    """Test that resources with empty model_id from conditional env vars are skipped."""
    data = {
        "models": [
            {"model_id": "${env.MODEL_ID:+my-model}", "provider_id": "test-provider"},
            {"model_id": "always-present", "provider_id": "another-provider"},
        ]
    }
    # MODEL_ID is not set, so first model should be skipped
    result = replace_env_vars(data)
    assert len(result["models"]) == 1
    assert result["models"][0]["model_id"] == "always-present"


def test_multiple_resources_with_conditional_ids(setup_env_vars):
    """Test that multiple resource types with conditional IDs are handled correctly."""
    os.environ["INCLUDE_MODEL"] = "yes"
    try:
        data = {
            "models": [
                {"model_id": "${env.INCLUDE_MODEL:+included-model}", "provider_id": "p1"},
                {"model_id": "${env.EXCLUDE_MODEL:+excluded-model}", "provider_id": "p2"},
            ],
        }
        result = replace_env_vars(data)
        assert len(result["models"]) == 1
        assert result["models"][0]["model_id"] == "included-model"
    finally:
        del os.environ["INCLUDE_MODEL"]


def test_auth_provider_disabled_when_type_not_set(setup_env_vars):
    """Test that auth provider_config is set to None when type field is conditional and env var not set."""
    data = {
        "server": {
            "auth": {
                "provider_config": {
                    "type": "${env.AUTH_PROVIDER:+oauth2_token}",
                    "audience": "ogx",
                    "issuer": "https://auth.example.com",
                },
                "route_policy": [],
            }
        }
    }
    # AUTH_PROVIDER is not set, so provider_config should become None
    result = replace_env_vars(data, "")
    assert result["server"]["auth"]["provider_config"] is None
    # route_policy should still be present
    assert result["server"]["auth"]["route_policy"] == []


def test_auth_provider_enabled_when_type_is_set(setup_env_vars):
    """Test that auth provider_config is preserved when type field is set via env var."""
    os.environ["AUTH_PROVIDER"] = "yes"
    try:
        data = {
            "server": {
                "auth": {
                    "provider_config": {
                        "type": "${env.AUTH_PROVIDER:+oauth2_token}",
                        "audience": "ogx",
                        "issuer": "https://auth.example.com",
                    },
                    "route_policy": [],
                }
            }
        }
        result = replace_env_vars(data, "")
        # AUTH_PROVIDER is set, so provider_config should be preserved with resolved type
        assert result["server"]["auth"]["provider_config"] is not None
        assert result["server"]["auth"]["provider_config"]["type"] == "oauth2_token"
        assert result["server"]["auth"]["provider_config"]["audience"] == "ogx"
        assert result["server"]["auth"]["provider_config"]["issuer"] == "https://auth.example.com"
    finally:
        del os.environ["AUTH_PROVIDER"]


def test_auth_provider_disabled_when_type_is_empty(setup_env_vars):
    """Test that auth provider_config is set to None when type field resolves to empty string."""
    data = {
        "server": {
            "auth": {
                "provider_config": {
                    "type": "${env.NOT_SET:=}",
                    "audience": "ogx",
                },
                "route_policy": [],
            }
        }
    }
    # NOT_SET env var is not set, and default is empty, so provider_config should become None
    result = replace_env_vars(data, "")
    assert result["server"]["auth"]["provider_config"] is None


def test_auth_provider_with_hardcoded_type(setup_env_vars):
    """Test that auth provider_config with hardcoded type is preserved."""
    data = {
        "server": {
            "auth": {
                "provider_config": {
                    "type": "oauth2_token",
                    "audience": "ogx",
                    "issuer": "https://auth.example.com",
                },
                "route_policy": [],
            }
        }
    }
    result = replace_env_vars(data, "")
    # Hardcoded type should be preserved as-is
    assert result["server"]["auth"]["provider_config"] is not None
    assert result["server"]["auth"]["provider_config"]["type"] == "oauth2_token"
    assert result["server"]["auth"]["provider_config"]["audience"] == "ogx"


def test_auth_provider_with_complex_config(setup_env_vars):
    """Test conditional auth with complex nested config."""
    os.environ["ENABLE_AUTH"] = "true"
    os.environ["KEYCLOAK_URL"] = "http://keycloak:8080"
    try:
        data = {
            "server": {
                "auth": {
                    "provider_config": {
                        "type": "${env.ENABLE_AUTH:+oauth2_token}",
                        "audience": "account",
                        "issuer": "${env.KEYCLOAK_URL}/realms/ogx",
                        "jwks": {"uri": "${env.KEYCLOAK_URL}/realms/ogx/protocol/openid-connect/certs"},
                    }
                }
            }
        }
        result = replace_env_vars(data, "")
        assert result["server"]["auth"]["provider_config"] is not None
        assert result["server"]["auth"]["provider_config"]["type"] == "oauth2_token"
        assert result["server"]["auth"]["provider_config"]["issuer"] == "http://keycloak:8080/realms/ogx"
        assert (
            result["server"]["auth"]["provider_config"]["jwks"]["uri"]
            == "http://keycloak:8080/realms/ogx/protocol/openid-connect/certs"
        )
    finally:
        del os.environ["ENABLE_AUTH"]
        del os.environ["KEYCLOAK_URL"]


class TestExtractEnvVarReferences:
    def test_simple_string_reference(self):
        refs = extract_env_var_references("${env.FOO}")
        assert refs == ["FOO"]

    def test_nested_dict_references(self):
        config = {"api_key": "${env.API_KEY}", "nested": {"secret": "${env.SECRET}"}}
        refs = extract_env_var_references(config)
        assert sorted(refs) == ["API_KEY", "SECRET"]

    def test_list_values(self):
        config = {"keys": ["${env.KEY1}", "${env.KEY2}"]}
        refs = extract_env_var_references(config)
        assert sorted(refs) == ["KEY1", "KEY2"]

    def test_default_value_syntax(self):
        config = {"key": "${env.FOO:=default}"}
        refs = extract_env_var_references(config)
        assert refs == ["FOO"]

    def test_conditional_syntax(self):
        config = {"key": "${env.FOO:+value}"}
        refs = extract_env_var_references(config)
        assert refs == ["FOO"]

    def test_no_env_vars(self):
        refs = extract_env_var_references({"key": "plain-value"})
        assert refs == []

    def test_mixed_references_and_plain(self):
        config = {"a": "${env.ALPHA}", "b": "nope", "c": 42, "d": ["${env.BETA}"]}
        refs = extract_env_var_references(config)
        assert sorted(refs) == ["ALPHA", "BETA"]

    def test_duplicate_references(self):
        config = {"a": "${env.KEY}", "b": "${env.KEY}"}
        refs = extract_env_var_references(config)
        assert refs == ["KEY", "KEY"]

    def test_non_string_iterables(self):
        refs = extract_env_var_references({"num": 123, "flag": True, "nothing": None})
        assert refs == []


# --- Conditional model registration examples from configuration.mdx (issue #7308) ---

CONFIGURATION_DOC = Path(__file__).resolve().parents[3] / "docs/docs/distributions/configuration.mdx"


def _conditional_model_examples() -> list[dict]:
    doc = CONFIGURATION_DOC.read_text()
    section = doc.split("If you need to conditionally register a model")[1].split("\n## ")[0]
    return [yaml.safe_load(block) for block in re.findall(r"```yaml\n(.*?)```", section, flags=re.DOTALL)]


def test_documented_model_gate_registers_only_when_variable_is_set(monkeypatch):
    example = _conditional_model_examples()[0]

    monkeypatch.delenv("INFERENCE_MODEL", raising=False)
    assert replace_env_vars(example) == {"models": []}

    monkeypatch.setenv("INFERENCE_MODEL", "llama3.2")
    (model,) = replace_env_vars(example)["models"]
    assert model["model_id"] == "llama3.2"
    assert model["provider_model_id"] == "llama3.2"


async def test_documented_provider_gate_skips_model_registration(monkeypatch):
    example = _conditional_model_examples()[1]
    models_api = SimpleNamespace(register_model=AsyncMock(), list_models=AsyncMock())

    def _run_config() -> SimpleNamespace:
        models = [ModelInput(**entry) for entry in replace_env_vars(example)["models"]]
        return SimpleNamespace(registered_resources=SimpleNamespace(models=models, vector_stores=[]))

    monkeypatch.delenv("OLLAMA_URL", raising=False)
    await register_resources(_run_config(), {Api.models: models_api})
    models_api.register_model.assert_not_called()

    monkeypatch.setenv("OLLAMA_URL", "http://localhost:11434")
    await register_resources(_run_config(), {Api.models: models_api})
    models_api.register_model.assert_called_once()


def test_unsupported_bare_colon_default_is_left_unsubstituted(monkeypatch):
    # Only := and :+ are operators; guard against docs reintroducing ${env.VAR:default}.
    monkeypatch.setenv("INFERENCE_MODEL", "llama3.2")
    assert replace_env_vars("${env.INFERENCE_MODEL:__disabled__}") == "${env.INFERENCE_MODEL:__disabled__}"
    assert "${env.INFERENCE_MODEL:__disabled__}" not in CONFIGURATION_DOC.read_text()
