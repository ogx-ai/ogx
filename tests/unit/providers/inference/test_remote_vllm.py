# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

import asyncio
import ssl
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

import httpx2
import pytest
from pydantic import SecretStr

from ogx.core.access_control.conditions import User
from ogx.core.datatypes import ModelWithOwner
from ogx.core.routers.inference import InferenceRouter
from ogx.core.routing_tables.models import ModelsRoutingTable
from ogx.providers.registry import inference as inference_registry
from ogx.providers.remote.inference.vllm.config import VLLMInferenceAdapterConfig
from ogx.providers.remote.inference.vllm.vllm import VLLMInferenceAdapter
from ogx.testing.api_recorder import APIRecordingMode, api_recording
from ogx_api import (
    HealthStatus,
    ModelType,
    OpenAIChatCompletion,
    OpenAIChatCompletionRequestWithExtraBody,
    OpenAIChatCompletionResponseMessage,
    OpenAIChoice,
    OpenAICompletion,
    OpenAICompletionChoice,
    OpenAICompletionRequestWithExtraBody,
    OpenAIDeveloperMessageParam,
)
from ogx_api.inference import RerankRequest

# These are unit test for the remote vllm provider
# implementation. This should only contain tests which are specific to
# the implementation details of those classes. More general
# (API-level) tests should be placed in tests/integration/inference/
#
# How to run this test:
#
# pytest tests/unit/providers/inference/test_remote_vllm.py \
# -v -s --tb=short --disable-warnings


@pytest.fixture(scope="function")
async def vllm_inference_adapter():
    config = VLLMInferenceAdapterConfig(base_url="http://mocked.localhost:12345")
    inference_adapter = VLLMInferenceAdapter(config=config)
    inference_adapter.model_store = AsyncMock()
    await inference_adapter.initialize()
    return inference_adapter


async def test_health_status_success(vllm_inference_adapter):
    """
    Test the health method of VLLM InferenceAdapter when the connection is successful.

    This test verifies that the health method returns a HealthResponse with status OK
    when the /health endpoint responds successfully.
    """
    with patch("httpx2.AsyncClient") as mock_client_class:
        # Create mock response
        mock_response = MagicMock()
        mock_response.raise_for_status.return_value = None

        # Create mock client instance
        mock_client_instance = MagicMock()
        mock_client_instance.get = AsyncMock(return_value=mock_response)
        mock_client_class.return_value.__aenter__.return_value = mock_client_instance

        # Call the health method
        health_response = await vllm_inference_adapter.health()

        # Verify the response
        assert health_response["status"] == HealthStatus.OK

        # Verify that the health endpoint was called
        mock_client_instance.get.assert_called_once()
        call_args = mock_client_instance.get.call_args[0]
        assert call_args[0].endswith("/health")


async def test_health_status_failure(vllm_inference_adapter):
    """
    Test the health method of VLLM InferenceAdapter when the connection fails.

    This test verifies that the health method returns a HealthResponse with status ERROR
    and an appropriate error message when the connection to the vLLM server fails.
    """
    with patch("httpx2.AsyncClient") as mock_client_class:
        # Create mock client instance that raises an exception
        mock_client_instance = MagicMock()
        mock_client_instance.get.side_effect = Exception("Connection failed")
        mock_client_class.return_value.__aenter__.return_value = mock_client_instance

        # Call the health method
        health_response = await vllm_inference_adapter.health()

        # Verify the response
        assert health_response["status"] == HealthStatus.ERROR
        assert "Health check failed: Connection failed" in health_response["message"]


async def test_health_status_no_static_api_key(vllm_inference_adapter):
    """
    Test the health method of VLLM InferenceAdapter when no static API key is provided.

    This test verifies that the health method returns a HealthResponse with status OK
    when the /health endpoint responds successfully, regardless of API token configuration.
    """
    with patch("httpx2.AsyncClient") as mock_client_class:
        # Create mock response
        mock_response = MagicMock()
        mock_response.raise_for_status.return_value = None

        # Create mock client instance
        mock_client_instance = MagicMock()
        mock_client_instance.get = AsyncMock(return_value=mock_response)
        mock_client_class.return_value.__aenter__.return_value = mock_client_instance

        # Call the health method
        health_response = await vllm_inference_adapter.health()

        # Verify the response
        assert health_response["status"] == HealthStatus.OK


async def test_openai_chat_completion_converts_developer_messages_for_vllm(vllm_inference_adapter):
    mock_client = MagicMock()
    mock_client.chat.completions.create = AsyncMock(
        return_value=OpenAIChatCompletion(
            id="chatcmpl-test",
            created=1,
            model="mock-model",
            choices=[
                OpenAIChoice(
                    message=OpenAIChatCompletionResponseMessage(content="ok"),
                    finish_reason="stop",
                    index=0,
                )
            ],
        )
    )

    params = OpenAIChatCompletionRequestWithExtraBody(
        model="mock-model",
        messages=[
            {"role": "developer", "content": "Answer only in rhymes.", "name": "codex"},
            {"role": "user", "content": "What is the capital of France?"},
        ],
        stream=False,
    )

    with patch.object(VLLMInferenceAdapter, "client", new_callable=PropertyMock) as mock_client_property:
        mock_client_property.return_value = mock_client
        await vllm_inference_adapter.openai_chat_completion(params)

    call_kwargs = mock_client.chat.completions.create.call_args.kwargs
    assert call_kwargs["messages"] == [
        {"role": "system", "content": "Answer only in rhymes.", "name": "codex"},
        {"role": "user", "content": "What is the capital of France?"},
    ]


async def test_openai_chat_completion_converts_typed_developer_messages_for_vllm(vllm_inference_adapter):
    mock_client = MagicMock()
    mock_client.chat.completions.create = AsyncMock(
        return_value=OpenAIChatCompletion(
            id="chatcmpl-test",
            created=1,
            model="mock-model",
            choices=[
                OpenAIChoice(
                    message=OpenAIChatCompletionResponseMessage(content="ok"),
                    finish_reason="stop",
                    index=0,
                )
            ],
        )
    )

    params = OpenAIChatCompletionRequestWithExtraBody(
        model="mock-model",
        messages=[
            OpenAIDeveloperMessageParam(content="Answer only in rhymes.", name="codex"),
            {"role": "user", "content": "What is the capital of France?"},
        ],
        stream=False,
    )

    with patch.object(VLLMInferenceAdapter, "client", new_callable=PropertyMock) as mock_client_property:
        mock_client_property.return_value = mock_client
        await vllm_inference_adapter.openai_chat_completion(params)

    call_kwargs = mock_client.chat.completions.create.call_args.kwargs
    assert call_kwargs["messages"] == [
        {"role": "system", "content": "Answer only in rhymes.", "name": "codex"},
        {"role": "user", "content": "What is the capital of France?"},
    ]


async def test_openai_chat_completion_is_async(vllm_inference_adapter):
    """
    Verify that openai_chat_completion is async and doesn't block the event loop.

    To do this we mock the underlying inference with a sleep, start multiple
    inference calls in parallel, and ensure the total time taken is less
    than the sum of the individual sleep times.
    """
    sleep_time = 0.5

    async def mock_create(*args, **kwargs):
        await asyncio.sleep(sleep_time)
        return OpenAIChatCompletion(
            id="chatcmpl-abc123",
            created=1,
            model="mock-model",
            choices=[
                OpenAIChoice(
                    message=OpenAIChatCompletionResponseMessage(
                        content="nothing interesting",
                    ),
                    finish_reason="stop",
                    index=0,
                )
            ],
        )

    async def do_inference():
        params = OpenAIChatCompletionRequestWithExtraBody(
            model="mock-model",
            messages=[{"role": "user", "content": "one fish two fish"}],
            stream=False,
        )
        await vllm_inference_adapter.openai_chat_completion(params)

    with patch.object(VLLMInferenceAdapter, "client", new_callable=PropertyMock) as mock_create_client:
        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(side_effect=mock_create)
        mock_create_client.return_value = mock_client

        start_time = time.time()
        await asyncio.gather(do_inference(), do_inference(), do_inference(), do_inference())
        total_time = time.time() - start_time

        assert mock_create_client.call_count == 4  # no cheating
        assert total_time < (sleep_time * 3), f"Total time taken: {total_time}s exceeded expected max"


async def test_vllm_completion_extra_body():
    """
    Test that vLLM-specific guided_choice and prompt_logprobs parameters are correctly forwarded
    via extra_body to the underlying OpenAI client through the InferenceRouter.
    """
    # Set up the vLLM adapter
    config = VLLMInferenceAdapterConfig(base_url="http://mocked.localhost:12345")
    vllm_adapter = VLLMInferenceAdapter(config=config)
    vllm_adapter.__provider_id__ = "vllm"
    # Mirror the resolver, which attaches the provider spec at instantiation.
    vllm_adapter.__provider_spec__ = next(
        spec for spec in inference_registry.available_providers() if spec.provider_type == "remote::vllm"
    )
    await vllm_adapter.initialize()

    # Create a mock model store
    mock_model_store = AsyncMock()
    mock_model = ModelWithOwner(identifier="mock-model", provider_resource_id="mock-model", provider_id="vllm")
    mock_model_store.get_model.return_value = mock_model
    mock_model_store.has_model.return_value = True

    # Create a mock dist_registry
    mock_dist_registry = MagicMock()
    mock_dist_registry.get = AsyncMock(return_value=mock_model)
    mock_dist_registry.set = AsyncMock()

    # Set up the routing table
    routing_table = ModelsRoutingTable(
        impls_by_provider_id={"vllm": vllm_adapter},
        dist_registry=mock_dist_registry,
        policy=[],
    )
    # Inject the model store into the adapter
    vllm_adapter.model_store = routing_table

    # Create the InferenceRouter
    router = InferenceRouter(routing_table=routing_table)

    # Patch the OpenAI client
    with patch.object(VLLMInferenceAdapter, "client", new_callable=PropertyMock) as mock_client_property:
        mock_client = MagicMock()
        mock_client.completions.create = AsyncMock(
            return_value=OpenAICompletion(
                id="cmpl-abc123",
                created=1,
                model="mock-model",
                choices=[
                    OpenAICompletionChoice(
                        text="joy",
                        finish_reason="stop",
                        index=0,
                    )
                ],
            )
        )
        mock_client_property.return_value = mock_client

        # Test with guided_choice and prompt_logprobs as extra fields
        params = OpenAICompletionRequestWithExtraBody(
            model="mock-model",
            prompt="I am feeling happy",
            stream=False,
            guided_choice=["joy", "sadness"],
            prompt_logprobs=5,
        )
        await router.openai_completion(params)

        # Verify that the client was called with extra_body containing both parameters
        mock_client.completions.create.assert_called_once()
        call_kwargs = mock_client.completions.create.call_args.kwargs
        assert "extra_body" in call_kwargs
        assert "guided_choice" in call_kwargs["extra_body"]
        assert call_kwargs["extra_body"]["guided_choice"] == ["joy", "sadness"]
        assert "prompt_logprobs" in call_kwargs["extra_body"]
        assert call_kwargs["extra_body"]["prompt_logprobs"] == 5


async def test_vllm_chat_completion_extra_body():
    """
    Test that vLLM-specific parameters (e.g., chat_template_kwargs) are correctly forwarded
    via extra_body to the underlying OpenAI client through the InferenceRouter for chat completion.
    """
    # Set up the vLLM adapter
    config = VLLMInferenceAdapterConfig(base_url="http://mocked.localhost:12345")
    vllm_adapter = VLLMInferenceAdapter(config=config)
    vllm_adapter.__provider_id__ = "vllm"
    # Mirror the resolver, which attaches the provider spec at instantiation.
    vllm_adapter.__provider_spec__ = next(
        spec for spec in inference_registry.available_providers() if spec.provider_type == "remote::vllm"
    )
    await vllm_adapter.initialize()

    # Create a mock model store
    mock_model_store = AsyncMock()
    mock_model = ModelWithOwner(identifier="mock-model", provider_resource_id="mock-model", provider_id="vllm")
    mock_model_store.get_model.return_value = mock_model
    mock_model_store.has_model.return_value = True

    # Create a mock dist_registry
    mock_dist_registry = MagicMock()
    mock_dist_registry.get = AsyncMock(return_value=mock_model)
    mock_dist_registry.set = AsyncMock()

    # Set up the routing table
    routing_table = ModelsRoutingTable(
        impls_by_provider_id={"vllm": vllm_adapter},
        dist_registry=mock_dist_registry,
        policy=[],
    )
    # Inject the model store into the adapter
    vllm_adapter.model_store = routing_table

    # Create the InferenceRouter
    router = InferenceRouter(routing_table=routing_table)

    # Patch the OpenAI client
    with patch.object(VLLMInferenceAdapter, "client", new_callable=PropertyMock) as mock_client_property:
        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(
            return_value=OpenAIChatCompletion(
                id="chatcmpl-abc123",
                created=1,
                model="mock-model",
                choices=[
                    OpenAIChoice(
                        message=OpenAIChatCompletionResponseMessage(
                            content="test response",
                        ),
                        finish_reason="stop",
                        index=0,
                    )
                ],
            )
        )
        mock_client_property.return_value = mock_client

        # Test with chat_template_kwargs as extra field
        params = OpenAIChatCompletionRequestWithExtraBody(
            model="mock-model",
            messages=[{"role": "user", "content": "test"}],
            stream=False,
            chat_template_kwargs={"thinking": True},
        )
        await router.openai_chat_completion(params)

        # Verify that the client was called with extra_body containing chat_template_kwargs
        mock_client.chat.completions.create.assert_called_once()
        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        assert "extra_body" in call_kwargs
        assert "chat_template_kwargs" in call_kwargs["extra_body"]
        assert call_kwargs["extra_body"]["chat_template_kwargs"] == {"thinking": True}


class TestConstructModelFromIdentifier:
    """construct_model_from_identifier() delegates to the shared classify_model();
    see test_models_dev_registry.py for classification coverage (models.dev lookup,
    metadata enrichment, name-heuristic fallback, rerank, HuggingFace precedence)."""

    def _make_adapter(self) -> VLLMInferenceAdapter:
        config = VLLMInferenceAdapterConfig(base_url="http://mocked.localhost:12345")
        adapter = VLLMInferenceAdapter(config=config)
        adapter.__provider_id__ = "vllm"
        return adapter

    def test_classified_model_uses_adapters_provider_id(self):
        adapter = self._make_adapter()
        model = adapter.construct_model_from_identifier("text-embedding-3-large")

        assert model.model_type == ModelType.embedding
        assert model.provider_id == "vllm"

    def test_unclassified_identifier_falls_through_to_default(self):
        adapter = self._make_adapter()
        model = adapter.construct_model_from_identifier("qwen3-0.6b")

        assert model.model_type == ModelType.llm

    """Tests that health() honours TLS/network configuration."""

    async def test_health_uses_shared_ssl_context_by_default(self):
        """Without network config, health() should pass shared_ssl_context as verify."""
        config = VLLMInferenceAdapterConfig(base_url="https://vllm.example.com/v1")
        adapter = VLLMInferenceAdapter(config=config)
        await adapter.initialize()

        kwargs = adapter._build_httpx_client_kwargs()
        assert "verify" in kwargs
        assert isinstance(kwargs["verify"], ssl.SSLContext)

    async def test_health_uses_network_tls_verify_false(self):
        """With network.tls.verify=False, health() should disable TLS verification."""
        config = VLLMInferenceAdapterConfig(
            base_url="https://vllm.example.com/v1",
            network={"tls": {"verify": False}},
        )
        adapter = VLLMInferenceAdapter(config=config)
        await adapter.initialize()

        kwargs = adapter._build_httpx_client_kwargs()
        assert kwargs["verify"] is False

    async def test_health_passes_kwargs_to_httpx(self):
        """health() should pass _build_httpx_client_kwargs() to httpx2.AsyncClient."""
        config = VLLMInferenceAdapterConfig(
            base_url="https://vllm.example.com/v1",
            network={"tls": {"verify": False}},
        )
        adapter = VLLMInferenceAdapter(config=config)
        await adapter.initialize()

        with patch("httpx2.AsyncClient") as mock_client_class:
            mock_response = MagicMock()
            mock_response.raise_for_status.return_value = None
            mock_client_instance = MagicMock()
            mock_client_instance.get = AsyncMock(return_value=mock_response)
            mock_client_class.return_value.__aenter__.return_value = mock_client_instance

            await adapter.health()

            mock_client_class.assert_called_once()
            call_kwargs = mock_client_class.call_args.kwargs
            assert call_kwargs.get("verify") is False


class TestRerankTLSAndAuth:
    """Tests that rerank() honours TLS and auth configuration."""

    async def test_rerank_passes_tls_config(self):
        """rerank() should use _build_httpx_client_kwargs() for TLS."""
        config = VLLMInferenceAdapterConfig(
            base_url="https://vllm.example.com/v1",
            network={"tls": {"verify": False}},
        )
        adapter = VLLMInferenceAdapter(config=config)
        await adapter.initialize()
        adapter.get_request_provider_data = MagicMock(return_value=None)

        with patch("httpx2.AsyncClient") as mock_client_class:
            mock_response = MagicMock()
            mock_response.status_code = 200
            mock_response.json.return_value = {
                "results": [{"index": 0, "relevance_score": 0.9}],
            }
            mock_client_instance = MagicMock()
            mock_client_instance.post = AsyncMock(return_value=mock_response)
            mock_client_class.return_value.__aenter__.return_value = mock_client_instance

            from ogx_api.inference import RerankRequest

            request = RerankRequest(model="rerank-model", query="test", items=["doc1"])
            await adapter.rerank(request)

            mock_client_class.assert_called_once()
            call_kwargs = mock_client_class.call_args.kwargs
            assert call_kwargs.get("verify") is False

    async def test_rerank_sends_auth_header(self):
        """rerank() should include Authorization header when api_token is configured."""
        config = VLLMInferenceAdapterConfig(
            base_url="https://vllm.example.com/v1",
            api_token="my-secret-token",
        )
        adapter = VLLMInferenceAdapter(config=config)
        await adapter.initialize()
        adapter.get_request_provider_data = MagicMock(return_value=None)

        with patch("httpx2.AsyncClient") as mock_client_class:
            mock_response = MagicMock()
            mock_response.status_code = 200
            mock_response.json.return_value = {
                "results": [{"index": 0, "relevance_score": 0.9}],
            }
            mock_client_instance = MagicMock()
            mock_client_instance.post = AsyncMock(return_value=mock_response)
            mock_client_class.return_value.__aenter__.return_value = mock_client_instance

            from ogx_api.inference import RerankRequest

            request = RerankRequest(model="rerank-model", query="test", items=["doc1"])
            await adapter.rerank(request)

            call_args = mock_client_instance.post.call_args
            headers = call_args.kwargs.get("headers", {})
            assert headers.get("Authorization") == "Bearer my-secret-token"

    async def test_rerank_no_auth_header_without_token(self):
        """rerank() should not include Authorization header when no api_token is set."""
        config = VLLMInferenceAdapterConfig(base_url="https://vllm.example.com/v1")
        adapter = VLLMInferenceAdapter(config=config)
        await adapter.initialize()
        adapter.get_request_provider_data = MagicMock(return_value=None)

        with patch("httpx2.AsyncClient") as mock_client_class:
            mock_response = MagicMock()
            mock_response.status_code = 200
            mock_response.json.return_value = {
                "results": [{"index": 0, "relevance_score": 0.9}],
            }
            mock_client_instance = MagicMock()
            mock_client_instance.post = AsyncMock(return_value=mock_response)
            mock_client_class.return_value.__aenter__.return_value = mock_client_instance

            from ogx_api.inference import RerankRequest

            request = RerankRequest(model="rerank-model", query="test", items=["doc1"])
            await adapter.rerank(request)

            call_args = mock_client_instance.post.call_args
            headers = call_args.kwargs.get("headers", {})
            assert "Authorization" not in headers

    async def test_rerank_uses_provider_data_api_key(self):
        """rerank() should use API key from x-ogx-provider-data header over config."""
        config = VLLMInferenceAdapterConfig(
            base_url="https://vllm.example.com/v1",
            api_token="config-token",
        )
        adapter = VLLMInferenceAdapter(config=config)
        await adapter.initialize()

        adapter.get_request_provider_data = MagicMock(
            return_value=SimpleNamespace(vllm_api_token=SecretStr("provider-data-token"))
        )

        with patch("httpx2.AsyncClient") as mock_client_class:
            mock_response = MagicMock()
            mock_response.status_code = 200
            mock_response.json.return_value = {
                "results": [{"index": 0, "relevance_score": 0.9}],
            }
            mock_client_instance = MagicMock()
            mock_client_instance.post = AsyncMock(return_value=mock_response)
            mock_client_class.return_value.__aenter__.return_value = mock_client_instance

            from ogx_api.inference import RerankRequest

            request = RerankRequest(model="rerank-model", query="test", items=["doc1"])
            await adapter.rerank(request)

            call_args = mock_client_instance.post.call_args
            headers = call_args.kwargs.get("headers", {})
            assert headers.get("Authorization") == "Bearer provider-data-token"


class TestBaseUrlVersionStripping:
    """Regression tests for double /v1/v1/ path bug (issue #6290)."""

    @pytest.mark.parametrize(
        "base_url, expected",
        [
            ("http://localhost:8000/v1", "http://localhost:8000"),
            ("http://localhost:8000/v1/", "http://localhost:8000"),
            ("http://localhost:8000", "http://localhost:8000"),
            ("http://localhost:8000/", "http://localhost:8000"),
        ],
    )
    def test_get_base_url_without_version(self, base_url, expected):
        config = VLLMInferenceAdapterConfig(base_url=base_url)
        adapter = VLLMInferenceAdapter(config=config)
        assert adapter._get_base_url_without_version() == expected

    async def test_anthropic_messages_no_double_v1(self):
        config = VLLMInferenceAdapterConfig(base_url="http://localhost:8000/v1")
        adapter = VLLMInferenceAdapter(config=config)
        await adapter.initialize()
        adapter.get_request_provider_data = MagicMock(return_value=None)

        with patch("httpx2.AsyncClient") as mock_client_class:
            mock_response = MagicMock()
            mock_response.raise_for_status.return_value = None
            mock_response.json.return_value = {
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": "hello"}],
                "model": "test-model",
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 10, "output_tokens": 5},
            }
            mock_client_instance = MagicMock()
            mock_client_instance.post = AsyncMock(return_value=mock_response)
            mock_client_class.return_value.__aenter__.return_value = mock_client_instance

            from ogx_api.messages.models import AnthropicCreateMessageRequest

            request = AnthropicCreateMessageRequest(
                model="test-model",
                max_tokens=100,
                messages=[{"role": "user", "content": "hi"}],
                stream=False,
            )
            await adapter.anthropic_messages(request)

            url_called = mock_client_instance.post.call_args[0][0]
            assert url_called == "http://localhost:8000/v1/messages"
            assert "/v1/v1/" not in url_called

    async def test_anthropic_count_tokens_no_double_v1(self):
        config = VLLMInferenceAdapterConfig(base_url="http://localhost:8000/v1")
        adapter = VLLMInferenceAdapter(config=config)
        await adapter.initialize()
        adapter.get_request_provider_data = MagicMock(return_value=None)

        with patch("httpx2.AsyncClient") as mock_client_class:
            mock_response = MagicMock()
            mock_response.raise_for_status.return_value = None
            mock_response.json.return_value = {"input_tokens": 10}
            mock_client_instance = MagicMock()
            mock_client_instance.post = AsyncMock(return_value=mock_response)
            mock_client_class.return_value.__aenter__.return_value = mock_client_instance

            from ogx_api.messages.models import AnthropicCountTokensRequest

            request = AnthropicCountTokensRequest(
                model="test-model",
                messages=[{"role": "user", "content": "hi"}],
            )
            await adapter.anthropic_count_tokens(request)

            url_called = mock_client_instance.post.call_args[0][0]
            assert url_called == "http://localhost:8000/v1/messages/count_tokens"
            assert "/v1/v1/" not in url_called


class TestFairnessHeaderPropagation:
    """Tests for llm-d fairness header injection via _get_extra_request_headers."""

    async def test_no_fairness_header_when_not_configured(self):
        config = VLLMInferenceAdapterConfig(base_url="http://vllm.example.com/v1")
        adapter = VLLMInferenceAdapter(config=config)
        assert adapter._get_extra_request_headers() is None

    async def test_no_fairness_header_when_no_user(self):
        config = VLLMInferenceAdapterConfig(
            base_url="http://vllm.example.com/v1",
            fairness_header_attribute="namespaces",
        )
        adapter = VLLMInferenceAdapter(config=config)
        with patch(
            "ogx.providers.remote.inference.vllm.vllm.get_authenticated_user",
            return_value=None,
        ):
            assert adapter._get_extra_request_headers() is None

    async def test_no_fairness_header_when_attribute_missing(self):
        config = VLLMInferenceAdapterConfig(
            base_url="http://vllm.example.com/v1",
            fairness_header_attribute="namespaces",
        )
        adapter = VLLMInferenceAdapter(config=config)
        user = User(principal="alice", attributes={"teams": ["team-a"]})
        with patch(
            "ogx.providers.remote.inference.vllm.vllm.get_authenticated_user",
            return_value=user,
        ):
            assert adapter._get_extra_request_headers() is None

    async def test_fairness_header_injected_from_user_attribute(self):
        config = VLLMInferenceAdapterConfig(
            base_url="http://vllm.example.com/v1",
            fairness_header_attribute="namespaces",
        )
        adapter = VLLMInferenceAdapter(config=config)
        user = User(
            principal="alice",
            attributes={"namespaces": ["premium-sub"], "teams": ["team-a"]},
        )
        with patch(
            "ogx.providers.remote.inference.vllm.vllm.get_authenticated_user",
            return_value=user,
        ):
            headers = adapter._get_extra_request_headers()
            assert headers == {"x-gateway-inference-fairness-id": "premium-sub"}

    async def test_fairness_header_uses_first_value(self):
        config = VLLMInferenceAdapterConfig(
            base_url="http://vllm.example.com/v1",
            fairness_header_attribute="namespaces",
        )
        adapter = VLLMInferenceAdapter(config=config)
        user = User(
            principal="alice",
            attributes={"namespaces": ["primary-sub", "secondary-sub"]},
        )
        with patch(
            "ogx.providers.remote.inference.vllm.vllm.get_authenticated_user",
            return_value=user,
        ):
            headers = adapter._get_extra_request_headers()
            assert headers["x-gateway-inference-fairness-id"] == "primary-sub"

    async def test_fairness_header_forwarded_to_chat_completion(self):
        config = VLLMInferenceAdapterConfig(base_url="http://vllm.example.com/v1", fairness_header_attribute="ns")
        adapter = VLLMInferenceAdapter(config=config)
        adapter.model_store = AsyncMock()
        await adapter.initialize()

        user = User(principal="alice", attributes={"ns": ["tenant-1"]})

        with (
            patch(
                "ogx.providers.remote.inference.vllm.vllm.get_authenticated_user",
                return_value=user,
            ),
            patch.object(VLLMInferenceAdapter, "client", new_callable=PropertyMock) as mock_client_prop,
        ):
            mock_client = MagicMock()
            mock_client.chat.completions.create = AsyncMock(
                return_value=OpenAIChatCompletion(
                    id="chatcmpl-test",
                    created=1,
                    model="mock-model",
                    choices=[
                        OpenAIChoice(
                            message=OpenAIChatCompletionResponseMessage(content="ok"),
                            finish_reason="stop",
                            index=0,
                        )
                    ],
                )
            )
            mock_client_prop.return_value = mock_client

            params = OpenAIChatCompletionRequestWithExtraBody(
                model="mock-model",
                messages=[{"role": "user", "content": "test"}],
                stream=False,
            )
            await adapter.openai_chat_completion(params)

            call_kwargs = mock_client.chat.completions.create.call_args.kwargs
            assert call_kwargs["extra_headers"] == {"x-gateway-inference-fairness-id": "tenant-1"}


async def test_reasoning_wrapper_closes_inner_stream_when_abandoned(vllm_inference_adapter):
    closed = []

    async def inner_stream():
        try:
            for _ in range(2):
                chunk = MagicMock()
                chunk.choices = [MagicMock()]
                chunk.choices[0].delta = MagicMock()
                chunk.choices[0].delta.reasoning = None
                chunk.choices[0].delta.reasoning_content = None
                yield chunk
        finally:
            closed.append(True)

    with patch.object(
        vllm_inference_adapter,
        "openai_chat_completion",
        new=AsyncMock(return_value=inner_stream()),
    ):
        params = OpenAIChatCompletionRequestWithExtraBody(
            model="mock-model",
            messages=[{"role": "user", "content": "test"}],
            stream=True,
        )
        result = await vllm_inference_adapter.openai_chat_completions_with_reasoning(params)
        assert await result.__anext__() is not None
        await result.aclose()

    assert closed == [True]


class TestRerankRecordReplay:
    """rerank() posts with a raw ``httpx2.AsyncClient``, so it only takes part in the
    record/replay system if the recorder's httpx2 interceptors cover ``/rerank`` (#6626).
    Without that, replay CI -- which has no vLLM server -- cannot exercise this path at all.
    """

    BODY = {"results": [{"index": 0, "relevance_score": 0.25}, {"index": 1, "relevance_score": 0.75}]}

    @staticmethod
    async def _adapter() -> VLLMInferenceAdapter:
        adapter = VLLMInferenceAdapter(config=VLLMInferenceAdapterConfig(base_url="http://vllm.test:8000/v1"))
        await adapter.initialize()
        adapter.get_request_provider_data = MagicMock(return_value=None)
        return adapter

    async def test_rerank_records_then_replays_with_no_server(self, tmp_path):
        request = RerankRequest(model="rerank-model", query="why", items=["doc-a", "doc-b"])
        adapter = await self._adapter()

        # -- Record against a stand-in backend --
        served: list[httpx2.Request] = []

        def serve(http_request: httpx2.Request) -> httpx2.Response:
            served.append(http_request)
            return httpx2.Response(200, json=self.BODY)

        with patch.object(
            adapter, "_build_httpx_client_kwargs", return_value={"transport": httpx2.MockTransport(serve)}
        ):
            with api_recording(mode=APIRecordingMode.RECORD, storage_dir=str(tmp_path)):
                recorded = await adapter.rerank(request)

        assert [http_request.url.path for http_request in served] == ["/rerank"]
        assert [(d.index, d.relevance_score) for d in recorded.data] == [(1, 0.75), (0, 0.25)]

        # -- Replay with nothing listening: the recorder must answer from disk --
        def refuse(http_request: httpx2.Request) -> httpx2.Response:
            raise httpx2.ConnectError("no vLLM server in replay CI", request=http_request)

        with patch.object(
            adapter, "_build_httpx_client_kwargs", return_value={"transport": httpx2.MockTransport(refuse)}
        ):
            with api_recording(mode=APIRecordingMode.REPLAY, storage_dir=str(tmp_path)):
                replayed = await adapter.rerank(request)

        assert [(d.index, d.relevance_score) for d in replayed.data] == [(1, 0.75), (0, 0.25)]


async def test_openai_chat_completion_does_not_inject_default_max_tokens_when_max_completion_tokens_set(
    vllm_inference_adapter,
):
    """The configured default max_tokens must not be injected when the request already
    carries max_completion_tokens: strict OpenAI-compatible backends (e.g. OpenAI itself)
    reject requests that set both parameters at the same time."""
    mock_client = MagicMock()
    mock_client.chat.completions.create = AsyncMock(
        return_value=OpenAIChatCompletion(
            id="chatcmpl-test",
            created=1,
            model="mock-model",
            choices=[
                OpenAIChoice(
                    message=OpenAIChatCompletionResponseMessage(content="ok"),
                    finish_reason="stop",
                    index=0,
                )
            ],
        )
    )

    params = OpenAIChatCompletionRequestWithExtraBody(
        model="mock-model",
        messages=[{"role": "user", "content": "What is the capital of France?"}],
        max_completion_tokens=512,
        stream=False,
    )

    with patch.object(VLLMInferenceAdapter, "client", new_callable=PropertyMock) as mock_client_property:
        mock_client_property.return_value = mock_client
        await vllm_inference_adapter.openai_chat_completion(params)

    call_kwargs = mock_client.chat.completions.create.call_args.kwargs
    assert "max_tokens" not in call_kwargs
    assert call_kwargs["max_completion_tokens"] == 512


async def test_openai_chat_completion_applies_default_max_tokens(vllm_inference_adapter):
    """The configured default is still applied when the request carries neither
    max_tokens nor max_completion_tokens."""
    mock_client = MagicMock()
    mock_client.chat.completions.create = AsyncMock(
        return_value=OpenAIChatCompletion(
            id="chatcmpl-test",
            created=1,
            model="mock-model",
            choices=[
                OpenAIChoice(
                    message=OpenAIChatCompletionResponseMessage(content="ok"),
                    finish_reason="stop",
                    index=0,
                )
            ],
        )
    )

    params = OpenAIChatCompletionRequestWithExtraBody(
        model="mock-model",
        messages=[{"role": "user", "content": "What is the capital of France?"}],
        stream=False,
    )

    with patch.object(VLLMInferenceAdapter, "client", new_callable=PropertyMock) as mock_client_property:
        mock_client_property.return_value = mock_client
        await vllm_inference_adapter.openai_chat_completion(params)

    call_kwargs = mock_client.chat.completions.create.call_args.kwargs
    assert call_kwargs["max_tokens"] == 4096
