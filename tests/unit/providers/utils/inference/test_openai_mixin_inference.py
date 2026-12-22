# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from ogx_api import (
    OpenAIChatCompletionChunk,
    OpenAIChatCompletionRequestWithExtraBody,
    OpenAICompletionRequestWithExtraBody,
    OpenAIEmbeddingsRequestWithExtraBody,
    OpenAIUserMessageParam,
)
from ogx_api.messages.models import (
    AnthropicCountTokensRequest,
    AnthropicCreateMessageRequest,
    AnthropicCustomToolDef,
    AnthropicMessage,
    AnthropicMessageResponse,
    AnthropicTextBlock,
    AnthropicThinkingConfig,
    AnthropicUsage,
)


class TestOpenAIMixinAllowedModelsInference:
    """Test cases for allowed_models enforcement during inference requests"""

    async def test_inference_with_allowed_models(self, mixin, mock_client_context):
        """Test that all inference methods succeed with allowed models"""
        mixin.config.allowed_models = ["gpt-4", "text-davinci-003", "text-embedding-ada-002"]

        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(return_value=MagicMock())
        mock_client.completions.create = AsyncMock(return_value=MagicMock())
        mock_embedding_response = MagicMock()
        mock_embedding_response.data = [MagicMock(embedding=[0.1, 0.2, 0.3])]
        mock_embedding_response.usage = MagicMock(prompt_tokens=5, total_tokens=5)
        mock_client.embeddings.create = AsyncMock(return_value=mock_embedding_response)

        with mock_client_context(mixin, mock_client):
            # Test chat completion
            await mixin.openai_chat_completion(
                OpenAIChatCompletionRequestWithExtraBody(
                    model="gpt-4", messages=[OpenAIUserMessageParam(role="user", content="Hello")]
                )
            )
            mock_client.chat.completions.create.assert_called_once()

            # Test completion
            await mixin.openai_completion(
                OpenAICompletionRequestWithExtraBody(model="text-davinci-003", prompt="Hello")
            )
            mock_client.completions.create.assert_called_once()

            # Test embeddings
            await mixin.openai_embeddings(
                OpenAIEmbeddingsRequestWithExtraBody(model="text-embedding-ada-002", input="test text")
            )
            mock_client.embeddings.create.assert_called_once()

    async def test_inference_with_disallowed_models(self, mixin, mock_client_context):
        """Test that all inference methods fail with disallowed models"""
        mixin.config.allowed_models = ["gpt-4"]

        mock_client = MagicMock()

        with mock_client_context(mixin, mock_client):
            # Test chat completion with disallowed model
            with pytest.raises(ValueError, match="Model 'gpt-4-turbo' is not in the allowed models list"):
                await mixin.openai_chat_completion(
                    OpenAIChatCompletionRequestWithExtraBody(
                        model="gpt-4-turbo", messages=[OpenAIUserMessageParam(role="user", content="Hello")]
                    )
                )

            # Test completion with disallowed model
            with pytest.raises(ValueError, match="Model 'text-davinci-002' is not in the allowed models list"):
                await mixin.openai_completion(
                    OpenAICompletionRequestWithExtraBody(model="text-davinci-002", prompt="Hello")
                )

            # Test embeddings with disallowed model
            with pytest.raises(ValueError, match="Model 'text-embedding-3-large' is not in the allowed models list"):
                await mixin.openai_embeddings(
                    OpenAIEmbeddingsRequestWithExtraBody(model="text-embedding-3-large", input="test text")
                )

            mock_client.chat.completions.create.assert_not_called()
            mock_client.completions.create.assert_not_called()
            mock_client.embeddings.create.assert_not_called()

    async def test_inference_with_no_restrictions(self, mixin, mock_client_context):
        """Test that inference succeeds when allowed_models is None or empty list blocks all"""
        # Test with None (no restrictions)
        assert mixin.config.allowed_models is None
        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(return_value=MagicMock())

        with mock_client_context(mixin, mock_client):
            await mixin.openai_chat_completion(
                OpenAIChatCompletionRequestWithExtraBody(
                    model="any-model", messages=[OpenAIUserMessageParam(role="user", content="Hello")]
                )
            )
            mock_client.chat.completions.create.assert_called_once()

        # Test with empty list (blocks all models)
        mixin.config.allowed_models = []
        with mock_client_context(mixin, mock_client):
            with pytest.raises(ValueError, match="Model 'gpt-4' is not in the allowed models list"):
                await mixin.openai_chat_completion(
                    OpenAIChatCompletionRequestWithExtraBody(
                        model="gpt-4", messages=[OpenAIUserMessageParam(role="user", content="Hello")]
                    )
                )


class TestOpenAIMixinStreamOptionsInjection:
    """Test cases for automatic stream_options injection when telemetry is active"""

    async def test_chat_completion_injects_stream_options_when_telemetry_active(self, mixin, mock_client_context):
        """Test that stream_options is injected for streaming chat completion when telemetry is active"""
        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(return_value=MagicMock())

        # Mock OpenTelemetry span as recording
        mock_span = MagicMock()
        mock_span.is_recording.return_value = True

        with mock_client_context(mixin, mock_client):
            with patch("opentelemetry.trace.get_current_span", return_value=mock_span):
                await mixin.openai_chat_completion(
                    OpenAIChatCompletionRequestWithExtraBody(
                        model="gpt-4", messages=[OpenAIUserMessageParam(role="user", content="Hello")], stream=True
                    )
                )

                mock_client.chat.completions.create.assert_called_once()
                call_kwargs = mock_client.chat.completions.create.call_args[1]
                assert call_kwargs["stream_options"] == {"include_usage": True}

    async def test_chat_completion_preserves_existing_stream_options(self, mixin, mock_client_context):
        """Test that existing stream_options are preserved with include_usage added"""
        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(return_value=MagicMock())

        mock_span = MagicMock()
        mock_span.is_recording.return_value = True

        with mock_client_context(mixin, mock_client):
            with patch("opentelemetry.trace.get_current_span", return_value=mock_span):
                await mixin.openai_chat_completion(
                    OpenAIChatCompletionRequestWithExtraBody(
                        model="gpt-4",
                        messages=[OpenAIUserMessageParam(role="user", content="Hello")],
                        stream=True,
                        stream_options={"other_option": True},
                    )
                )

                call_kwargs = mock_client.chat.completions.create.call_args[1]
                assert call_kwargs["stream_options"] == {"other_option": True, "include_usage": True}

    async def test_chat_completion_no_injection_when_telemetry_inactive(self, mixin, mock_client_context):
        """Test that stream_options is NOT injected when telemetry is inactive"""
        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(return_value=MagicMock())

        # Mock OpenTelemetry span as not recording
        mock_span = MagicMock()
        mock_span.is_recording.return_value = False

        with mock_client_context(mixin, mock_client):
            with patch("opentelemetry.trace.get_current_span", return_value=mock_span):
                await mixin.openai_chat_completion(
                    OpenAIChatCompletionRequestWithExtraBody(
                        model="gpt-4", messages=[OpenAIUserMessageParam(role="user", content="Hello")], stream=True
                    )
                )

                call_kwargs = mock_client.chat.completions.create.call_args[1]
                assert "stream_options" not in call_kwargs or call_kwargs["stream_options"] is None

    async def test_chat_completion_no_injection_when_not_streaming(self, mixin, mock_client_context):
        """Test that stream_options is NOT injected for non-streaming requests"""
        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(return_value=MagicMock())

        mock_span = MagicMock()
        mock_span.is_recording.return_value = True

        with mock_client_context(mixin, mock_client):
            with patch("opentelemetry.trace.get_current_span", return_value=mock_span):
                await mixin.openai_chat_completion(
                    OpenAIChatCompletionRequestWithExtraBody(
                        model="gpt-4", messages=[OpenAIUserMessageParam(role="user", content="Hello")], stream=False
                    )
                )

                call_kwargs = mock_client.chat.completions.create.call_args[1]
                assert "stream_options" not in call_kwargs or call_kwargs["stream_options"] is None

    async def test_completion_injects_stream_options_when_telemetry_active(self, mixin, mock_client_context):
        """Test that stream_options is injected for streaming completion when telemetry is active"""
        mock_client = MagicMock()
        mock_client.completions.create = AsyncMock(return_value=MagicMock())

        mock_span = MagicMock()
        mock_span.is_recording.return_value = True

        with mock_client_context(mixin, mock_client):
            with patch("opentelemetry.trace.get_current_span", return_value=mock_span):
                await mixin.openai_completion(
                    OpenAICompletionRequestWithExtraBody(model="text-davinci-003", prompt="Hello", stream=True)
                )

                mock_client.completions.create.assert_called_once()
                call_kwargs = mock_client.completions.create.call_args[1]
                assert call_kwargs["stream_options"] == {"include_usage": True}

    async def test_completion_no_injection_when_telemetry_inactive(self, mixin, mock_client_context):
        """Test that stream_options is NOT injected for completion when telemetry is inactive"""
        mock_client = MagicMock()
        mock_client.completions.create = AsyncMock(return_value=MagicMock())

        mock_span = MagicMock()
        mock_span.is_recording.return_value = False

        with mock_client_context(mixin, mock_client):
            with patch("opentelemetry.trace.get_current_span", return_value=mock_span):
                await mixin.openai_completion(
                    OpenAICompletionRequestWithExtraBody(model="text-davinci-003", prompt="Hello", stream=True)
                )

                call_kwargs = mock_client.completions.create.call_args[1]
                assert "stream_options" not in call_kwargs or call_kwargs["stream_options"] is None

    async def test_params_not_mutated(self, mixin, mock_client_context):
        """Test that original params object is not mutated when stream_options is injected"""
        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(return_value=MagicMock())

        mock_span = MagicMock()
        mock_span.is_recording.return_value = True

        original_params = OpenAIChatCompletionRequestWithExtraBody(
            model="gpt-4", messages=[OpenAIUserMessageParam(role="user", content="Hello")], stream=True
        )

        with mock_client_context(mixin, mock_client):
            with patch("opentelemetry.trace.get_current_span", return_value=mock_span):
                await mixin.openai_chat_completion(original_params)

                # Original params should not be modified
                assert original_params.stream_options is None

    async def test_chat_completion_overrides_include_usage_false(self, mixin, mock_client_context):
        """Test that include_usage=False is overridden when telemetry is active"""
        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(return_value=MagicMock())

        mock_span = MagicMock()
        mock_span.is_recording.return_value = True

        with mock_client_context(mixin, mock_client):
            with patch("opentelemetry.trace.get_current_span", return_value=mock_span):
                await mixin.openai_chat_completion(
                    OpenAIChatCompletionRequestWithExtraBody(
                        model="gpt-4",
                        messages=[OpenAIUserMessageParam(role="user", content="Hello")],
                        stream=True,
                        stream_options={"include_usage": False},
                    )
                )

                call_kwargs = mock_client.chat.completions.create.call_args[1]
                # Telemetry must override False to ensure complete metrics
                assert call_kwargs["stream_options"]["include_usage"] is True

    async def test_no_injection_when_provider_doesnt_support_stream_options(self, mixin, mock_client_context):
        """Test that stream_options is NOT injected when provider doesn't support it"""
        # Set supports_stream_options to False (like Ollama/vLLM)
        mixin.supports_stream_options = False

        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(return_value=MagicMock())

        # Mock OpenTelemetry span as recording (telemetry is active)
        mock_span = MagicMock()
        mock_span.is_recording.return_value = True

        with mock_client_context(mixin, mock_client):
            with patch("opentelemetry.trace.get_current_span", return_value=mock_span):
                await mixin.openai_chat_completion(
                    OpenAIChatCompletionRequestWithExtraBody(
                        model="gpt-4", messages=[OpenAIUserMessageParam(role="user", content="Hello")], stream=True
                    )
                )

                call_kwargs = mock_client.chat.completions.create.call_args[1]
                # Should NOT inject stream_options even though telemetry is active
                assert "stream_options" not in call_kwargs or call_kwargs["stream_options"] is None

    async def test_completion_no_injection_when_provider_doesnt_support_stream_options(
        self, mixin, mock_client_context
    ):
        """Test that stream_options is NOT injected for completion when provider doesn't support it"""
        # Set supports_stream_options to False (like Ollama/vLLM)
        mixin.supports_stream_options = False

        mock_client = MagicMock()
        mock_client.completions.create = AsyncMock(return_value=MagicMock())

        # Mock OpenTelemetry span as recording (telemetry is active)
        mock_span = MagicMock()
        mock_span.is_recording.return_value = True

        with mock_client_context(mixin, mock_client):
            with patch("opentelemetry.trace.get_current_span", return_value=mock_span):
                await mixin.openai_completion(
                    OpenAICompletionRequestWithExtraBody(model="text-davinci-003", prompt="Hello", stream=True)
                )

                call_kwargs = mock_client.completions.create.call_args[1]
                # Should NOT inject stream_options even though telemetry is active
                assert "stream_options" not in call_kwargs or call_kwargs["stream_options"] is None


class TestOpenAIMixinChatCompletionParams:
    async def test_chat_completion_with_top_p(self, mixin, mock_client_context):
        """Test that top_p is properly passed to the OpenAI client"""
        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(return_value=MagicMock())

        top_p_value = 0.9

        with mock_client_context(mixin, mock_client):
            await mixin.openai_chat_completion(
                OpenAIChatCompletionRequestWithExtraBody(
                    model="gpt-4",
                    messages=[OpenAIUserMessageParam(role="user", content="Hello")],
                    top_p=top_p_value,
                )
            )

            mock_client.chat.completions.create.assert_called_once()
            call_kwargs = mock_client.chat.completions.create.call_args[1]
            assert call_kwargs["top_p"] == top_p_value


class TestOpenAIMixinPromptCacheKey:
    """Test cases for prompt_cache_key parameter propagation"""

    async def test_chat_completion_with_prompt_cache_key(self, mixin, mock_client_context):
        """Test that prompt_cache_key is properly passed to the OpenAI client"""
        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(return_value=MagicMock())

        cache_key = "test-cache-key-123"

        with mock_client_context(mixin, mock_client):
            await mixin.openai_chat_completion(
                OpenAIChatCompletionRequestWithExtraBody(
                    model="gpt-4",
                    messages=[OpenAIUserMessageParam(role="user", content="Hello")],
                    prompt_cache_key=cache_key,
                )
            )

            mock_client.chat.completions.create.assert_called_once()
            call_kwargs = mock_client.chat.completions.create.call_args[1]
            assert call_kwargs["prompt_cache_key"] == cache_key


class TestOpenAIMixinServiceTier:
    """Test cases for service_tier parameter in OpenAIMixin"""

    async def test_chat_completion_passes_service_tier_to_openai(self, mixin, mock_client_context):
        """Test that service_tier parameter is passed to OpenAI client for chat completion"""
        from ogx_api.inference import ServiceTier

        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(return_value=MagicMock())

        with mock_client_context(mixin, mock_client):
            await mixin.openai_chat_completion(
                OpenAIChatCompletionRequestWithExtraBody(
                    model="gpt-4",
                    messages=[OpenAIUserMessageParam(role="user", content="Hello")],
                    service_tier=ServiceTier.priority,
                )
            )

            mock_client.chat.completions.create.assert_called_once()
            call_kwargs = mock_client.chat.completions.create.call_args[1]
            assert call_kwargs["service_tier"] == ServiceTier.priority


class TestOpenAIMixinTopLogprobs:
    """Test cases for top_logprobs parameter in chat completion requests"""

    async def test_chat_completion_with_top_logprobs_value_5(self, mixin, mock_client_context):
        """Test that top_logprobs=5 is properly passed to the OpenAI client"""
        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(return_value=MagicMock())

        with mock_client_context(mixin, mock_client):
            await mixin.openai_chat_completion(
                OpenAIChatCompletionRequestWithExtraBody(
                    model="gpt-4",
                    messages=[OpenAIUserMessageParam(role="user", content="Hello")],
                    top_logprobs=5,
                )
            )

            mock_client.chat.completions.create.assert_called_once()
            call_kwargs = mock_client.chat.completions.create.call_args[1]
            assert call_kwargs["top_logprobs"] == 5

    async def test_chat_completion_with_top_logprobs_boundary_min(self, mixin, mock_client_context):
        """Test that top_logprobs=0 (minimum) is properly passed to the OpenAI client"""
        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(return_value=MagicMock())

        with mock_client_context(mixin, mock_client):
            await mixin.openai_chat_completion(
                OpenAIChatCompletionRequestWithExtraBody(
                    model="gpt-4",
                    messages=[OpenAIUserMessageParam(role="user", content="Hello")],
                    top_logprobs=0,
                )
            )

            mock_client.chat.completions.create.assert_called_once()
            call_kwargs = mock_client.chat.completions.create.call_args[1]
            assert call_kwargs["top_logprobs"] == 0

    async def test_chat_completion_with_top_logprobs_boundary_max(self, mixin, mock_client_context):
        """Test that top_logprobs=20 (maximum) is properly passed to the OpenAI client"""
        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(return_value=MagicMock())

        with mock_client_context(mixin, mock_client):
            await mixin.openai_chat_completion(
                OpenAIChatCompletionRequestWithExtraBody(
                    model="gpt-4",
                    messages=[OpenAIUserMessageParam(role="user", content="Hello")],
                    top_logprobs=20,
                )
            )

            mock_client.chat.completions.create.assert_called_once()
            call_kwargs = mock_client.chat.completions.create.call_args[1]
            assert call_kwargs["top_logprobs"] == 20


class TestOpenAIMixinUserProvidedStreamOptions:
    """Test cases for user-provided stream_options parameter handling"""

    async def test_user_stream_options_passed_through_when_telemetry_inactive(self, mixin, mock_client_context):
        """Test that user-provided stream_options are passed through unchanged when telemetry is inactive"""
        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(return_value=MagicMock())

        mock_span = MagicMock()
        mock_span.is_recording.return_value = False

        # OpenAI stream_options supports include_usage (bool) and include_obfuscation (bool)
        # Using dict[str, Any] allows for future extensions and provider-specific options
        user_stream_options = {"include_obfuscation": True, "custom_field": 123}

        with mock_client_context(mixin, mock_client):
            with patch("opentelemetry.trace.get_current_span", return_value=mock_span):
                await mixin.openai_chat_completion(
                    OpenAIChatCompletionRequestWithExtraBody(
                        model="gpt-4",
                        messages=[OpenAIUserMessageParam(role="user", content="Hello")],
                        stream=True,
                        stream_options=user_stream_options,
                    )
                )

                call_kwargs = mock_client.chat.completions.create.call_args[1]
                # User's stream_options should be passed through unchanged
                assert call_kwargs["stream_options"] == user_stream_options

    async def test_user_stream_options_include_usage_false_overridden_by_telemetry(self, mixin, mock_client_context):
        """Test that include_usage=False is overridden to True when telemetry is active"""
        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(return_value=MagicMock())

        mock_span = MagicMock()
        mock_span.is_recording.return_value = True

        with mock_client_context(mixin, mock_client):
            with patch("opentelemetry.trace.get_current_span", return_value=mock_span):
                await mixin.openai_chat_completion(
                    OpenAIChatCompletionRequestWithExtraBody(
                        model="gpt-4",
                        messages=[OpenAIUserMessageParam(role="user", content="Hello")],
                        stream=True,
                        stream_options={"include_usage": False, "other_option": True},
                    )
                )

                call_kwargs = mock_client.chat.completions.create.call_args[1]
                # Telemetry must override include_usage to True
                assert call_kwargs["stream_options"]["include_usage"] is True
                # Other options should be preserved
                assert call_kwargs["stream_options"]["other_option"] is True


class TestOpenAIMixinAnthropicCountTokens:
    """Test cases for anthropic_count_tokens via anthropic_messages translation"""

    async def test_count_tokens_returns_input_tokens(self, mixin, mock_client_context):
        """Test that count tokens delegates to anthropic_messages with max_tokens=1"""
        mock_response = AnthropicMessageResponse(
            id="msg_test",
            content=[AnthropicTextBlock(text="Hi")],
            model="gpt-4",
            stop_reason="max_tokens",
            usage=AnthropicUsage(input_tokens=42, output_tokens=1),
        )

        original_anthropic_messages = mixin.anthropic_messages
        mixin.anthropic_messages = AsyncMock(return_value=mock_response)

        request = AnthropicCountTokensRequest(
            model="gpt-4",
            messages=[AnthropicMessage(role="user", content="Hello")],
        )
        result = await mixin.anthropic_count_tokens(request)

        assert result.input_tokens == 42
        mixin.anthropic_messages.assert_awaited_once()
        call_args = mixin.anthropic_messages.call_args[0][0]
        assert call_args.max_tokens == 1
        mixin.anthropic_messages = original_anthropic_messages

    async def test_count_tokens_with_system_and_tools(self, mixin, mock_client_context):
        """Test that count tokens passes system prompt and tools through"""
        mock_response = AnthropicMessageResponse(
            id="msg_test",
            content=[AnthropicTextBlock(text="Hi")],
            model="gpt-4",
            stop_reason="max_tokens",
            usage=AnthropicUsage(input_tokens=100, output_tokens=1),
        )

        original_anthropic_messages = mixin.anthropic_messages
        mixin.anthropic_messages = AsyncMock(return_value=mock_response)

        request = AnthropicCountTokensRequest(
            model="gpt-4",
            system=[AnthropicTextBlock(text="You are helpful.")],
            messages=[AnthropicMessage(role="user", content="Count me")],
            tools=[AnthropicCustomToolDef(name="calculator", input_schema={"type": "object"})],
        )
        result = await mixin.anthropic_count_tokens(request)

        assert result.input_tokens == 100
        call_args = mixin.anthropic_messages.call_args[0][0]
        assert call_args.system is not None
        assert call_args.tools is not None
        mixin.anthropic_messages = original_anthropic_messages

    async def test_count_tokens_includes_cached_input_tokens(self, mixin, mock_client_context):
        """Backends with prompt-prefix caching (e.g. llama.cpp's unified KV) report the
        cached portion as cache_read_input_tokens, excluded from input_tokens; the count
        covers the whole prompt, so it is added back."""
        mock_response = AnthropicMessageResponse(
            id="msg_test",
            content=[AnthropicTextBlock(text="Hi")],
            model="gpt-4",
            stop_reason="max_tokens",
            usage=AnthropicUsage(input_tokens=4, output_tokens=1, cache_read_input_tokens=8),
        )

        original_anthropic_messages = mixin.anthropic_messages
        mixin.anthropic_messages = AsyncMock(return_value=mock_response)

        request = AnthropicCountTokensRequest(
            model="gpt-4",
            messages=[AnthropicMessage(role="user", content="Hello")],
        )
        result = await mixin.anthropic_count_tokens(request)

        assert result.input_tokens == 12
        mixin.anthropic_messages = original_anthropic_messages


class TestOpenAIMixinAnthropicThinking:
    """anthropic_messages() maps thinking onto reasoning_effort for reasoning models only."""

    @staticmethod
    def _completion(message: SimpleNamespace) -> SimpleNamespace:
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="stop")],
            usage=None,
        )

    @staticmethod
    def _request(model: str, thinking: AnthropicThinkingConfig | None) -> AnthropicCreateMessageRequest:
        return AnthropicCreateMessageRequest(
            model=model,
            messages=[AnthropicMessage(role="user", content="What is 6 x 7?")],
            max_tokens=8192,
            thinking=thinking,
        )

    async def test_reasoning_model_gets_reasoning_effort_and_returns_thinking(self, mixin):
        message = SimpleNamespace(content="42", tool_calls=None, reasoning_content="6 times 7.")
        mixin.openai_chat_completion = AsyncMock(return_value=self._completion(message))

        response = await mixin.anthropic_messages(
            self._request("gpt-oss-20b", AnthropicThinkingConfig(type="enabled", budget_tokens=10000))
        )

        assert mixin.openai_chat_completion.call_args[0][0].reasoning_effort == "high"
        assert [b.type for b in response.content] == ["thinking", "text"]
        assert response.content[0].thinking == "6 times 7."

    async def test_model_that_cannot_reason_is_rejected_before_any_backend_call(self, mixin):
        mixin.openai_chat_completion = AsyncMock()

        with pytest.raises(ValueError, match="'gpt-4o' is not known to support reasoning"):
            await mixin.anthropic_messages(
                self._request("gpt-4o", AnthropicThinkingConfig(type="enabled", budget_tokens=4096))
            )

        mixin.openai_chat_completion.assert_not_awaited()

    async def test_without_thinking_reasoning_is_not_surfaced(self, mixin):
        message = SimpleNamespace(content="42", tool_calls=None, reasoning_content="Hidden.")
        mixin.openai_chat_completion = AsyncMock(return_value=self._completion(message))

        response = await mixin.anthropic_messages(self._request("gpt-oss-20b", None))

        assert mixin.openai_chat_completion.call_args[0][0].reasoning_effort is None
        assert [b.type for b in response.content] == ["text"]


class TestOpenAIMixinAnthropicStreamingUsage:
    """Streaming anthropic_messages() must report real usage in message_delta."""

    @staticmethod
    def _chunk(**fields: object) -> OpenAIChatCompletionChunk:
        return OpenAIChatCompletionChunk.model_validate(
            {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 0, "model": "gpt-4o", **fields}
        )

    async def test_streaming_requests_usage_and_reports_it(self, mixin, mock_client_context):
        chunks = [
            self._chunk(choices=[{"index": 0, "delta": {"role": "assistant", "content": "Hi"}, "finish_reason": None}]),
            self._chunk(choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}]),
        ]
        usage_chunk = self._chunk(choices=[], usage={"prompt_tokens": 25, "completion_tokens": 3, "total_tokens": 28})

        async def create(**kwargs):
            # Like OpenAI, only send the usage chunk when include_usage is requested.
            async def stream():
                for chunk in chunks:
                    yield chunk
                if (kwargs.get("stream_options") or {}).get("include_usage"):
                    yield usage_chunk

            return stream()

        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(side_effect=create)
        not_recording_span = MagicMock()
        not_recording_span.is_recording.return_value = False

        with mock_client_context(mixin, mock_client):
            with patch("opentelemetry.trace.get_current_span", return_value=not_recording_span):
                stream = await mixin.anthropic_messages(
                    AnthropicCreateMessageRequest(
                        model="gpt-4o",
                        max_tokens=64,
                        stream=True,
                        messages=[AnthropicMessage(role="user", content="Hello")],
                    )
                )
                events = [event async for event in stream]

        assert mock_client.chat.completions.create.call_args[1]["stream_options"] == {"include_usage": True}
        message_delta = next(event for event in events if event.type == "message_delta")
        assert message_delta.usage.input_tokens == 25
        assert message_delta.usage.output_tokens == 3

    async def test_streaming_keeps_translated_stream_options(self, mixin):
        from ogx.providers.utils.inference import anthropic_translation

        translate = anthropic_translation.anthropic_request_to_openai

        def translate_with_stream_options(params, **kwargs):
            openai_params = translate(params, **kwargs)
            openai_params.stream_options = {"include_obfuscation": False}
            return openai_params

        mixin.openai_chat_completion = AsyncMock(side_effect=RuntimeError("stop after the request is built"))
        with patch.object(anthropic_translation, "anthropic_request_to_openai", translate_with_stream_options):
            with pytest.raises(RuntimeError):
                await mixin.anthropic_messages(
                    AnthropicCreateMessageRequest(
                        model="gpt-4o",
                        max_tokens=64,
                        stream=True,
                        messages=[AnthropicMessage(role="user", content="Hello")],
                    )
                )

        assert mixin.openai_chat_completion.call_args[0][0].stream_options == {
            "include_obfuscation": False,
            "include_usage": True,
        }

    async def test_non_streaming_request_sends_no_stream_options(self, mixin):
        completion = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Hi", tool_calls=None), finish_reason="stop")],
            usage=None,
        )
        mixin.openai_chat_completion = AsyncMock(return_value=completion)

        await mixin.anthropic_messages(
            AnthropicCreateMessageRequest(
                model="gpt-4o", max_tokens=64, messages=[AnthropicMessage(role="user", content="Hello")]
            )
        )

        assert mixin.openai_chat_completion.call_args[0][0].stream_options is None
