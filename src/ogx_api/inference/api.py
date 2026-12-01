# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

from collections.abc import AsyncIterator
from typing import Protocol, runtime_checkable

from ogx_api.datatypes import ProviderSpec
from ogx_api.messages.models import (
    AnthropicCountTokensRequest,
    AnthropicCountTokensResponse,
    AnthropicCreateMessageRequest,
    AnthropicMessageResponse,
    AnthropicStreamEvent,
)
from ogx_api.models import Model

from .models import (
    ChatCompletionMessageList,
    GetChatCompletionRequest,
    ListChatCompletionMessagesRequest,
    ListChatCompletionsRequest,
    ListOpenAIChatCompletionResponse,
    OpenAIChatCompletion,
    OpenAIChatCompletionChunk,
    OpenAIChatCompletionChunkWithReasoning,
    OpenAIChatCompletionRequestWithExtraBody,
    OpenAIChatCompletionWithReasoning,
    OpenAICompletion,
    OpenAICompletionRequestWithExtraBody,
    OpenAICompletionWithInputMessages,
    OpenAIEmbeddingsRequestWithExtraBody,
    OpenAIEmbeddingsResponse,
    RerankRequest,
    RerankResponse,
)
from .systemone import SystemOneRequest, SystemOneResponse


class ModelStore(Protocol):
    """Protocol for storing and retrieving model definitions."""

    async def get_model(self, identifier: str) -> Model: ...


@runtime_checkable
class InferenceProvider(Protocol):
    """
    This protocol defines the interface that should be implemented by all inference providers.
    """

    API_NAMESPACE: str = "Inference"

    model_store: ModelStore | None = None

    async def rerank(
        self,
        request: RerankRequest,
    ) -> RerankResponse:
        """Rerank a list of documents based on their relevance to a query."""
        raise NotImplementedError("Reranking is not implemented")
        return  # this is so mypy's safe-super rule will consider the method concrete

    async def judge(
        self,
        request: SystemOneRequest,
    ) -> SystemOneResponse:
        """Answer a SystemOne judgment request: calibrated questions about a piece of state.

        Default raises NotImplementedError so providers that do not serve decision models
        fail loudly instead of silently returning no answers.
        """
        raise NotImplementedError(f"{self.__class__.__name__} does not support SystemOne judgments")
        return  # this is so mypy's safe-super rule will consider the method concrete

    async def openai_completion(
        self,
        params: OpenAICompletionRequestWithExtraBody,
    ) -> OpenAICompletion | AsyncIterator[OpenAICompletion]:
        """Generate an OpenAI-compatible completion for the given prompt using the specified model."""
        ...

    async def openai_chat_completion(
        self,
        params: OpenAIChatCompletionRequestWithExtraBody,
    ) -> OpenAIChatCompletion | AsyncIterator[OpenAIChatCompletionChunk]:
        """Generate an OpenAI-compatible chat completion for the given messages using the specified model."""
        ...

    async def openai_chat_completions_with_reasoning(
        self,
        params: OpenAIChatCompletionRequestWithExtraBody,
    ) -> OpenAIChatCompletionWithReasoning | AsyncIterator[OpenAIChatCompletionChunkWithReasoning]:
        """Chat completion with reasoning token extraction.

        Internal method used by the Responses implementation when reasoning
        is requested. Returns internal wrapper types that carry reasoning
        alongside the CC response:
        - OpenAIChatCompletionWithReasoning (non-streaming)
        - AsyncIterator[OpenAIChatCompletionChunkWithReasoning] (streaming)
        These are defined in ogx_api.inference.models.

        Default raises NotImplementedError so unsupported providers fail
        loudly instead of silently returning no reasoning.
        """
        raise NotImplementedError(f"{self.__class__.__name__} does not support reasoning in chat completions")

    async def openai_embeddings(
        self,
        params: OpenAIEmbeddingsRequestWithExtraBody,
    ) -> OpenAIEmbeddingsResponse:
        """Generate OpenAI-compatible embeddings for the given input using the specified model."""
        ...

    async def anthropic_messages(
        self,
        params: AnthropicCreateMessageRequest,
    ) -> AnthropicMessageResponse | AsyncIterator[AnthropicStreamEvent]:
        """Handle Anthropic Messages API requests.

        Default raises NotImplementedError. OpenAIMixin provides translation via
        openai_chat_completion. Providers with native /v1/messages support
        (e.g., Anthropic, Meta AI, Ollama, vLLM, Fireworks, DeepSeek) use AnthropicMixin
        to forward directly to the provider's own /v1/messages endpoint.
        """
        raise NotImplementedError(f"{self.__class__.__name__} does not support anthropic messages")

    async def anthropic_count_tokens(
        self,
        params: AnthropicCountTokensRequest,
    ) -> AnthropicCountTokensResponse:
        """Count tokens for an Anthropic Messages API request.

        Default raises NotImplementedError.
        """
        raise NotImplementedError(f"{self.__class__.__name__} does not support anthropic count tokens")


class Inference(InferenceProvider):
    """Inference

    OGX Inference API for generating completions, chat completions, and embeddings.

    This API provides the raw interface to the underlying models. Four kinds of models are supported:
    - LLM models: these models generate "raw" and "chat" (conversational) completions.
    - Embedding models: these models generate embeddings to be used for semantic search.
    - Rerank models: these models reorder the documents based on their relevance to a query.
    - SystemOne (judgment/decision) models: these models answer calibrated questions about a
      piece of state (a probability, a choice, or a rubric score) instead of generating text.
    """

    # Set by the provider resolver when the impl is instantiated by the distribution system
    __provider_id__: str
    __provider_spec__: ProviderSpec

    async def initialize(self) -> None: ...

    async def shutdown(self) -> None: ...

    # Model management contract (the Models API surface is served through this impl);
    # providers and the InferenceRouter override these.
    async def register_model(self, model: Model) -> Model:
        """Register a model with this impl and return the (possibly modified) model."""
        raise NotImplementedError(f"{self.__class__.__name__} does not support model registration")

    async def unregister_model(self, model_id: str) -> None:
        """Remove a previously registered model from this impl."""
        raise NotImplementedError(f"{self.__class__.__name__} does not support model unregistration")

    async def list_models(self) -> list[Model] | None:
        """Return the models this impl serves, or None if the impl does not track them."""
        raise NotImplementedError(f"{self.__class__.__name__} does not support listing models")

    async def should_refresh_models(self) -> bool:
        """Whether the Stack should periodically re-query this impl for its model list."""
        raise NotImplementedError(f"{self.__class__.__name__} does not support model refresh")

    async def list_chat_completions(
        self,
        request: ListChatCompletionsRequest,
    ) -> ListOpenAIChatCompletionResponse:
        """List stored chat completions."""
        raise NotImplementedError("List chat completions is not implemented")

    async def get_chat_completion(self, request: GetChatCompletionRequest) -> OpenAICompletionWithInputMessages:
        """Retrieve a stored chat completion by its ID."""
        raise NotImplementedError("Get chat completion is not implemented")

    async def list_chat_completion_messages(
        self,
        request: ListChatCompletionMessagesRequest,
    ) -> ChatCompletionMessageList:
        """List messages from a stored chat completion."""
        raise NotImplementedError("List chat completion messages is not implemented")
