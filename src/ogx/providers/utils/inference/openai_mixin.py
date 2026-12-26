# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

import asyncio
import base64
import ssl
import uuid
import weakref
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import AsyncIterator, Iterable
from typing import Any

import httpx2
from openai import AsyncOpenAI, DefaultAsyncHttpxClient
from openai.types.chat import ChatCompletionChunk
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from ogx.core.request_headers import NeedsRequestProviderData
from ogx.core.routing_tables.models import ModelsRoutingTable
from ogx.log import get_logger
from ogx.providers.utils.inference.http_client import (
    _merge_network_config_into_client,
    build_network_client_kwargs,
)
from ogx.providers.utils.inference.model_registry import RemoteInferenceProviderConfig
from ogx.providers.utils.inference.models_dev_registry import supports_reasoning
from ogx.providers.utils.inference.openai_compat import (
    get_stream_options_for_telemetry,
    prepare_openai_completion_params,
)
from ogx.providers.utils.inference.prompt_adapter import localize_image_content
from ogx.providers.utils.inference.stream_utils import close_async_stream
from ogx_api import (
    Model,
    ModelType,
    OpenAIChatCompletion,
    OpenAIChatCompletionChunk,
    OpenAIChatCompletionRequestWithExtraBody,
    OpenAICompletion,
    OpenAICompletionRequestWithExtraBody,
    OpenAIEmbeddingData,
    OpenAIEmbeddingsRequestWithExtraBody,
    OpenAIEmbeddingsResponse,
    OpenAIEmbeddingUsage,
    OpenAIMessageParam,
    validate_embeddings_input_is_text,
)
from ogx_api.common.errors import ImageFetchError
from ogx_api.messages.models import (
    AnthropicCountTokensRequest,
    AnthropicCountTokensResponse,
    AnthropicCreateMessageRequest,
    AnthropicMessageResponse,
    AnthropicStreamEvent,
)

logger = get_logger(name=__name__, category="providers::utils")

# Upper bound on the clients one provider keeps for different (api_key, base_url) pairs.
MAX_CACHED_CLIENTS = 128

# asyncio only holds weak references to tasks, so keep the pending closes alive here.
_pending_closes: set[asyncio.Task[None]] = set()


def _close_http_client(http_client: httpx2.AsyncClient) -> None:
    """Close the HTTP client of a garbage-collected AsyncOpenAI client."""
    if http_client.is_closed:
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        # Not on an event loop, so aclose() can't run; the sockets close when they are collected.
        return
    task = loop.create_task(http_client.aclose())
    _pending_closes.add(task)
    task.add_done_callback(_pending_closes.discard)


class OpenAIMixin(NeedsRequestProviderData, ABC, BaseModel):
    """
    Mixin class that provides OpenAI-specific functionality for inference providers.
    This class handles direct OpenAI API calls using the AsyncOpenAI client.

    This is an abstract base class that requires child classes to implement:
    - get_base_url(): Method to retrieve the OpenAI-compatible API base URL

    The behavior of this class can be customized by child classes in the following ways:
    - overwrite_completion_id: If True, overwrites the 'id' field in OpenAI responses
    - download_images: If True, downloads images and converts to base64 for providers that require it
    - _add_telemetry_stream_options: Adds the telemetry stream_options for
      streaming requests; backends that reject the parameter override it to
      skip the injection, and strip client- or translation-provided values in
      their own request sanitization
    - embedding_model_metadata: A dictionary mapping model IDs to their embedding metadata
    - construct_model_from_identifier: Method to construct a Model instance corresponding to the given identifier
    - provider_data_api_key_field: Optional field name in provider data to look for API key
    - list_provider_model_ids: Method to list available models from the provider
    - get_extra_client_params: Method to provide extra parameters to the AsyncOpenAI client

    Expected Dependencies:
    - self.model_store: Injected by the OGX distribution system at runtime.
      Used by check_model_availability() to check pre-registered models. Model name ->
      provider model id resolution is NOT done here: InferenceRouter resolves params.model
      to the provider_resource_id before calling any provider method, so provider code can
      assume params.model is already the provider-specific id.
    """

    # Allow extra fields so the routing infra can inject model_store, __provider_id__, etc.
    # Allow arbitrary types for shared_ssl_context
    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)

    config: RemoteInferenceProviderConfig

    # Allow subclasses to control whether to overwrite the 'id' field in OpenAI responses
    # is overwritten with a client-side generated id.
    #
    # This is useful for providers that do not return a unique id in the response.
    overwrite_completion_id: bool = False

    # Allow subclasses to control whether to download images and convert to base64
    # for providers that require base64 encoded images instead of URLs.
    download_images: bool = False

    # Some providers (e.g. Gemini's OpenAI-compatible endpoint) violate the OpenAI spec by
    # including usage in every streaming chunk instead of only the final empty-choices chunk.
    # Set to True to strip usage from all intermediate chunks and emit a single compliant
    # final usage chunk, preventing callers from overcounting tokens.
    coalesce_streaming_usage: bool = False

    # Allow subclasses to control whether the provider supports tokenized embeddings input
    # Set to True for providers that support pre-tokenized input (list[int] and list[list[int]])
    supports_tokenized_embeddings_input: bool = False

    # Embedding model metadata for this provider
    # Can be set by subclasses or instances to provide embedding models
    # Format: {"model_id": {"embedding_dimension": 1536, "context_length": 8192}}
    embedding_model_metadata: dict[str, dict[str, int]] = {}

    _model_cache: dict[str, Model] = PrivateAttr(default_factory=dict)

    # Optional field name in provider data to look for API key, which takes precedence
    provider_data_api_key_field: str | None = None

    # Shared SSL context for all calls to improve performance
    # SSL context construction touches disk and is expensive
    # Trade-off: SSL context changes require server restart
    shared_ssl_context: ssl.SSLContext | bool = Field(default_factory=ssl.create_default_context, exclude=True)

    _clients: OrderedDict[tuple[str, str], AsyncOpenAI] = PrivateAttr(default_factory=OrderedDict)

    # these are injected by the distribution system at runtime to provide model registry functionality
    __provider_id__: str
    model_store: ModelsRoutingTable | None = None

    def get_api_key(self) -> str | None:
        """
        Get the API key.

        :return: The API key as a string, or None if not set
        """
        if self.config.auth_credential is None:
            return None
        return self.config.auth_credential.get_secret_value()

    @abstractmethod
    def get_base_url(self) -> str:
        """
        Get the OpenAI-compatible API base URL.

        This method must be implemented by child classes to provide the base URL
        for the OpenAI API or compatible endpoints (e.g., "https://api.openai.com/v1").

        :return: The base URL as a string
        """
        pass

    def get_extra_client_params(self) -> dict[str, Any]:
        """
        Get any extra parameters to pass to the AsyncOpenAI client.

        Child classes can override this method to provide additional parameters
        such as custom http_client, timeout settings, proxies, etc.

        Note: Network configuration from config.network is automatically applied
        in the client property. This method is for provider-specific customizations.

        :return: A dictionary of extra parameters
        """
        return {}

    def _get_extra_request_headers(self) -> dict[str, str] | None:
        """Get extra headers to inject on individual outgoing API calls.

        Child classes can override this to inject per-request headers (e.g. tenant
        identity for upstream gateway fair scheduling). Unlike get_extra_client_params,
        these headers are evaluated per-request so they can vary by authenticated user.

        :return: A dictionary of extra headers, or None
        """
        return None

    def construct_model_from_identifier(self, identifier: str) -> Model:
        """
        Construct a Model instance corresponding to the given identifier

        Child classes can override this to customize model typing/metadata.

        :param identifier: The provider's model identifier
        :return: A Model instance
        """
        if metadata := self.embedding_model_metadata.get(identifier):
            return Model(
                provider_id=self.__provider_id__,
                provider_resource_id=identifier,
                identifier=identifier,
                model_type=ModelType.embedding,
                metadata=metadata,
            )
        return Model(
            provider_id=self.__provider_id__,
            provider_resource_id=identifier,
            identifier=identifier,
            model_type=ModelType.llm,
        )

    async def list_provider_model_ids(self) -> Iterable[str]:
        """
        List available models from the provider.

        Child classes can override this method to provide a custom implementation
        for listing models. The default implementation uses the AsyncOpenAI client
        to list models from the OpenAI-compatible endpoint.

        :return: An iterable of model IDs or None if not implemented
        """
        return [m.id async for m in self.client.models.list()]

    async def initialize(self) -> None:
        """
        Initialize the OpenAI mixin.

        This method provides a default implementation that does nothing.
        Subclasses can override this method to perform initialization tasks
        such as setting up clients, validating configurations, etc.
        """
        pass

    async def shutdown(self) -> None:
        """Shutdown the OpenAI mixin, closing all cached HTTP clients."""
        for client in self._clients.values():
            await client.close()
        self._clients.clear()

    @property
    def client(self) -> AsyncOpenAI:
        """
        Get an AsyncOpenAI client instance.

        Caches one client per (api_key, base_url) for connection reuse, so
        requests that switch between keys (e.g. per-request provider_data)
        reuse the client already built for their key. Past MAX_CACHED_CLIENTS,
        the least recently used client is dropped. Its connections are closed
        once nothing uses it, so requests and streams in flight can finish.
        """

        api_key = self._get_api_key_from_config_or_provider_data()
        if not api_key:
            message = "API key not provided."
            provider_id = getattr(self, "__provider_id__", None)
            if provider_id:
                message += f' Please provide a valid API key in the provider data header, e.g. x-ogx-provider-data: {{"{provider_id}_api_key": "<API_KEY>"}}.'
            elif self.provider_data_api_key_field:
                message += f' Please provide a valid API key in the provider data header, e.g. x-ogx-provider-data: {{"{self.provider_data_api_key_field}": "<API_KEY>"}}.'
            raise ValueError(message)

        base_url = self.get_base_url()
        cache_key = (api_key, base_url)

        cached_client = self._clients.get(cache_key)
        if cached_client is not None:
            self._clients.move_to_end(cache_key)
            return cached_client

        extra_params = self.get_extra_client_params()
        network_kwargs = build_network_client_kwargs(self.config.network)
        # A provider may pass one http_client to every OpenAI client (e.g. Bedrock SigV4),
        # so evicting one of them must not close it.
        owns_http_client = "http_client" not in extra_params

        if "http_client" in extra_params:
            if network_kwargs:
                extra_params["http_client"] = _merge_network_config_into_client(
                    extra_params["http_client"], self.config.network
                )
        elif network_kwargs:
            extra_params["http_client"] = httpx2.AsyncClient(**network_kwargs)
        else:
            extra_params["http_client"] = DefaultAsyncHttpxClient(verify=self.shared_ssl_context)

        client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            **extra_params,
        )

        if owns_http_client:
            weakref.finalize(client, _close_http_client, extra_params["http_client"]).atexit = False

        self._clients[cache_key] = client
        if len(self._clients) > MAX_CACHED_CLIENTS:
            self._clients.popitem(last=False)
        return client

    def _build_httpx_client_kwargs(self, default_timeout: float | None = None) -> dict[str, Any]:
        """Build ``httpx2.AsyncClient`` kwargs for ad-hoc calls outside the OpenAI client.

        Health checks, Anthropic passthrough and rerank build their own client, which must
        apply ``config.network`` (proxy, TLS, headers, timeout, pool limits). TLS verification
        uses the shared SSL context unless ``network.tls`` configures its own, so setting only a
        proxy, headers, a timeout or limits does not silently change how certificates are checked.

        ``default_timeout`` (seconds) is the call's own timeout and only applies when
        ``network.timeout`` is unset: an operator-configured timeout takes precedence.
        """
        kwargs = build_network_client_kwargs(self.config.network)
        kwargs.setdefault("verify", self.shared_ssl_context)
        if default_timeout is not None:
            kwargs.setdefault("timeout", httpx2.Timeout(default_timeout))
        return kwargs

    def _get_api_key_from_config_or_provider_data(self) -> str | None:
        api_key = self.get_api_key()

        if self.provider_data_api_key_field:
            provider_data = self.get_request_provider_data()
            if provider_data and getattr(provider_data, self.provider_data_api_key_field, None):
                value = getattr(provider_data, self.provider_data_api_key_field)
                api_key = value.get_secret_value()

        return api_key

    def _validate_model_allowed(self, provider_model_id: str) -> None:
        """
        Validate that the model is in the allowed_models list if configured.

        :param provider_model_id: The provider-specific model ID to validate
        :raises ValueError: If the model is not in the allowed_models list
        """
        if self.config.allowed_models is not None and provider_model_id not in self.config.allowed_models:
            raise ValueError(
                f"Model '{provider_model_id}' is not in the allowed models list. "
                f"Allowed models: {self.config.allowed_models}"
            )

    async def _postprocess_chunk(self, resp: Any, stream: bool | None) -> Any:
        if stream:
            new_id = f"cltsd-{uuid.uuid4()}" if self.overwrite_completion_id else None
            fix_usage = self.coalesce_streaming_usage

            async def _gen():
                last_usage = None
                last_id = None
                last_created = None
                last_model = None
                try:
                    async for chunk in resp:
                        if (
                            isinstance(chunk, ChatCompletionChunk)
                            and not chunk.object
                            and not chunk.choices
                            and chunk.usage is None
                        ):
                            # Azure OpenAI emits prompt-filter results as an
                            # initial chunk with an empty object discriminator,
                            # empty choices, and zeroed identifying fields. It
                            # carries no completion data and violates the wire
                            # contract, so strict clients can't consume it (the
                            # generated OGX client falls back to raw dicts).
                            # Drop it instead of forwarding an out-of-spec
                            # event; the filter results are not part of the
                            # OGX API surface.
                            continue
                        if new_id:
                            chunk.id = new_id
                        if fix_usage and chunk.usage is not None:
                            last_usage = chunk.usage
                            last_id = chunk.id
                            last_created = chunk.created
                            last_model = chunk.model
                            chunk.usage = None
                        yield chunk
                    if fix_usage and last_usage is not None:
                        yield ChatCompletionChunk(
                            id=last_id,
                            choices=[],
                            created=last_created,
                            model=last_model,
                            object="chat.completion.chunk",
                            usage=last_usage,
                        )
                finally:
                    await close_async_stream(resp)

            return _gen()
        else:
            if self.overwrite_completion_id:
                resp.id = f"cltsd-{uuid.uuid4()}"
            return resp

    def _add_telemetry_stream_options(
        self, stream_options: dict[str, Any] | None, is_streaming: bool
    ) -> dict[str, Any] | None:
        """Finalize stream_options for the wire, adding the telemetry usage request.

        Backends that reject the stream_options parameter override this to skip
        the injection (they strip any client- or translation-provided value in
        their own request sanitization). Because this is the injection point,
        an earlier strip in the adapter can never be undone by the mixin.
        """
        return get_stream_options_for_telemetry(stream_options, is_streaming)

    async def openai_completion(
        self,
        params: OpenAICompletionRequestWithExtraBody,
    ) -> OpenAICompletion | AsyncIterator[OpenAICompletion]:
        """
        Direct OpenAI completion API call.
        """
        # Inject stream_options when streaming and telemetry is active
        stream_options = self._add_telemetry_stream_options(params.stream_options, params.stream or False)

        provider_model_id = params.model
        self._validate_model_allowed(provider_model_id)

        completion_kwargs = await prepare_openai_completion_params(
            model=provider_model_id,
            prompt=params.prompt,
            best_of=params.best_of,
            echo=params.echo,
            frequency_penalty=params.frequency_penalty,
            logit_bias=params.logit_bias,
            logprobs=params.logprobs,
            max_tokens=params.max_tokens,
            n=params.n,
            presence_penalty=params.presence_penalty,
            seed=params.seed,
            stop=params.stop,
            stream=params.stream,
            stream_options=stream_options,
            temperature=params.temperature,
            top_p=params.top_p,
            user=params.user,
            suffix=params.suffix,
        )
        if extra_body := params.model_extra:
            completion_kwargs["extra_body"] = extra_body
        if extra_headers := self._get_extra_request_headers():
            completion_kwargs["extra_headers"] = extra_headers
        resp = await self.client.completions.create(**completion_kwargs)

        return await self._postprocess_chunk(resp, params.stream)  # type: ignore[no-any-return]

    async def openai_chat_completion(
        self,
        params: OpenAIChatCompletionRequestWithExtraBody,
    ) -> OpenAIChatCompletion | AsyncIterator[OpenAIChatCompletionChunk]:
        """
        Direct OpenAI chat completion API call.
        """
        # Inject stream_options when streaming and telemetry is active
        stream_options = self._add_telemetry_stream_options(params.stream_options, params.stream or False)

        provider_model_id = params.model
        self._validate_model_allowed(provider_model_id)

        messages = params.messages

        if self.download_images:

            async def _localize_image_url(m: OpenAIMessageParam) -> OpenAIMessageParam:
                if isinstance(m.content, list):
                    for c in m.content:
                        if c.type == "image_url" and c.image_url and c.image_url.url and "http" in c.image_url.url:
                            localize_result = await localize_image_content(c.image_url.url)
                            if localize_result is None:
                                raise ImageFetchError(
                                    f"Failed to localize image content from {c.image_url.url[:42]}{'...' if len(c.image_url.url) > 42 else ''}",
                                    code="invalid_image_url",
                                )
                            content, format = localize_result
                            c.image_url.url = f"data:image/{format};base64,{base64.b64encode(content).decode('utf-8')}"
                # else it's a string and we don't need to modify it
                return m

            messages = list(await asyncio.gather(*[_localize_image_url(m) for m in messages]))

        request_params = await prepare_openai_completion_params(
            model=provider_model_id,
            messages=messages,
            frequency_penalty=params.frequency_penalty,
            function_call=params.function_call,
            functions=params.functions,
            logit_bias=params.logit_bias,
            logprobs=params.logprobs,
            max_completion_tokens=params.max_completion_tokens,
            max_tokens=params.max_tokens,
            n=params.n,
            parallel_tool_calls=params.parallel_tool_calls,
            presence_penalty=params.presence_penalty,
            response_format=params.response_format,
            seed=params.seed,
            stop=params.stop,
            stream=params.stream,
            stream_options=stream_options,
            temperature=params.temperature,
            tool_choice=params.tool_choice,
            tools=params.tools,
            top_logprobs=params.top_logprobs,
            top_p=params.top_p,
            user=params.user,
            service_tier=params.service_tier,
            reasoning_effort=params.reasoning_effort,
            prompt_cache_key=params.prompt_cache_key,
        )

        if extra_body := params.model_extra:
            request_params["extra_body"] = extra_body
        if extra_headers := self._get_extra_request_headers():
            request_params["extra_headers"] = extra_headers
        resp = await self.client.chat.completions.create(**request_params)

        return await self._postprocess_chunk(resp, params.stream)  # type: ignore[no-any-return]

    async def openai_embeddings(
        self,
        params: OpenAIEmbeddingsRequestWithExtraBody,
    ) -> OpenAIEmbeddingsResponse:
        """
        Direct OpenAI embeddings API call.
        """
        # Validate token array support if provider doesn't support it
        if not self.supports_tokenized_embeddings_input:
            validate_embeddings_input_is_text(params)

        provider_model_id = params.model
        self._validate_model_allowed(provider_model_id)

        # Build request params conditionally to avoid NotGiven/Omit type mismatch
        # The OpenAI SDK uses Omit in signatures but NOT_GIVEN has type NotGiven
        request_params: dict[str, Any] = {
            "model": provider_model_id,
            "input": params.input,
        }
        if params.encoding_format is not None:
            request_params["encoding_format"] = params.encoding_format
        if params.dimensions is not None:
            request_params["dimensions"] = params.dimensions
        if params.user is not None:
            request_params["user"] = params.user
        if params.model_extra:
            request_params["extra_body"] = params.model_extra
        if extra_headers := self._get_extra_request_headers():
            request_params["extra_headers"] = extra_headers

        response = await self.client.embeddings.create(**request_params)

        data = []
        for i, embedding_data in enumerate(response.data):
            data.append(
                OpenAIEmbeddingData(
                    embedding=embedding_data.embedding,
                    index=i,
                )
            )

        usage = OpenAIEmbeddingUsage(
            prompt_tokens=response.usage.prompt_tokens,
            total_tokens=response.usage.total_tokens,
        )

        return OpenAIEmbeddingsResponse(
            data=data,
            model=params.model,
            usage=usage,
        )

    ###
    # ModelsProtocolPrivate implementation - provide model management functionality
    #
    #  async def register_model(self, model: Model) -> Model: ...
    #  async def unregister_model(self, model_id: str) -> None: ...
    #
    #  async def list_models(self) -> list[Model] | None: ...
    #  async def should_refresh_models(self) -> bool: ...
    ##

    async def register_model(self, model: Model) -> Model:
        # Check if we should validate model availability (defaults to False)
        should_validate = bool(model.model_validation)

        if not should_validate:
            logger.debug(
                "Skipping model availability check for (model_validation=false)",
                provider_model_id=model.provider_model_id,
            )
            return model

        if not await self.check_model_availability(model.provider_model_id):
            raise ValueError(f"Model {model.provider_model_id} is not available from provider {self.__provider_id__}")
        return model

    async def unregister_model(self, model_id: str) -> None:
        return None

    async def list_models(self) -> list[Model] | None:
        """
        List available models from the provider's /v1/models endpoint augmented with static embedding model metadata.

        Also, caches the models in self._model_cache for use in check_model_availability().

        :return: A list of Model instances representing available models.
        """
        self._model_cache = {}

        api_key = self._get_api_key_from_config_or_provider_data()
        if not api_key:
            logger.debug(
                "list_provider_model_ids() disabled because API key not provided", provider=self.__class__.__name__
            )
            return None

        try:
            iterable = await self.list_provider_model_ids()
        except Exception as e:
            logger.error("list_provider_model_ids() failed", provider=self.__class__.__name__, error=str(e))
            raise
        if not hasattr(iterable, "__iter__"):
            raise TypeError(
                f"Failed to list models: {self.__class__.__name__}.list_provider_model_ids() must return an iterable of "
                f"strings, but returned {type(iterable).__name__}"
            )

        provider_models_ids = list(iterable)
        logger.info(
            "list_provider_model_ids() returned models",
            provider=self.__class__.__name__,
            count=len(provider_models_ids),
        )

        for provider_model_id in provider_models_ids:
            if not isinstance(provider_model_id, str):
                raise ValueError(f"Model ID {provider_model_id} from list_provider_model_ids() is not a string")
            if self.config.allowed_models is not None and provider_model_id not in self.config.allowed_models:
                logger.info("Skipping model not in allowed models list", model=provider_model_id)
                continue
            model = self.construct_model_from_identifier(provider_model_id)
            self._model_cache[provider_model_id] = model

        return list(self._model_cache.values())

    async def check_model_availability(self, model: str) -> bool:
        """
        Check if a specific model is available from the provider's /v1/models or pre-registered.

        :param model: The model identifier to check.
        :return: True if the model is available dynamically or pre-registered, False otherwise.
        """
        # First check if the model is pre-registered in the model store
        if hasattr(self, "model_store") and self.model_store:
            qualified_model = f"{self.__provider_id__}/{model}"
            if await self.model_store.has_model(qualified_model):
                return True

        # Then check the provider's dynamic model cache
        if not self._model_cache:
            await self.list_models()
        return model in self._model_cache

    async def should_refresh_models(self) -> bool:
        return self.config.refresh_models

    async def anthropic_messages(
        self,
        params: AnthropicCreateMessageRequest,
    ) -> AnthropicMessageResponse | AsyncIterator[AnthropicStreamEvent]:
        """Handle Anthropic Messages API via translation to OpenAI chat completions."""
        from ogx.providers.utils.inference.anthropic_translation import (
            anthropic_request_to_openai,
            is_thinking_requested,
            openai_response_to_anthropic,
            openai_stream_to_anthropic,
        )

        include_thinking = is_thinking_requested(params.thinking)
        # reasoning_capable must reflect the model, not whether thinking was
        # requested: an explicit thinking-disable (type "disabled") still needs
        # the model's reasoning capability to map to a wire-level off.
        openai_params = anthropic_request_to_openai(params, reasoning_capable=supports_reasoning(params.model))
        self._validate_model_allowed(openai_params.model)

        result = await self.openai_chat_completion(openai_params)

        if isinstance(result, AsyncIterator):
            return openai_stream_to_anthropic(result, params.model, include_thinking=include_thinking)

        return openai_response_to_anthropic(result, params.model, include_thinking=include_thinking)

    async def anthropic_count_tokens(
        self,
        params: AnthropicCountTokensRequest,
    ) -> AnthropicCountTokensResponse:
        msg_request = AnthropicCreateMessageRequest(
            model=params.model,
            messages=params.messages,
            max_tokens=1,
            system=params.system,
            tools=params.tools,
            stream=False,
        )

        result = await self.anthropic_messages(msg_request)

        # narrow the from AnthropicMessageResponse | AsyncIterator[AnthropicStreamEvent]
        # to AnthropicMessageResponse for type checking
        if not isinstance(result, AnthropicMessageResponse):
            raise RuntimeError("Received streaming response from non-streaming request")

        # The round-trip usage follows Anthropic semantics, where input_tokens
        # excludes the backend's prompt-prefix-cache portion
        # (cache_read_input_tokens, e.g. llama.cpp's unified KV template cache);
        # the count covers the whole prompt, so the cached portion is added back.
        usage = result.usage
        return AnthropicCountTokensResponse(input_tokens=usage.input_tokens + (usage.cache_read_input_tokens or 0))

    #
    # The model_dump implementations are to avoid serializing the extra fields,
    # e.g. model_store, which are not pydantic.
    #

    def _filter_fields(self, **kwargs):
        """Helper to exclude extra fields from serialization."""
        # Exclude any extra fields stored in __pydantic_extra__
        if hasattr(self, "__pydantic_extra__") and self.__pydantic_extra__:
            exclude = kwargs.get("exclude", set())
            if not isinstance(exclude, set):
                exclude = set(exclude) if exclude else set()
            exclude.update(self.__pydantic_extra__.keys())
            kwargs["exclude"] = exclude
        return kwargs

    def model_dump(self, **kwargs):
        """Override to exclude extra fields from serialization."""
        kwargs = self._filter_fields(**kwargs)
        return super().model_dump(**kwargs)

    def model_dump_json(self, **kwargs):
        """Override to exclude extra fields from JSON serialization."""
        kwargs = self._filter_fields(**kwargs)
        return super().model_dump_json(**kwargs)
