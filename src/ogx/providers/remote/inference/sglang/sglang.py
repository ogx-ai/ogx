# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.
from collections.abc import AsyncIterator
from typing import Any, ClassVar

import httpx2
from pydantic import ConfigDict

from ogx.log import get_logger
from ogx.providers.inline.responses.builtin.responses.types import (
    AssistantMessageWithReasoning,
)
from ogx.providers.utils.inference.anthropic_mixin import AnthropicMixin
from ogx.providers.utils.inference.models_dev_registry import classify_model
from ogx.providers.utils.inference.openai_mixin import OpenAIMixin
from ogx.providers.utils.inference.stream_utils import close_async_stream, wrap_reasoning_chunks
from ogx.providers.utils.inference.systemone import LOCAL_ENGINE_API_KEY, systemone_judge
from ogx_api import (
    HealthResponse,
    HealthStatus,
    Model,
    ModelType,
    OpenAIChatCompletion,
    OpenAIChatCompletionChunk,
    OpenAIChatCompletionChunkWithReasoning,
    OpenAIChatCompletionContentPartImageParam,
    OpenAIChatCompletionContentPartTextParam,
    OpenAIChatCompletionRequestWithExtraBody,
    OpenAIChatCompletionWithReasoning,
    RerankData,
    RerankResponse,
    SystemOneRequest,
    SystemOneResponse,
)
from ogx_api.inference import RerankRequest

from .config import SGLangInferenceAdapterConfig

log = get_logger(name=__name__, category="inference::sglang")

# Clef and PPLX-Decider use their own decision readout; Tev1 uses SGLang's normal
# next-token scoring path on /v1/systemone. SGLang's /v1/models
# exposes no capabilities and the served id is normally the HuggingFace path, so the last
# path segment is matched by name. SGLang also scores the answer labels of any chat model
# on /v1/systemone; such a model can be registered under ModelType.systemone explicitly.
_SYSTEMONE_MODEL_NAMES = frozenset({"clef", "clef-flash", "clef-omni", "tev1"})
_SYSTEMONE_MODEL_PREFIXES = ("pplx-decider", "tev1-")


def _is_systemone_model(identifier: str) -> bool:
    name = identifier.rsplit("/", 1)[-1].casefold()
    return name in _SYSTEMONE_MODEL_NAMES or name.startswith(_SYSTEMONE_MODEL_PREFIXES)


def _reasoning_text(message_or_delta: Any) -> str | None:
    """Read reasoning text from a message or delta.

    The reasoning field is a provider extension: a typed field on streaming
    deltas, an extra field (``model_extra``) on SDK response objects, so both
    access paths are covered.
    """
    reasoning: object = getattr(message_or_delta, "reasoning", None) or getattr(
        message_or_delta, "reasoning_content", None
    )
    if isinstance(reasoning, str) and reasoning:
        return reasoning
    extra = getattr(message_or_delta, "model_extra", None)
    if extra:
        value: object = extra.get("reasoning") or extra.get("reasoning_content")
        if isinstance(value, str) and value:
            return value
    return None


class SGLangInferenceAdapter(AnthropicMixin, OpenAIMixin):
    """Inference adapter for remote SGLang servers.

    SGLang serves the OpenAI-compatible surface under ``/v1`` (chat completions,
    completions, embeddings, ``/v1/models``, ``/v1/rerank``), the Anthropic
    Messages API under ``/v1/messages`` and an unauthenticated ``/health`` probe.
    """

    config: SGLangInferenceAdapterConfig

    model_config = ConfigDict(arbitrary_types_allowed=True)

    provider_data_api_key_field: str = "sglang_api_token"
    anthropic_auth_style: ClassVar[str] = "bearer"
    anthropic_no_key_placeholder: ClassVar[str | None] = None

    def get_api_key(self) -> str | None:
        if self.config.auth_credential:
            return self.config.auth_credential.get_secret_value()
        return "NO KEY REQUIRED"

    def get_base_url(self) -> str:
        if not self.config.base_url:
            raise ValueError("No base URL configured")
        return str(self.config.base_url)

    def _get_base_url_without_version(self) -> str:
        """The server root: the configured URL with any trailing ``/v1`` removed."""
        base_url = self.get_base_url().rstrip("/")
        if base_url.endswith("/v1"):
            base_url = base_url[:-3]
        return base_url

    async def initialize(self) -> None:
        if not self.config.base_url:
            raise ValueError(
                "You must provide a URL in config.yaml (or via the SGLANG_URL environment variable) to use SGLang."
            )

    async def health(self) -> HealthResponse:
        """Probe SGLang's unauthenticated ``/health`` endpoint."""
        try:
            health_url = self._get_base_url_without_version() + "/health"
            async with httpx2.AsyncClient(**self._build_httpx_client_kwargs()) as client:
                response = await client.get(health_url)
                response.raise_for_status()
                return HealthResponse(status=HealthStatus.OK)
        except Exception as e:
            return HealthResponse(status=HealthStatus.ERROR, message=f"Health check failed: {str(e)}")

    async def openai_chat_completion(
        self,
        params: OpenAIChatCompletionRequestWithExtraBody,
    ) -> OpenAIChatCompletion | AsyncIterator[OpenAIChatCompletionChunk]:
        params = params.model_copy()
        # Only inject the configured default when the request carries neither form
        # of the output-token budget: strict OpenAI-compatible backends (e.g. OpenAI
        # itself) reject requests that set both max_tokens and max_completion_tokens,
        # and the Responses API already populates max_completion_tokens.
        if params.max_tokens is None and params.max_completion_tokens is None and self.config.max_tokens:
            params.max_tokens = self.config.max_tokens
        result = await super().openai_chat_completion(params)
        if params.parallel_tool_calls is False:
            result = self._enforce_single_tool_call(params, result)
        if params.reasoning_effort == "none":
            result = self._recover_thinking_off_answer(params, result)
        return result

    def _enforce_single_tool_call(
        self,
        params: OpenAIChatCompletionRequestWithExtraBody,
        result: OpenAIChatCompletion | AsyncIterator[OpenAIChatCompletionChunk],
    ) -> OpenAIChatCompletion | AsyncIterator[OpenAIChatCompletionChunk]:
        """Honor parallel_tool_calls=False even though the server ignores it.

        SGLang accepts the parameter but does not apply it: the model can
        still emit several tool calls in one turn. The API contract is at most
        one tool call with the flag off, so truncate the response to the first
        call. In an agent loop the dropped call resurfaces on the next turn,
        which is exactly what the flag promises (serialized tool calls).
        """
        if isinstance(result, AsyncIterator):
            return self._enforce_single_tool_call_stream(params, result)
        tool_calls = result.choices[0].message.tool_calls
        if tool_calls is not None and len(tool_calls) > 1:
            result.choices[0].message.tool_calls = [tool_calls[0]]
        return result

    async def _enforce_single_tool_call_stream(
        self,
        params: OpenAIChatCompletionRequestWithExtraBody,
        stream: AsyncIterator[OpenAIChatCompletionChunk],
    ) -> AsyncIterator[OpenAIChatCompletionChunk]:
        kept_index: int | None = None
        async for chunk in stream:
            for choice in chunk.choices:
                tool_calls = choice.delta.tool_calls if choice.delta is not None else None
                if not tool_calls:
                    continue
                if kept_index is None:
                    kept_index = tool_calls[0].index
                choice.delta.tool_calls = [tc for tc in tool_calls if tc.index == kept_index]
            yield chunk

    def _recover_thinking_off_answer(
        self,
        params: OpenAIChatCompletionRequestWithExtraBody,
        result: OpenAIChatCompletion | AsyncIterator[OpenAIChatCompletionChunk],
    ) -> OpenAIChatCompletion | AsyncIterator[OpenAIChatCompletionChunk]:
        """Deliver the answer in ``content`` when the client disabled thinking.

        The SGLang qwen3 reasoning parser can force reasoning mode even though
        the model's chat template has thinking off (the Qwen3.5-0.8B/2B opt-in
        template spelling is undetected upstream, sgl-project/sglang#55068),
        which files the direct answer into ``reasoning_content`` and leaves
        ``content`` empty. When the request explicitly asked for no thinking
        (``reasoning_effort="none"``), that text cannot be real thinking, so it
        is moved to ``content``. Requests that do not pin the effort are left
        untouched: the reasoning field stays passthrough there.
        """
        if isinstance(result, AsyncIterator):
            return self._recover_thinking_off_answer_stream(params, result)
        message = result.choices[0].message
        reasoning = _reasoning_text(message)
        if reasoning and not (message.content or "").strip():
            log.warning(
                "Engine returned empty content with reasoning text despite reasoning_effort=none; "
                "moved the answer into content (a thinking parser is forcing reasoning on; "
                "see sgl-project/sglang#55068)",
                model=params.model,
            )
            message.content = reasoning
            extra = getattr(message, "model_extra", None)
            if extra:
                for key in ("reasoning", "reasoning_content"):
                    extra.pop(key, None)
        return result

    async def _recover_thinking_off_answer_stream(
        self,
        params: OpenAIChatCompletionRequestWithExtraBody,
        stream: AsyncIterator[OpenAIChatCompletionChunk],
    ) -> AsyncIterator[OpenAIChatCompletionChunk]:
        """Streaming form of :meth:`_recover_thinking_off_answer`.

        Reasoning-only chunks are held back until either content arrives (the
        held reasoning is then flushed as-is) or the stream ends without any
        content, in which case the held text was the misfiled answer and is
        emitted once, in ``content``. The hold and its resolution are logged
        so an operator can explain the delayed output to the client.
        """
        held: list[OpenAIChatCompletionChunk] = []
        reasoning_parts: list[str] = []
        saw_content = False
        logged_hold = False
        try:
            async for chunk in stream:
                choices = chunk.choices or []
                has_content = any(
                    choice.delta is not None and (choice.delta.content or choice.delta.tool_calls) for choice in choices
                )
                if saw_content or has_content or len(choices) > 1:
                    if held:
                        log.info(
                            "Stream content arrived; releasing the held reasoning-only chunks as passthrough",
                            model=params.model,
                        )
                    saw_content = True
                    for held_chunk in held:
                        yield held_chunk
                    held = []
                    yield chunk
                    continue
                held.append(chunk)
                if choices:
                    delta = choices[0].delta
                    if delta is not None:
                        reasoning = _reasoning_text(delta)
                        if reasoning:
                            reasoning_parts.append(reasoning)
                            if not logged_hold:
                                logged_hold = True
                                log.warning(
                                    "Holding back reasoning-only stream chunks: reasoning_effort=none with no "
                                    "content yet (a thinking parser may be forcing reasoning on and misfiling "
                                    "the answer; see sgl-project/sglang#55068)",
                                    model=params.model,
                                )
            if held and reasoning_parts:
                log.warning(
                    "Stream ended without content; emitting the held reasoning text once as content",
                    model=params.model,
                )
                base = held[-1]
                yield type(base).model_validate(
                    {
                        "id": base.id,
                        "object": "chat.completion.chunk",
                        "created": base.created,
                        "model": base.model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"role": "assistant", "content": "".join(reasoning_parts)},
                                "finish_reason": "stop",
                            }
                        ],
                    }
                )
        finally:
            await close_async_stream(stream)

    async def openai_chat_completions_with_reasoning(
        self,
        params: OpenAIChatCompletionRequestWithExtraBody,
    ) -> OpenAIChatCompletionWithReasoning | AsyncIterator[OpenAIChatCompletionChunkWithReasoning]:
        """Chat completion with reasoning support for SGLang.

        SGLang streams the model's thinking as ``delta.reasoning_content`` and
        reads prior-turn thinking back from ``reasoning_content`` on assistant
        messages, so the history is passed through unchanged.
        """
        if not params.stream:
            raise NotImplementedError("Non-streaming reasoning is not yet supported for SGLang")

        params = params.model_copy()
        # Dump the assistant messages that carry reasoning to dicts so the
        # `reasoning_content` key reaches SGLang as-is (the typed message drops it).
        mapped_messages: list = [
            msg.model_dump(exclude_none=True) if isinstance(msg, AssistantMessageWithReasoning) else msg
            for msg in params.messages
        ]
        params.messages = mapped_messages

        result = await self.openai_chat_completion(params)
        if not isinstance(result, AsyncIterator):
            raise RuntimeError("Expected streaming response for reasoning, but got non-streaming result")
        return wrap_reasoning_chunks(result)

    def construct_model_from_identifier(self, identifier: str) -> Model:
        # SGLang's /v1/models response does not expose a model task/type field,
        # so we classify with models.dev with a name fallback.
        model = classify_model(identifier, self.__provider_id__)
        if model is None:
            model = super().construct_model_from_identifier(identifier)
        if _is_systemone_model(identifier):
            # Decision models answer SystemOne judgments, not chat completions; register them
            # under ModelType.systemone so the /v1/systemone router finds them.
            model.model_type = ModelType.systemone
        return model

    async def judge(self, request: SystemOneRequest) -> SystemOneResponse:
        """Answer a SystemOne judgment request by forwarding it to SGLang's /v1/systemone.

        SGLang serves the TypeSafe-compatible SystemOne protocol natively, through the
        decision readout of a decision checkpoint or by scoring the answer labels of a chat
        model, so no translation is needed; the shared helper validates the raw response
        body into the OGX wire model.
        """
        # get_api_key() returns a display placeholder ("NO KEY REQUIRED") when no
        # credential is configured, which the typesafe SDK rejects; pass the
        # configured credential or the fixed local placeholder instead.
        api_key = (
            self.config.auth_credential.get_secret_value()
            if self.config.auth_credential is not None
            else LOCAL_ENGINE_API_KEY
        )
        return await systemone_judge(
            self._get_base_url_without_version(),
            api_key,
            request,
            network=self.config.network,
            # SGLang adds the full-vocabulary probability of the answer labels to every
            # answer as `x_label_mass`, an SGLang extension outside the SystemOne schema.
            extension_fields=frozenset({"x_label_mass"}),
        )

    async def rerank(
        self,
        request: RerankRequest,
    ) -> RerankResponse:
        def format_item(
            item: str | OpenAIChatCompletionContentPartTextParam | OpenAIChatCompletionContentPartImageParam,
        ) -> str:
            if isinstance(item, str):
                return item
            elif isinstance(item, OpenAIChatCompletionContentPartTextParam):
                return item.text
            elif isinstance(item, OpenAIChatCompletionContentPartImageParam):
                raise ValueError("SGLang rerank API does not support images")
            else:
                raise ValueError("Unsupported item type for reranking")

        # SGLang's rerank request has no model field: the server reranks with the
        # model it was launched with, so the requested model is not sent.
        payload: dict[str, str | int | float | list[str]] = {
            "query": format_item(request.query),
            "documents": [format_item(item) for item in request.items],
        }
        if request.max_num_results is not None:
            payload["top_n"] = request.max_num_results

        # SGLang serves reranking at /v1/rerank and answers with a list of
        # {"score": float, "index": int, ...} entries, one per document.
        endpoint = self._get_base_url_without_version() + "/v1/rerank"

        headers: dict[str, str] = {}
        api_key = self._get_api_key_from_config_or_provider_data()
        if api_key and api_key != "NO KEY REQUIRED":
            headers["Authorization"] = f"Bearer {api_key}"

        try:
            async with httpx2.AsyncClient(**self._build_httpx_client_kwargs()) as client:
                response = await client.post(endpoint, headers=headers, json=payload)
                if response.status_code != 200:
                    raise RuntimeError(
                        f"SGLang rerank API request failed with status {response.status_code}: {response.text}"
                    )

                def convert_result_item(item: dict) -> RerankData:
                    if "index" not in item or "score" not in item:
                        raise RuntimeError("SGLang rerank API response missing required fields 'index' or 'score'")
                    try:
                        return RerankData(index=int(item["index"]), relevance_score=float(item["score"]))
                    except (TypeError, ValueError) as e:
                        raise RuntimeError(f"Invalid data types in SGLang rerank API response: {e}") from e

                result = response.json()
                if not isinstance(result, list):
                    raise RuntimeError("SGLang rerank API response is not a list of results")

                rerank_data = [convert_result_item(item) for item in result]
                rerank_data.sort(key=lambda entry: entry.relevance_score, reverse=True)
                return RerankResponse(data=rerank_data)

        except httpx2.HTTPError as e:
            raise ConnectionError(f"Failed to connect to SGLang rerank API at {endpoint}: {e}") from e
