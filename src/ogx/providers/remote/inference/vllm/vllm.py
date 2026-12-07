# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.
from collections.abc import AsyncIterator
from typing import Any, ClassVar
from urllib.parse import urljoin

import httpx2
from pydantic import ConfigDict

from ogx.core.request_headers import get_authenticated_user
from ogx.log import get_logger
from ogx.providers.inline.responses.builtin.responses.types import (
    AssistantMessageWithReasoning,
)
from ogx.providers.utils.inference.anthropic_mixin import AnthropicMixin
from ogx.providers.utils.inference.models_dev_registry import classify_model
from ogx.providers.utils.inference.openai_mixin import OpenAIMixin
from ogx.providers.utils.inference.stream_utils import wrap_reasoning_chunks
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
    OpenAIDeveloperMessageParam,
    OpenAISystemMessageParam,
    RerankData,
    RerankResponse,
    SystemOneRequest,
    SystemOneResponse,
)
from ogx_api.inference import RerankRequest

from .config import VLLMInferenceAdapterConfig

log = get_logger(name=__name__, category="inference::vllm")

# Clef-omni and Tev1 use vLLM's structured-decisions API (NextTokenStrategy /
# JointSchemaStrategy, keyed by model architecture); plain Clef/Clef-flash and
# PPLX-Decider are included for parity with the other local engines even though
# vLLM's current read strategies don't cover every one of them -- unsupported
# checkpoints fail at call time (NotImplementedError from /v1/systemone), not at
# classification time. vLLM's /v1/models response exposes no capabilities and the
# served id is normally the HuggingFace path, so the last path segment is matched
# by name, same as sglang.py.
_SYSTEMONE_MODEL_NAMES = frozenset({"clef", "clef-flash", "clef-omni", "tev1"})
_SYSTEMONE_MODEL_PREFIXES = ("pplx-decider", "tev1-")


def _is_systemone_model(identifier: str) -> bool:
    name = identifier.rsplit("/", 1)[-1].casefold()
    return name in _SYSTEMONE_MODEL_NAMES or name.startswith(_SYSTEMONE_MODEL_PREFIXES)


def _convert_developer_messages(messages: list[Any]) -> list[Any]:
    converted_messages: list[Any] = []
    for message in messages:
        if isinstance(message, OpenAIDeveloperMessageParam):
            converted_messages.append(OpenAISystemMessageParam(content=message.content, name=message.name))
        elif isinstance(message, dict) and message.get("role") == "developer":
            converted_message = message.copy()
            converted_message["role"] = "system"
            converted_messages.append(converted_message)
        else:
            converted_messages.append(message)
    return converted_messages


class VLLMInferenceAdapter(AnthropicMixin, OpenAIMixin):
    """Inference adapter for remote vLLM servers."""

    config: VLLMInferenceAdapterConfig

    model_config = ConfigDict(arbitrary_types_allowed=True)

    provider_data_api_key_field: str = "vllm_api_token"
    anthropic_auth_style: ClassVar[str] = "bearer"
    anthropic_no_key_placeholder: ClassVar[str | None] = None

    def get_api_key(self) -> str | None:
        if self.config.auth_credential:
            return self.config.auth_credential.get_secret_value()
        return "NO KEY REQUIRED"

    def get_base_url(self) -> str:
        """Get the base URL from config."""
        if not self.config.base_url:
            raise ValueError("No base URL configured")
        return str(self.config.base_url)

    def _get_extra_request_headers(self) -> dict[str, str] | None:
        if not self.config.fairness_header_attribute:
            return None
        user = get_authenticated_user()
        if user and user.attributes:
            values = user.attributes.get(self.config.fairness_header_attribute, [])
            if values:
                return {"x-gateway-inference-fairness-id": values[0]}
        return None

    async def initialize(self) -> None:
        if not self.config.base_url:
            raise ValueError(
                "You must provide a URL in config.yaml (or via the VLLM_URL environment variable) to use vLLM."
            )

    async def health(self) -> HealthResponse:
        """
        Performs a health check by verifying connectivity to the remote vLLM server.
        This method is used by the Provider API to verify
        that the service is running correctly.
        Uses the unauthenticated /health endpoint.
        Returns:

            HealthResponse: A dictionary containing the health status.
        """
        try:
            base_url = self.get_base_url()
            health_url = urljoin(base_url, "health")

            async with httpx2.AsyncClient(**self._build_httpx_client_kwargs()) as client:
                response = await client.get(health_url)
                response.raise_for_status()
                return HealthResponse(status=HealthStatus.OK)
        except Exception as e:
            return HealthResponse(status=HealthStatus.ERROR, message=f"Health check failed: {str(e)}")

    async def check_model_availability(self, model: str) -> bool:
        """
        Skip the check when running without authentication.
        """
        if not self.config.auth_credential:
            model_ids = []
            async for m in self.client.models.list():
                if m.id == model:  # Found exact match
                    return True
                model_ids.append(m.id)
            raise ValueError(f"Model '{model}' not found. Available models: {model_ids}")
        log.warning(f"Not checking model availability for {model} as API token may trigger OAuth workflow")
        return True

    async def openai_chat_completion(
        self,
        params: OpenAIChatCompletionRequestWithExtraBody,
    ) -> OpenAIChatCompletion | AsyncIterator[OpenAIChatCompletionChunk]:
        params = params.model_copy()

        # vLLM does not enforce a json_schema grammar while a --reasoning-parser
        # is configured (vllm-project/vllm#57726): the request either 500s or,
        # worse, returns unconstrained text with a 200. A backend declared
        # without structured-output support rejects the request up front
        # (ValueError -> 400) instead of forwarding it to that broken path.
        if (
            not self.config.supports_structured_output
            and getattr(params.response_format, "type", None) == "json_schema"
        ):
            raise ValueError(
                "This vLLM backend does not support structured outputs (response_format json_schema): "
                "vLLM does not enforce the grammar while a --reasoning-parser is configured "
                "(vllm-project/vllm#57726)."
            )

        # Apply vLLM-specific defaults
        if params.max_tokens is None and self.config.max_tokens:
            params.max_tokens = self.config.max_tokens

        params.messages = _convert_developer_messages(params.messages)

        return await super().openai_chat_completion(params)

    def _prepare_reasoning_params(self, params: OpenAIChatCompletionRequestWithExtraBody) -> None:
        """Adapt CC request params to match what vLLM expects for reasoning.

        No-op for now. Override if vLLM needs specific param adjustments,
        e.g. mapping effort levels or moving params to extra_body.
        """
        pass

    async def openai_chat_completions_with_reasoning(
        self,
        params: OpenAIChatCompletionRequestWithExtraBody,
    ) -> OpenAIChatCompletionWithReasoning | AsyncIterator[OpenAIChatCompletionChunkWithReasoning]:
        """Chat completion with reasoning support for vLLM.

        Extracts reasoning from vLLM's response and wraps it in internal
        types (OpenAIChatCompletionChunkWithReasoning / OpenAIChatCompletionWithReasoning)
        so the Responses layer can read reasoning as a typed field.
        """
        if not params.stream:
            raise NotImplementedError("Non-streaming reasoning is not yet supported for vLLM")

        params = params.model_copy()
        self._prepare_reasoning_params(params)

        # vLLM's CC endpoint expects 'reasoning' on assistant messages, but
        # that field isn't part of the official CC spec. Convert to dicts so we
        # can rename reasoning_content → reasoning.
        mapped_messages: list = []
        for msg in params.messages:
            if isinstance(msg, AssistantMessageWithReasoning) and msg.reasoning_content:
                msg_dict = msg.model_dump(exclude_none=True)
                msg_dict["reasoning"] = msg_dict.pop("reasoning_content")
                mapped_messages.append(msg_dict)
            else:
                mapped_messages.append(msg)
        params.messages = mapped_messages

        result = await self.openai_chat_completion(params)
        # narrow the result type to AsyncIterator for the reasoning wrapper below
        if not isinstance(result, AsyncIterator):
            raise RuntimeError("Expected streaming response for reasoning, but got non-streaming result")

        return wrap_reasoning_chunks(result)

    def _get_base_url_without_version(self) -> str:
        """Get the base URL with any trailing /v1 suffix removed."""
        base_url = str(self.get_base_url()).rstrip("/")
        if base_url.endswith("/v1"):
            base_url = base_url[:-3]
        return base_url

    def construct_model_from_identifier(self, identifier: str) -> Model:
        # vLLM's /v1/models response does not expose a model task/type field,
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
        """Answer a SystemOne judgment request by forwarding it to vLLM's /v1/systemone.

        vLLM serves the structured decisions API natively for decision checkpoints whose
        architecture it recognizes (e.g. Qwen3_5ForConditionalGeneration for Tev1,
        ClefOmniForJointSchema for Clef-omni), so no translation of the request is needed.
        The response needs light massaging first, though: vLLM reports its own per-call
        id/object/created and per-question diagnostics (label_mass, argmax_is_label)
        alongside `answers`, and its `noul` answers carry `probabilities`/`confidence`
        fields that the SystemOne schema's choice/score answers also carry -- but as
        required fields, not an extension, so they can only be stripped conditionally on
        answer type, not unconditionally like SGLang's `x_label_mass`.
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
            # vLLM >= 0.33 adds a `joint` field (diffusion-model joint-read diagnostics,
            # null for text judges) to its /v1/systemone response; drop it like the other
            # vLLM-only top-level fields so the strict wire model sees the SystemOne shape.
            top_level_extension_fields=frozenset({"id", "object", "created", "diagnostics", "joint"}),
            extension_fields_by_type={"noul": frozenset({"probabilities", "confidence"})},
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
                raise ValueError("vLLM rerank API does not support images")
            else:
                raise ValueError("Unsupported item type for reranking")

        payload: dict[str, str | int | float | list[str]] = {
            "model": request.model,
            "query": format_item(request.query),
            "documents": [format_item(item) for item in request.items],
        }
        if request.max_num_results is not None:
            payload["top_n"] = request.max_num_results

        # vLLM does not support /v1/rerank ->
        #   "To indicate that the rerank API is not part of the standard OpenAI API,
        #    we have located it at `/rerank`. Please update your client accordingly.
        #    (Note: Conforms to JinaAI rerank API)" - vLLM 0.15.1
        endpoint = self._get_base_url_without_version() + "/rerank"

        headers: dict[str, str] = {}
        api_key = self._get_api_key_from_config_or_provider_data()
        if api_key and api_key != "NO KEY REQUIRED":
            headers["Authorization"] = f"Bearer {api_key}"

        try:
            async with httpx2.AsyncClient(**self._build_httpx_client_kwargs()) as client:
                response = await client.post(endpoint, headers=headers, json=payload)
                if response.status_code != 200:
                    raise RuntimeError(
                        f"vLLM rerank API request failed with status {response.status_code}: {response.text}"
                    )

                def convert_result_item(item: dict) -> RerankData:
                    if "index" not in item or "relevance_score" not in item:
                        raise RuntimeError(
                            "vLLM rerank API response missing required fields 'index' or 'relevance_score'"
                        )

                    try:
                        return RerankData(index=int(item["index"]), relevance_score=float(item["relevance_score"]))
                    except (TypeError, ValueError) as e:
                        raise RuntimeError(f"Invalid data types in vLLM rerank API response: {e}") from e

                result = response.json()

                if "results" not in result:
                    raise RuntimeError("vLLM rerank API response missing 'results' field")

                rerank_data = [convert_result_item(item) for item in result.get("results")]
                rerank_data.sort(key=lambda entry: entry.relevance_score, reverse=True)

                return RerankResponse(data=rerank_data)

        except httpx2.HTTPError as e:
            raise ConnectionError(f"Failed to connect to vLLM rerank API at {endpoint}: {e}") from e
