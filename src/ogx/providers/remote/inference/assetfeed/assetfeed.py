# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

from collections.abc import AsyncIterator, Iterable

from ogx.providers.utils.inference.openai_mixin import OpenAIMixin
from ogx_api import (
    OpenAIChatCompletion,
    OpenAIChatCompletionChunk,
    OpenAIChatCompletionRequestWithExtraBody,
    OpenAICompletion,
    OpenAICompletionRequestWithExtraBody,
    OpenAIEmbeddingsRequestWithExtraBody,
    OpenAIEmbeddingsResponse,
)

from .config import AssetFeedImplConfig

# The embeddings endpoint accepts at most 64 inputs per request.
MAX_EMBEDDING_INPUTS = 64

# Served models, declared statically so registration does not depend on a model-list call.
EMBEDDING_MODEL = "assetfeed/assetfeed-embed-v1"
OCR_MODEL = "assetfeed/assetfeed-ocr-v1"


class AssetFeedInferenceAdapter(OpenAIMixin):
    """Inference adapter for the AssetFeed models API.

    The embeddings and OCR endpoints use the OpenAI request format, so the shared
    `OpenAIMixin` handles requests once pointed at the AssetFeed base URL. The
    embeddings endpoint also accepts an `input_type` of `query` or `document`; pass
    it through `extra_body`. The chat model is OCR only: it takes images and returns
    the recognized text, ignores the text prompt, and does not stream.
    See https://assetfeed.com/models/embeddings.
    """

    config: AssetFeedImplConfig

    provider_data_api_key_field: str = "assetfeed_api_key"

    embedding_model_metadata: dict[str, dict[str, int]] = {
        EMBEDDING_MODEL: {"embedding_dimension": 1024, "context_length": 1024},
    }

    def get_base_url(self) -> str:
        return str(self.config.base_url).rstrip("/")

    async def list_provider_model_ids(self) -> Iterable[str]:
        return [EMBEDDING_MODEL, OCR_MODEL]

    async def openai_chat_completion(
        self,
        params: OpenAIChatCompletionRequestWithExtraBody,
    ) -> OpenAIChatCompletion | AsyncIterator[OpenAIChatCompletionChunk]:
        """OCR only: the endpoint returns one non-streamed response."""
        if params.stream:
            raise NotImplementedError("AssetFeed OCR does not support streaming.")
        return await super().openai_chat_completion(params)

    async def openai_embeddings(
        self,
        params: OpenAIEmbeddingsRequestWithExtraBody,
    ) -> OpenAIEmbeddingsResponse:
        """Split inputs into batches of at most 64 and merge the responses."""
        inputs = params.input if isinstance(params.input, list) else [params.input]
        if len(inputs) <= MAX_EMBEDDING_INPUTS:
            return await super().openai_embeddings(params)

        merged: OpenAIEmbeddingsResponse | None = None
        for start in range(0, len(inputs), MAX_EMBEDDING_INPUTS):
            batch = params.model_copy(update={"input": inputs[start : start + MAX_EMBEDDING_INPUTS]})
            resp = await super().openai_embeddings(batch)
            if merged is None:
                merged = resp
                continue
            merged.data.extend(resp.data)
            merged.usage.prompt_tokens += resp.usage.prompt_tokens
            merged.usage.total_tokens += resp.usage.total_tokens
        assert merged is not None
        for i, item in enumerate(merged.data):
            item.index = i
        return merged

    async def openai_completion(
        self,
        params: OpenAICompletionRequestWithExtraBody,
    ) -> OpenAICompletion | AsyncIterator[OpenAICompletion]:
        """AssetFeed does not support the legacy /completions endpoint."""
        raise NotImplementedError("AssetFeed does not support the /completions endpoint.")
