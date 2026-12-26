# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

from unittest.mock import patch

import pytest

from ogx.providers.remote.inference.assetfeed.assetfeed import AssetFeedInferenceAdapter
from ogx.providers.remote.inference.assetfeed.config import AssetFeedImplConfig
from ogx.providers.utils.inference.openai_mixin import OpenAIMixin
from ogx_api import (
    OpenAIChatCompletionRequestWithExtraBody,
    OpenAICompletionRequestWithExtraBody,
    OpenAIEmbeddingData,
    OpenAIEmbeddingsRequestWithExtraBody,
    OpenAIEmbeddingsResponse,
    OpenAIEmbeddingUsage,
)

MODEL = "assetfeed/assetfeed-embed-v1"


class TestAssetFeedConfig:
    def test_default_base_url(self):
        adapter = AssetFeedInferenceAdapter(config=AssetFeedImplConfig(api_key="test-key"))
        assert adapter.get_base_url() == "https://api.assetfeed.com/api/v1/models"

    def test_sample_run_config_uses_env_placeholder(self):
        cfg = AssetFeedImplConfig.sample_run_config()
        assert cfg["base_url"] == "https://api.assetfeed.com/api/v1/models"
        assert cfg["api_key"] == "${env.ASSETFEED_API_KEY:=}"

    def test_provider_data_api_key_field(self):
        adapter = AssetFeedInferenceAdapter(config=AssetFeedImplConfig(api_key="test-key"))
        assert adapter.provider_data_api_key_field == "assetfeed_api_key"
        assert MODEL in adapter.embedding_model_metadata

    async def test_embeddings_are_sent_in_batches_of_64(self):
        adapter = AssetFeedInferenceAdapter(config=AssetFeedImplConfig(api_key="test-key"))
        sizes: list[int] = []

        async def fake(self, params):
            sizes.append(len(params.input))
            return OpenAIEmbeddingsResponse(
                data=[OpenAIEmbeddingData(embedding=[0.0], index=i) for i in range(len(params.input))],
                model=params.model,
                usage=OpenAIEmbeddingUsage(prompt_tokens=len(params.input), total_tokens=len(params.input)),
            )

        params = OpenAIEmbeddingsRequestWithExtraBody(model=MODEL, input=[f"t{i}" for i in range(150)])
        with patch.object(OpenAIMixin, "openai_embeddings", fake):
            resp = await adapter.openai_embeddings(params)

        assert sizes == [64, 64, 22]
        assert [d.index for d in resp.data] == list(range(150))
        assert resp.usage.total_tokens == 150

    async def test_legacy_completions_endpoint_not_supported(self):
        adapter = AssetFeedInferenceAdapter(config=AssetFeedImplConfig(api_key="test-key"))
        params = OpenAICompletionRequestWithExtraBody(model="x", prompt="Hello")
        with pytest.raises(NotImplementedError, match="does not support the /completions endpoint"):
            await adapter.openai_completion(params)

    async def test_streaming_chat_is_rejected(self):
        adapter = AssetFeedInferenceAdapter(config=AssetFeedImplConfig(api_key="test-key"))
        params = OpenAIChatCompletionRequestWithExtraBody(
            model="assetfeed/assetfeed-ocr-v1", messages=[{"role": "user", "content": "x"}], stream=True
        )
        with pytest.raises(NotImplementedError, match="does not support streaming"):
            await adapter.openai_chat_completion(params)

    async def test_models_are_declared_statically(self):
        adapter = AssetFeedInferenceAdapter(config=AssetFeedImplConfig(api_key="test-key"))
        assert sorted(await adapter.list_provider_model_ids()) == [
            "assetfeed/assetfeed-embed-v1",
            "assetfeed/assetfeed-ocr-v1",
        ]
