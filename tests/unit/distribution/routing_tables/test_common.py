# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""Unit tests for the provider-registration helpers in routing_tables.common."""

from unittest.mock import AsyncMock, Mock

import pytest

from ogx.core.routing_tables.common import (
    get_impl_api,
    register_object_with_provider,
    unregister_object_from_provider,
)
from ogx_api import Api, Model, ModelType, VectorStore


def _make_model() -> Model:
    return Model(identifier="test-model", provider_id="test-provider", model_type=ModelType.llm, metadata={})


def _make_vector_store() -> VectorStore:
    return VectorStore(
        identifier="vs_test",
        provider_id="test-provider",
        embedding_model="test-model",
        embedding_dimension=768,
    )


def _impl_with_api(api: Api):
    impl = AsyncMock()
    impl.__provider_spec__ = Mock()
    impl.__provider_spec__.api = api
    return impl


class TestGetImplApi:
    def test_returns_spec_api(self):
        impl = _impl_with_api(Api.vector_io)
        assert get_impl_api(impl) == Api.vector_io


class TestRegisterObjectWithProvider:
    async def test_inference_accepts_model(self):
        impl = _impl_with_api(Api.inference)
        impl.register_model.return_value = "registered-model"
        model = _make_model()
        result = await register_object_with_provider(model, impl)
        impl.register_model.assert_awaited_once_with(model)
        assert result == "registered-model"

    async def test_inference_rejects_vector_store(self):
        impl = _impl_with_api(Api.inference)
        with pytest.raises(ValueError, match="inference providers only accept model objects"):
            await register_object_with_provider(_make_vector_store(), impl)

    async def test_vector_io_accepts_vector_store(self):
        impl = _impl_with_api(Api.vector_io)
        vector_store = _make_vector_store()
        result = await register_object_with_provider(vector_store, impl)
        impl.register_vector_store.assert_awaited_once_with(vector_store)
        assert result is vector_store

    async def test_vector_io_rejects_model(self):
        impl = _impl_with_api(Api.vector_io)
        with pytest.raises(ValueError, match="vector_io providers only accept vector store objects"):
            await register_object_with_provider(_make_model(), impl)

    async def test_unknown_api_raises(self):
        impl = _impl_with_api(Api.batches)
        with pytest.raises(ValueError, match="Unknown API"):
            await register_object_with_provider(_make_model(), impl)


class TestUnregisterObjectFromProvider:
    async def test_vector_io_dispatches_to_unregister_vector_store(self):
        impl = _impl_with_api(Api.vector_io)
        await unregister_object_from_provider(_make_vector_store(), impl)
        impl.unregister_vector_store.assert_awaited_once_with("vs_test")

    async def test_inference_dispatches_to_unregister_model(self):
        impl = _impl_with_api(Api.inference)
        await unregister_object_from_provider(_make_model(), impl)
        impl.unregister_model.assert_awaited_once_with("test-model")

    async def test_unknown_api_raises(self):
        impl = _impl_with_api(Api.web_search)
        with pytest.raises(ValueError, match="Unregister not supported"):
            await unregister_object_from_provider(_make_model(), impl)
