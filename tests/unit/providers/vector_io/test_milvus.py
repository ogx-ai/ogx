# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

from unittest.mock import AsyncMock, MagicMock

import pytest

from ogx.core.storage.datatypes import KVStoreReference
from ogx.providers.remote.vector_io.milvus import milvus as milvus_module
from ogx.providers.remote.vector_io.milvus.config import MilvusVectorIOConfig
from ogx.providers.remote.vector_io.milvus.milvus import MilvusVectorIOAdapter
from ogx_api import VectorStore


def _vector_store() -> VectorStore:
    return VectorStore(
        identifier="test-store",
        provider_id="test_provider",
        embedding_model="test_model",
        embedding_dimension=4,
    )


def _make_adapter() -> MilvusVectorIOAdapter:
    config = MilvusVectorIOConfig(
        uri="http://localhost:19530",
        token=None,
        persistence=KVStoreReference(backend="kv_default", namespace="ns"),
    )
    return MilvusVectorIOAdapter(config=config, inference_api=MagicMock(), files_api=None)


# ---------------------------------------------------------------------------
# MilvusVectorIOAdapter: the client is Optional and accessed through _client(),
# so use before initialize() fails with a clean error instead of an
# AttributeError (shutdown's .close() was the untyped path).
# ---------------------------------------------------------------------------


def test_client_accessor_raises_before_initialize():
    adapter = _make_adapter()

    with pytest.raises(RuntimeError, match="Milvus client not initialized"):
        adapter._client()


async def test_shutdown_raises_before_initialize():
    adapter = _make_adapter()

    with pytest.raises(RuntimeError, match="Milvus client not initialized"):
        await adapter.shutdown()


async def test_register_vector_store_raises_before_initialize():
    adapter = _make_adapter()

    with pytest.raises(RuntimeError, match="KVStore not initialized"):
        await adapter.register_vector_store(_vector_store())


async def test_initialize_creates_remote_client(monkeypatch: pytest.MonkeyPatch):
    fake_client_cls = MagicMock(name="FakeMilvusClient")
    monkeypatch.setattr(milvus_module, "AsyncMilvusClient", fake_client_cls)
    kvstore = AsyncMock()
    kvstore.values_in_range.return_value = []
    monkeypatch.setattr(milvus_module, "kvstore_impl", AsyncMock(return_value=kvstore))
    adapter = _make_adapter()
    monkeypatch.setattr(adapter, "initialize_openai_vector_stores", AsyncMock())

    await adapter.initialize()

    assert adapter._client() is fake_client_cls.return_value
    assert adapter.cache == {}
