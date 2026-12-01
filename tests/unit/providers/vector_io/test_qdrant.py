# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest
from qdrant_client import models

from ogx.core.storage.datatypes import KVStoreReference
from ogx.providers.remote.vector_io.qdrant import qdrant as qdrant_module
from ogx.providers.remote.vector_io.qdrant.config import QdrantVectorIOConfig
from ogx.providers.remote.vector_io.qdrant.qdrant import QdrantIndex, QdrantVectorIOAdapter, convert_id
from ogx.providers.utils.memory.vector_store import ChunkForDeletion
from ogx_api import VectorStore


def _vector_store() -> VectorStore:
    return VectorStore(
        identifier="test-store",
        provider_id="test_provider",
        embedding_model="test_model",
        embedding_dimension=4,
    )


def _make_index(client: AsyncMock) -> QdrantIndex:
    return QdrantIndex(client, _vector_store())


def _make_adapter() -> QdrantVectorIOAdapter:
    config = QdrantVectorIOConfig(persistence=KVStoreReference(backend="kv_default", namespace="ns"))
    return QdrantVectorIOAdapter(config=config, inference_api=MagicMock(), files_api=None)


# ---------------------------------------------------------------------------
# QdrantIndex: the payload index schema uses the TextIndexType enum (mypy
# rejects the bare "text" string), and delete_chunks passes deterministic
# UUID point ids built from the chunk ids.
# ---------------------------------------------------------------------------


async def test_initialize_creates_payload_index_with_text_enum():
    client = AsyncMock()
    client.collection_exists.return_value = False
    index = _make_index(client)

    await index.initialize()

    kwargs = client.create_payload_index.await_args.kwargs
    assert kwargs["field_name"] == "chunk_content.content"
    assert kwargs["field_schema"].type == models.TextIndexType.TEXT


async def test_initialize_skips_when_collection_exists():
    client = AsyncMock()
    client.collection_exists.return_value = True
    index = _make_index(client)

    await index.initialize()

    client.create_collection.assert_not_awaited()
    client.create_payload_index.assert_not_awaited()


async def test_delete_chunks_passes_deterministic_uuid_point_ids():
    client = AsyncMock()
    index = _make_index(client)

    await index.delete_chunks(
        [
            ChunkForDeletion(chunk_id="chunk-1", document_id="doc-1"),
            ChunkForDeletion(chunk_id="chunk-2", document_id="doc-1"),
        ]
    )

    kwargs = client.delete.await_args.kwargs
    assert kwargs["collection_name"] == "test-store"
    selector = kwargs["points_selector"]
    assert isinstance(selector, models.PointIdsList)
    points = list(selector.points)
    assert points == [convert_id("chunk-1"), convert_id("chunk-2")]
    for point_id in points:
        uuid.UUID(point_id)  # must be a valid UUID string for Qdrant


def test_convert_id_is_deterministic_and_valid_uuid():
    first = convert_id("some-chunk-id")
    assert first == convert_id("some-chunk-id")
    uuid.UUID(first)


# ---------------------------------------------------------------------------
# QdrantVectorIOAdapter: the client is Optional and accessed through _client(),
# so use before initialize() fails with a clean error instead of an
# AttributeError.
# ---------------------------------------------------------------------------


def test_client_accessor_raises_before_initialize():
    adapter = _make_adapter()

    with pytest.raises(RuntimeError, match="Qdrant client not initialized"):
        adapter._client()


async def test_shutdown_raises_before_initialize():
    adapter = _make_adapter()

    with pytest.raises(RuntimeError, match="Qdrant client not initialized"):
        await adapter.shutdown()


async def test_register_vector_store_raises_before_initialize():
    adapter = _make_adapter()

    with pytest.raises(RuntimeError, match="KVStore not initialized"):
        await adapter.register_vector_store(_vector_store())


async def test_initialize_creates_client(monkeypatch: pytest.MonkeyPatch):
    fake_client_cls = MagicMock(name="FakeQdrantClient")
    monkeypatch.setattr(qdrant_module, "AsyncQdrantClient", fake_client_cls)
    kvstore = AsyncMock()
    kvstore.values_in_range.return_value = []
    monkeypatch.setattr(qdrant_module, "kvstore_impl", AsyncMock(return_value=kvstore))
    adapter = _make_adapter()
    monkeypatch.setattr(adapter, "initialize_openai_vector_stores", AsyncMock())

    await adapter.initialize()

    assert adapter._client() is fake_client_cls.return_value
    assert adapter.cache == {}
