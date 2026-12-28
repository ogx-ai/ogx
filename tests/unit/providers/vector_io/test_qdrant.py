# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

import os
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from qdrant_client import models

from ogx.core.storage.datatypes import KVStoreReference, PostgresSqlStoreConfig, SqlStoreReference
from ogx.core.storage.sqlstore import sqlstore as sqlstore_module
from ogx.providers.remote.vector_io.qdrant import qdrant as qdrant_module
from ogx.providers.remote.vector_io.qdrant.config import QdrantVectorIOConfig
from ogx.providers.remote.vector_io.qdrant.qdrant import QdrantIndex, QdrantVectorIOAdapter, convert_id
from ogx.providers.utils.memory.openai_vector_store_mixin import TABLE_VECTOR_STORE_FILES, TABLE_VECTOR_STORES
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


@pytest.mark.skipif(
    not os.environ.get("ENABLE_POSTGRES_TESTS"),
    reason="PostgreSQL tests require ENABLE_POSTGRES_TESTS",
)
async def test_qdrant_file_listing_with_postgres_metadata(monkeypatch: pytest.MonkeyPatch):
    postgres = PostgresSqlStoreConfig(
        host=os.environ.get("POSTGRES_HOST", "localhost"),
        port=int(os.environ.get("POSTGRES_PORT", "5432")),
        db=os.environ.get("POSTGRES_DB", "ogx"),
        user=os.environ.get("POSTGRES_USER", "ogx"),
        password=os.environ.get("POSTGRES_PASSWORD", "ogx"),
    )
    monkeypatch.setattr(sqlstore_module, "_SQLSTORE_BACKENDS", {})
    monkeypatch.setattr(sqlstore_module, "_SQLSTORE_INSTANCES", {})
    monkeypatch.setattr(sqlstore_module, "_SQLSTORE_LOCKS", {})
    sqlstore_module.register_sqlstore_backends({"test_postgres": postgres})
    kvstore = AsyncMock()
    kvstore.values_in_range.return_value = []
    kvstore.get.return_value = "1"
    monkeypatch.setattr(qdrant_module, "kvstore_impl", AsyncMock(return_value=kvstore))
    monkeypatch.setattr("ogx.providers.utils.memory.openai_vector_store_mixin.validate_tiktoken_encoding", lambda: None)
    config = QdrantVectorIOConfig(
        location=":memory:",
        persistence=KVStoreReference(backend="kv_default", namespace="qdrant-test"),
        metadata_store=SqlStoreReference(backend="test_postgres", table_name="vector_store_metadata"),
    )
    adapter = QdrantVectorIOAdapter(config=config, inference_api=MagicMock(), files_api=None)
    store_id = f"vs_{uuid.uuid4().hex}"
    file_ids = [f"file_{i}" for i in range(1, 7)]

    try:
        await adapter.initialize()
        assert adapter.metadata_store is not None
        assert adapter.metadata_store.database_type == "sql_postgres"
        await adapter._save_openai_vector_store(store_id, {"id": store_id, "file_ids": file_ids})
        for i, file_id in enumerate(file_ids, start=1):
            await adapter._save_openai_vector_store_file(
                store_id,
                file_id,
                {
                    "id": file_id,
                    "object": "vector_store.file",
                    "usage_bytes": 0,
                    "created_at": i,
                    "vector_store_id": store_id,
                    "status": "failed" if i == 3 else "completed",
                    "chunking_strategy": {"type": "auto"},
                },
                [],
            )
        await adapter.metadata_store.sql_store.update(
            TABLE_VECTOR_STORE_FILES,
            {"created_at": None, "status": None},
            where={"store_id": store_id, "file_id": "file_6"},
        )
        await adapter._create_metadata_tables()
        restored = await adapter.metadata_store.sql_store.fetch_one(
            TABLE_VECTOR_STORE_FILES, where={"store_id": store_id, "file_id": "file_6"}
        )
        assert restored is not None
        assert (restored["created_at"], restored["status"]) == (6, "completed")
        adapter.openai_file_batches["batch_test"] = {"vector_store_id": store_id, "file_ids": file_ids[1:]}
        with patch.object(adapter, "_load_openai_vector_store_file", side_effect=AssertionError("unexpected file read")):
            first = await adapter.openai_list_files_in_vector_store(store_id, limit=2, filter="completed")
            second = await adapter.openai_list_files_in_vector_store(
                store_id, limit=2, after=first.last_id, filter="completed"
            )
            previous = await adapter.openai_list_files_in_vector_store(
                store_id, limit=1, before="file_1", filter="completed"
            )
            batch = await adapter.openai_list_files_in_vector_store_file_batch(
                "batch_test", store_id, limit=2, before="file_2", filter="completed"
            )
            window = await adapter.openai_list_files_in_vector_store(
                store_id, limit=2, order="asc", after="file_1", before="file_6"
            )

        assert [file.id for file in first.data] == ["file_6", "file_5"]
        assert first.has_more
        assert [file.id for file in second.data] == ["file_4", "file_2"]
        assert second.has_more
        assert [file.id for file in previous.data] == ["file_2"]
        assert previous.has_more
        assert [file.id for file in batch.data] == ["file_5", "file_4"]
        assert batch.has_more
        assert [file.id for file in window.data] == ["file_4", "file_5"]
        assert window.has_more
        file_5 = await adapter._load_openai_vector_store_file(store_id, "file_5")
        file_5["created_at"] = 6
        await adapter._update_openai_vector_store_file(store_id, "file_5", file_5)
        tie_first = await adapter.openai_list_files_in_vector_store(store_id, limit=1)
        tie_second = await adapter.openai_list_files_in_vector_store(store_id, limit=1, after=tie_first.last_id)
        tie_previous = await adapter.openai_list_files_in_vector_store(store_id, limit=1, before=tie_second.first_id)
        assert [file.id for file in tie_first.data] == ["file_5"]
        assert [file.id for file in tie_second.data] == ["file_6"]
        assert [file.id for file in tie_previous.data] == ["file_5"]
    finally:
        if adapter.metadata_store:
            await adapter.metadata_store.sql_store.delete(TABLE_VECTOR_STORE_FILES, where={"store_id": store_id})
            await adapter.metadata_store.sql_store.delete(TABLE_VECTOR_STORES, where={"id": store_id})
        if adapter.client:
            await adapter.shutdown()
        await sqlstore_module.shutdown_sqlstore_backends()
