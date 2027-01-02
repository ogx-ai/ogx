# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

import asyncio
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from qdrant_client import AsyncQdrantClient, models

from ogx.core.storage.datatypes import KVStoreReference
from ogx.providers.remote.vector_io.qdrant import qdrant as qdrant_module
from ogx.providers.remote.vector_io.qdrant.config import QdrantVectorIOConfig
from ogx.providers.remote.vector_io.qdrant.qdrant import QdrantIndex, QdrantVectorIOAdapter, convert_id
from ogx.providers.utils.memory.vector_store import ChunkForDeletion
from ogx_api import Chunk, ChunkMetadata, OpenAIAttachFileRequest, VectorStore
from ogx_api.file_processors.models import ProcessFileRequest, ProcessFileResponse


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


async def test_concurrent_file_attachments_to_same_vector_store():
    store = _vector_store()
    files_started = 0
    max_concurrent_files = 0
    both_files_started = asyncio.Event()

    async def process_file(request: ProcessFileRequest) -> ProcessFileResponse:
        nonlocal files_started, max_concurrent_files
        files_started += 1
        max_concurrent_files = max(max_concurrent_files, files_started)
        if files_started == 2:
            both_files_started.set()

        try:
            await asyncio.wait_for(both_files_started.wait(), timeout=1)
        finally:
            files_started -= 1

        return ProcessFileResponse(
            chunks=[
                Chunk(
                    content=f"content for {request.file_id}",
                    chunk_id=f"chunk-{request.file_id}",
                    chunk_metadata=ChunkMetadata(),
                )
            ],
            metadata={},
        )

    files_api = AsyncMock()
    files_api.openai_retrieve_file.side_effect = lambda request: SimpleNamespace(filename=f"{request.file_id}.txt")
    file_processor_api = AsyncMock()
    file_processor_api.process_file.side_effect = process_file
    inference_api = AsyncMock()
    inference_api.openai_embeddings.side_effect = lambda request: SimpleNamespace(
        data=[SimpleNamespace(embedding=[1.0, 0.0, 0.0, 0.0]) for _ in request.input]
    )

    adapter = QdrantVectorIOAdapter(
        config=QdrantVectorIOConfig(
            location=":memory:",
            persistence=KVStoreReference(backend="kv_default", namespace="ns"),
        ),
        inference_api=inference_api,
        files_api=files_api,
        file_processor_api=file_processor_api,
    )
    adapter.client = AsyncQdrantClient(location=":memory:")
    adapter.kvstore = AsyncMock()
    adapter.openai_vector_stores[store.identifier] = {
        "id": store.identifier,
        "file_ids": [],
        "file_counts": {"total": 0, "completed": 0, "cancelled": 0, "failed": 0, "in_progress": 0},
        "metadata": {"embedding_model": store.embedding_model, "embedding_dimension": store.embedding_dimension},
        "usage_bytes": 0,
    }

    try:
        await adapter.register_vector_store(store)
        results = await asyncio.gather(
            *(
                adapter.openai_attach_file_to_vector_store(
                    store.identifier,
                    OpenAIAttachFileRequest(file_id=file_id),
                )
                for file_id in ("file-1", "file-2")
            )
        )

        assert max_concurrent_files == 2
        assert all(result.status == "completed" for result in results)
        store_info = adapter.openai_vector_stores[store.identifier]
        assert set(store_info["file_ids"]) == {"file-1", "file-2"}
        assert store_info["file_counts"]["completed"] == 2
        assert (await adapter._client().count(collection_name=store.identifier)).count == 2
    finally:
        await adapter.shutdown()
