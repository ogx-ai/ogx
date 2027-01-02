# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

import asyncio
import base64
import io
import json
from collections.abc import AsyncIterator
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from ogx.core.storage.datatypes import SqliteKVStoreConfig
from ogx.core.storage.kvstore.sqlite.sqlite import SqliteKVStoreImpl
from ogx.providers.inline.vector_io.faiss.config import FaissVectorIOConfig
from ogx.providers.inline.vector_io.faiss.faiss import (
    FAISS_INDEX_BATCHES_PREFIX,
    FAISS_INDEX_PREFIX,
    FaissIndex,
    FaissVectorIOAdapter,
    _get_faiss,
)
from ogx.providers.utils.memory.vector_store import ChunkForDeletion
from ogx.providers.utils.vector_io.filters import ComparisonFilter
from ogx_api import Chunk, ChunkMetadata, EmbeddedChunk, Files, HealthStatus, QueryChunksResponse, VectorStore

# This test is a unit test for the FaissVectorIOAdapter class. This should only contain
# tests which are specific to this class. More general (API-level) tests should be placed in
# tests/integration/vector_io/
#
# How to run this test:
#
# pytest tests/unit/providers/vector_io/test_faiss.py \
# -v -s --tb=short --disable-warnings --asyncio-mode=auto

FAISS_PROVIDER = "faiss"


@pytest.fixture(scope="session")
def loop():
    return asyncio.new_event_loop()


@pytest.fixture
def embedding_dimension():
    return 768


@pytest.fixture
def vector_store_id():
    return "test_vector_store"


@pytest.fixture
def sample_chunks():
    import time

    from ogx.providers.utils.vector_io.vector_utils import generate_chunk_id

    chunk_id_1 = generate_chunk_id(document_id="mock-doc-1", chunk_text="MOCK text content 1")
    chunk_id_2 = generate_chunk_id(document_id="mock-doc-2", chunk_text="MOCK text content 1")

    return [
        Chunk(
            content="MOCK text content 1",
            chunk_id=chunk_id_1,
            metadata={"document_id": "mock-doc-1"},
            chunk_metadata=ChunkMetadata(
                chunk_id=chunk_id_1,
                document_id="mock-doc-1",
                created_timestamp=int(time.time()),
                updated_timestamp=int(time.time()),
                content_token_count=4,
            ),
        ),
        Chunk(
            content="MOCK text content 1",
            chunk_id=chunk_id_2,
            metadata={"document_id": "mock-doc-2"},
            chunk_metadata=ChunkMetadata(
                chunk_id=chunk_id_2,
                document_id="mock-doc-2",
                created_timestamp=int(time.time()),
                updated_timestamp=int(time.time()),
                content_token_count=4,
            ),
        ),
    ]


@pytest.fixture
def sample_embeddings(embedding_dimension):
    return np.random.rand(2, embedding_dimension).astype(np.float32)


@pytest.fixture
def mock_vector_store(vector_store_id, embedding_dimension) -> MagicMock:
    mock_vector_store = MagicMock(spec=VectorStore)
    mock_vector_store.embedding_model = "mock_embedding_model"
    mock_vector_store.identifier = vector_store_id
    mock_vector_store.embedding_dimension = embedding_dimension
    return mock_vector_store


@pytest.fixture
def mock_files_api():
    mock_api = MagicMock(spec=Files)
    return mock_api


@pytest.fixture
def faiss_config():
    config = MagicMock(spec=FaissVectorIOConfig)
    config.kvstore = None
    return config


@pytest.fixture
async def faiss_index(embedding_dimension):
    index = await FaissIndex.create(dimension=embedding_dimension)
    yield index


async def test_faiss_query_vector_returns_infinity_when_query_and_embedding_are_identical(
    faiss_index, sample_chunks, sample_embeddings, embedding_dimension
):
    # Create EmbeddedChunk objects from chunks and embeddings
    embedded_chunks = [
        EmbeddedChunk(
            content=chunk.content,
            chunk_id=chunk.chunk_id,
            metadata=chunk.metadata,
            chunk_metadata=chunk.chunk_metadata,
            embedding=embedding.tolist(),
            embedding_model="test-embedding-model",
            embedding_dimension=embedding_dimension,
        )
        for chunk, embedding in zip(sample_chunks, sample_embeddings, strict=False)
    ]
    await faiss_index.add_chunks(embedded_chunks)
    query_embedding = np.random.rand(embedding_dimension).astype(np.float32)

    with patch.object(faiss_index.index, "search") as mock_search:
        mock_search.return_value = (np.array([[0.0, 0.1]]), np.array([[0, 1]]))

        response = await faiss_index.query_vector(embedding=query_embedding, k=2, score_threshold=0.0)

        assert isinstance(response, QueryChunksResponse)
        assert len(response.chunks) == 2
        assert len(response.scores) == 2

        assert response.scores[0] == float("inf")  # infinity (1.0 / 0.0)
        assert response.scores[1] == 10.0  # (1.0 / 0.1 = 10.0)

        assert response.chunks[0] == embedded_chunks[0]
        assert response.chunks[1] == embedded_chunks[1]


async def test_meta_index_populated_on_add_chunks(faiss_index, sample_chunks, sample_embeddings, embedding_dimension):
    """_meta_index should reflect every (key, value) pair from added chunk metadata."""
    embedded_chunks = [
        EmbeddedChunk(
            content=chunk.content,
            chunk_id=chunk.chunk_id,
            metadata=chunk.metadata,
            chunk_metadata=chunk.chunk_metadata,
            embedding=embedding.tolist(),
            embedding_model="test-embedding-model",
            embedding_dimension=embedding_dimension,
        )
        for chunk, embedding in zip(sample_chunks, sample_embeddings, strict=False)
    ]
    await faiss_index.add_chunks(embedded_chunks)

    # Both chunks have "document_id" key with distinct values
    assert "document_id" in faiss_index._meta_index
    assert "mock-doc-1" in faiss_index._meta_index["document_id"]
    assert "mock-doc-2" in faiss_index._meta_index["document_id"]
    assert faiss_index._meta_index["document_id"]["mock-doc-1"] == {0}
    assert faiss_index._meta_index["document_id"]["mock-doc-2"] == {1}


async def test_meta_index_updated_on_delete_chunks(faiss_index, sample_chunks, sample_embeddings, embedding_dimension):
    """After deleting a chunk, its position should be removed and remaining positions shifted."""
    from ogx.providers.utils.memory.vector_store import ChunkForDeletion

    embedded_chunks = [
        EmbeddedChunk(
            content=chunk.content,
            chunk_id=chunk.chunk_id,
            metadata=chunk.metadata,
            chunk_metadata=chunk.chunk_metadata,
            embedding=embedding.tolist(),
            embedding_model="test-embedding-model",
            embedding_dimension=embedding_dimension,
        )
        for chunk, embedding in zip(sample_chunks, sample_embeddings, strict=False)
    ]
    await faiss_index.add_chunks(embedded_chunks)

    # Delete the first chunk (position 0); the second chunk should shift to position 0
    await faiss_index.delete_chunks([ChunkForDeletion(chunk_id=sample_chunks[0].chunk_id, document_id="mock-doc-1")])

    assert "mock-doc-1" not in faiss_index._meta_index.get("document_id", {})
    # mock-doc-2 was at position 1, should have shifted to 0
    assert faiss_index._meta_index["document_id"]["mock-doc-2"] == {0}


async def test_add_chunks_replaces_existing_chunk_id(
    faiss_index, sample_chunks, sample_embeddings, embedding_dimension
):
    """Re-adding a chunk with an existing chunk_id should replace it, not duplicate it."""
    embedded_chunks = [
        EmbeddedChunk(
            content=chunk.content,
            chunk_id=chunk.chunk_id,
            metadata=chunk.metadata,
            chunk_metadata=chunk.chunk_metadata,
            embedding=embedding.tolist(),
            embedding_model="test-embedding-model",
            embedding_dimension=embedding_dimension,
        )
        for chunk, embedding in zip(sample_chunks, sample_embeddings, strict=True)
    ]
    # Give the first chunk a metadata value that will change on replacement, so the
    # stale _meta_index entry must be cleaned up.
    embedded_chunks[0] = embedded_chunks[0].model_copy(update={"metadata": {"document_id": "mock-doc-1", "version": 1}})
    await faiss_index.add_chunks(embedded_chunks)
    assert faiss_index.index.ntotal == 2
    assert len(faiss_index.chunk_ids) == 2

    new_embedding = np.random.rand(embedding_dimension).astype(np.float32)
    updated = EmbeddedChunk(
        content="updated content",
        chunk_id=sample_chunks[0].chunk_id,
        metadata={"document_id": "mock-doc-1", "version": 2},
        chunk_metadata=sample_chunks[0].chunk_metadata,
        embedding=new_embedding.tolist(),
        embedding_model="test-embedding-model",
        embedding_dimension=embedding_dimension,
    )
    await faiss_index.add_chunks([updated])

    # Count is unchanged and the stored chunk reflects the new content and vector.
    assert faiss_index.index.ntotal == 2
    assert faiss_index.chunk_ids.count(sample_chunks[0].chunk_id) == 1
    position = faiss_index.chunk_ids.index(sample_chunks[0].chunk_id)
    assert position == 1
    stored = faiss_index.chunk_by_index[position]
    assert stored.content == "updated content"
    assert np.allclose(faiss_index.index.reconstruct(position), new_embedding)

    # The replaced chunk moved to the end, so the surviving chunk shifted to position 0
    # and the metadata index reflects both the shift and the replaced metadata.
    assert faiss_index._meta_index["document_id"] == {"mock-doc-2": {0}, "mock-doc-1": {1}}
    assert faiss_index._meta_index["version"] == {2: {1}}


async def test_add_chunks_deduplicates_within_batch(faiss_index, sample_chunks, embedding_dimension):
    """A single add_chunks call with repeated chunk_ids should keep only the last occurrence."""
    embedding = np.random.rand(embedding_dimension).astype(np.float32).tolist()
    chunk_id = sample_chunks[0].chunk_id
    embedded_chunks = [
        EmbeddedChunk(
            content=f"content {i}",
            chunk_id=chunk_id,
            metadata={"document_id": "mock-doc-1"},
            chunk_metadata=sample_chunks[0].chunk_metadata,
            embedding=embedding,
            embedding_model="test-embedding-model",
            embedding_dimension=embedding_dimension,
        )
        for i in range(3)
    ]
    await faiss_index.add_chunks(embedded_chunks)

    assert faiss_index.index.ntotal == 1
    assert faiss_index.chunk_ids == [chunk_id]
    assert faiss_index.chunk_by_index[0].content == "content 2"


async def test_add_chunks_replaces_existing_and_appends_new_in_single_batch(
    faiss_index, sample_chunks, sample_embeddings, embedding_dimension
):
    """A batch mixing an existing chunk_id with a new one should replace the former and append the latter."""
    embedded_chunks = [
        EmbeddedChunk(
            content=chunk.content,
            chunk_id=chunk.chunk_id,
            metadata=chunk.metadata,
            chunk_metadata=chunk.chunk_metadata,
            embedding=embedding.tolist(),
            embedding_model="test-embedding-model",
            embedding_dimension=embedding_dimension,
        )
        for chunk, embedding in zip(sample_chunks, sample_embeddings, strict=True)
    ]
    await faiss_index.add_chunks(embedded_chunks)

    new_embedding = np.random.rand(embedding_dimension).astype(np.float32)
    updated = EmbeddedChunk(
        content="updated content",
        chunk_id=sample_chunks[0].chunk_id,
        metadata=sample_chunks[0].metadata,
        chunk_metadata=sample_chunks[0].chunk_metadata,
        embedding=sample_embeddings[0].tolist(),
        embedding_model="test-embedding-model",
        embedding_dimension=embedding_dimension,
    )
    fresh = EmbeddedChunk(
        content="brand new content",
        chunk_id="brand-new-chunk",
        metadata={"document_id": "mock-doc-3"},
        chunk_metadata=ChunkMetadata(
            chunk_id="brand-new-chunk",
            document_id="mock-doc-3",
            created_timestamp=0,
            updated_timestamp=0,
            content_token_count=4,
        ),
        embedding=new_embedding.tolist(),
        embedding_model="test-embedding-model",
        embedding_dimension=embedding_dimension,
    )
    await faiss_index.add_chunks([updated, fresh])

    # The replaced chunk is removed first, so the surviving chunk shifts to position 0
    # and the two batch chunks are appended at positions 1 and 2.
    assert faiss_index.index.ntotal == 3
    assert faiss_index.chunk_ids == [sample_chunks[1].chunk_id, sample_chunks[0].chunk_id, "brand-new-chunk"]
    assert faiss_index._meta_index["document_id"] == {"mock-doc-2": {0}, "mock-doc-1": {1}, "mock-doc-3": {2}}


async def test_resolve_filter_positions_eq(faiss_index, sample_chunks, sample_embeddings, embedding_dimension):
    """eq filter should return only positions whose metadata value matches exactly."""
    embedded_chunks = [
        EmbeddedChunk(
            content=chunk.content,
            chunk_id=chunk.chunk_id,
            metadata=chunk.metadata,
            chunk_metadata=chunk.chunk_metadata,
            embedding=embedding.tolist(),
            embedding_model="test-embedding-model",
            embedding_dimension=embedding_dimension,
        )
        for chunk, embedding in zip(sample_chunks, sample_embeddings, strict=False)
    ]
    await faiss_index.add_chunks(embedded_chunks)

    from ogx.providers.utils.vector_io.filters import ComparisonFilter

    result = faiss_index._resolve_filter_positions(ComparisonFilter(key="document_id", value="mock-doc-1", type="eq"))
    assert result == {0}

    result = faiss_index._resolve_filter_positions(ComparisonFilter(key="document_id", value="missing-doc", type="eq"))
    assert result == set()


async def test_resolve_filter_positions_in_nin(faiss_index, sample_chunks, sample_embeddings, embedding_dimension):
    """in/nin filters should include/exclude the listed values."""
    embedded_chunks = [
        EmbeddedChunk(
            content=chunk.content,
            chunk_id=chunk.chunk_id,
            metadata=chunk.metadata,
            chunk_metadata=chunk.chunk_metadata,
            embedding=embedding.tolist(),
            embedding_model="test-embedding-model",
            embedding_dimension=embedding_dimension,
        )
        for chunk, embedding in zip(sample_chunks, sample_embeddings, strict=False)
    ]
    await faiss_index.add_chunks(embedded_chunks)

    from ogx.providers.utils.vector_io.filters import ComparisonFilter

    result = faiss_index._resolve_filter_positions(
        ComparisonFilter(key="document_id", value=["mock-doc-1", "mock-doc-2"], type="in")
    )
    assert result == {0, 1}

    result = faiss_index._resolve_filter_positions(
        ComparisonFilter(key="document_id", value=["mock-doc-1"], type="nin")
    )
    assert result == {1}


async def test_resolve_filter_positions_compound(faiss_index, sample_chunks, sample_embeddings, embedding_dimension):
    """CompoundFilter and/or should correctly combine sub-filter position sets."""
    embedded_chunks = [
        EmbeddedChunk(
            content=chunk.content,
            chunk_id=chunk.chunk_id,
            metadata=chunk.metadata,
            chunk_metadata=chunk.chunk_metadata,
            embedding=embedding.tolist(),
            embedding_model="test-embedding-model",
            embedding_dimension=embedding_dimension,
        )
        for chunk, embedding in zip(sample_chunks, sample_embeddings, strict=False)
    ]
    await faiss_index.add_chunks(embedded_chunks)

    from ogx.providers.utils.vector_io.filters import ComparisonFilter, CompoundFilter

    # AND: only positions matching both — no chunk has both doc ids, so empty
    result = faiss_index._resolve_filter_positions(
        CompoundFilter(
            type="and",
            filters=[
                ComparisonFilter(key="document_id", value="mock-doc-1", type="eq"),
                ComparisonFilter(key="document_id", value="mock-doc-2", type="eq"),
            ],
        )
    )
    assert result == set()

    # OR: positions matching either
    result = faiss_index._resolve_filter_positions(
        CompoundFilter(
            type="or",
            filters=[
                ComparisonFilter(key="document_id", value="mock-doc-1", type="eq"),
                ComparisonFilter(key="document_id", value="mock-doc-2", type="eq"),
            ],
        )
    )
    assert result == {0, 1}


async def test_query_vector_with_filter_returns_correct_chunks(embedding_dimension):
    """Filtered query_vector should only return chunks matching the filter."""
    import time

    from ogx.providers.utils.vector_io.filters import ComparisonFilter
    from ogx.providers.utils.vector_io.vector_utils import generate_chunk_id

    idx = await FaissIndex.create(dimension=embedding_dimension)
    rng = np.random.default_rng(0)

    chunks = []
    for i, topic in enumerate(["ai", "ml", "ai", "cv"]):
        cid = generate_chunk_id(document_id=f"doc{i}", chunk_text=f"content {i}")
        chunks.append(
            EmbeddedChunk(
                content=f"content {i}",
                chunk_id=cid,
                metadata={"topic": topic},
                chunk_metadata=ChunkMetadata(
                    chunk_id=cid,
                    document_id=f"doc{i}",
                    created_timestamp=int(time.time()),
                    updated_timestamp=int(time.time()),
                    content_token_count=2,
                ),
                embedding=rng.random(embedding_dimension, dtype=np.float32).tolist(),
                embedding_model="test-model",
                embedding_dimension=embedding_dimension,
            )
        )
    await idx.add_chunks(chunks)

    f = ComparisonFilter(key="topic", value="ai", type="eq")
    response = await idx.query_vector(
        embedding=rng.random(embedding_dimension, dtype=np.float32),
        k=10,
        score_threshold=0.0,
        filters=f,
    )

    assert len(response.chunks) == 2
    assert all(c.metadata["topic"] == "ai" for c in response.chunks)


async def test_health_success():
    """Test that the health check returns OK status when faiss is working correctly."""
    # Create a fresh instance of FaissVectorIOAdapter for testing
    config = MagicMock()
    inference_api = MagicMock()
    files_api = MagicMock()

    mock_faiss = MagicMock()
    mock_faiss.IndexFlatL2.return_value = MagicMock()

    with patch("ogx.providers.inline.vector_io.faiss.faiss._get_faiss", return_value=mock_faiss):
        adapter = FaissVectorIOAdapter(config=config, inference_api=inference_api, files_api=files_api)

        # Calling the health method directly
        response = await adapter.health()

        # Verifying the response
        assert isinstance(response, dict)
        assert response["status"] == HealthStatus.OK
        assert "message" not in response

        # Verifying that IndexFlatL2 was called with the correct dimension
        mock_faiss.IndexFlatL2.assert_called_once_with(128)  # VECTOR_DIMENSION is 128


async def test_health_failure():
    """Test that the health check returns ERROR status when faiss encounters an error."""
    # Create a fresh instance of FaissVectorIOAdapter for testing
    config = MagicMock()
    inference_api = MagicMock()
    files_api = MagicMock()

    mock_faiss = MagicMock()
    mock_faiss.IndexFlatL2.side_effect = Exception("Test error")

    with patch("ogx.providers.inline.vector_io.faiss.faiss._get_faiss", return_value=mock_faiss):
        adapter = FaissVectorIOAdapter(config=config, inference_api=inference_api, files_api=files_api)

        # Calling the health method directly
        response = await adapter.health()

        # Verifying the response
        assert isinstance(response, dict)
        assert response["status"] == HealthStatus.ERROR
        assert response["message"] == "Health check failed: Test error"


def _make_embedded_chunk(chunk_id: str, doc_id: str, dim: int, seed: int, content: str = "note") -> EmbeddedChunk:
    vec = np.random.default_rng(seed).standard_normal(dim, dtype=np.float32).tolist()
    meta = ChunkMetadata(
        chunk_id=chunk_id, document_id=doc_id, created_timestamp=0, updated_timestamp=0, content_token_count=3
    )
    return EmbeddedChunk(
        content=f"{content}-{chunk_id}",
        chunk_id=chunk_id,
        metadata={"document_id": doc_id},
        chunk_metadata=meta,
        embedding=vec,
        embedding_model="test-model",
        embedding_dimension=dim,
    )


@pytest.fixture
async def sqlite_kv(tmp_path: Path) -> AsyncIterator[SqliteKVStoreImpl]:
    kvstore = SqliteKVStoreImpl(SqliteKVStoreConfig(db_path=str(tmp_path / "kv.db")))
    await kvstore.initialize()
    yield kvstore
    await kvstore.shutdown()


async def test_incremental_kvstore_persistence_tail_ops_and_prefix_isolation(sqlite_kv: SqliteKVStoreImpl) -> None:
    dim = 16
    c1, c2 = _make_embedded_chunk("c1", "doc1", dim, 1), _make_embedded_chunk("c2", "doc1", dim, 2)
    c3, c2_v2 = _make_embedded_chunk("c3", "doc2", dim, 3), _make_embedded_chunk("c2", "doc1-v2", dim, 22, "updated")
    c4, c5 = _make_embedded_chunk("c4", "doc4", dim, 4), _make_embedded_chunk("c5", "doc5", dim, 5)
    store = await FaissIndex.create(dimension=dim, kvstore=sqlite_kv, bank_id="bank-1")
    child = await FaissIndex.create(dimension=dim, kvstore=sqlite_kv, bank_id="bank-1:child")
    neighbor = await FaissIndex.create(dimension=dim, kvstore=sqlite_kv, bank_id="bank1a")
    for batch in ([c1, c2], [c3], [c2_v2]):
        await store.add_chunks(batch)
    await child.add_chunks([_make_embedded_chunk("child-c1", "child-doc", dim, 99)])
    await neighbor.add_chunks([_make_embedded_chunk("nbr-c1", "nbr-doc", dim, 98)])
    await store.delete_chunks([ChunkForDeletion(chunk_id="c2", document_id="doc1-v2")])
    assert len(store.chunk_by_index) == len(store.chunk_ids) == store.index.ntotal == 2
    await store.add_chunks([c4])

    orig_set = sqlite_kv.set

    async def fail_manifest_once(key: str, value: str, expiration: datetime | None = None) -> None:
        if key.startswith(FAISS_INDEX_PREFIX):
            raise RuntimeError("Failed to commit manifest")
        await orig_set(key=key, value=value, expiration=expiration)

    sqlite_kv.set = fail_manifest_once  # type: ignore[method-assign]
    try:
        with pytest.raises(RuntimeError, match="Failed to commit manifest"):
            await store.add_chunks([_make_embedded_chunk("c1", "doc1-aborted", dim, 55, "aborted")])
    finally:
        sqlite_kv.set = orig_set  # type: ignore[method-assign]
    assert store.chunk_ids == ["c1", "c3", "c4"] and store.chunk_by_index[0].content == "note-c1"
    await store.add_chunks([c5])

    res = await store.query_vector(
        np.array(c4.embedding, dtype=np.float32),
        k=2,
        score_threshold=0.0,
        filters=ComparisonFilter(key="document_id", value="doc4", type="eq"),
    )
    assert [c.chunk_id for c in res.chunks] == ["c4"]
    assert len(await store._list_stored_batch_ids()) == 4
    reloaded = await FaissIndex.create(dimension=dim, kvstore=sqlite_kv, bank_id="bank-1")
    assert reloaded.chunk_ids == ["c1", "c3", "c4", "c5"] and reloaded.chunk_by_index[0].content == "note-c1"
    assert reloaded._meta_index["document_id"] == {"doc1": {0}, "doc2": {1}, "doc4": {2}, "doc5": {3}}
    for pos, src in ((0, c1), (1, c3), (2, c4), (3, c5)):
        assert np.allclose(reloaded.index.reconstruct(pos), np.array(src.embedding, dtype=np.float32))

    stale_chunk = _make_embedded_chunk("c1", "doc1-uncommitted", dim, 77, "uncommitted")
    uncommitted_key = f"{FAISS_INDEX_BATCHES_PREFIX}bank-1:{99:016x}"
    await sqlite_kv.set(
        uncommitted_key,
        f'{{"bank_id":"bank-1","batch":99,"chunks":[{stale_chunk.model_dump_json()}]}}',
    )
    recovered = await FaissIndex.create(dimension=dim, kvstore=sqlite_kv, bank_id="bank-1")
    assert recovered.chunk_by_index[0].content == "note-c1"
    assert await sqlite_kv.get(uncommitted_key) is None

    orig_keys_in_range = sqlite_kv.keys_in_range

    async def namespaced_and_collated_keys(start_key: str, end_key: str) -> list[str]:
        raw = await orig_keys_in_range(start_key, end_key)
        extra = [f"{FAISS_INDEX_BATCHES_PREFIX}bank1a:{1:016x}"]
        return [f"vector_io::faiss:{k}" for k in raw + extra]

    sqlite_kv.keys_in_range = namespaced_and_collated_keys  # type: ignore[method-assign]
    try:
        await recovered.delete()
    finally:
        sqlite_kv.keys_in_range = orig_keys_in_range  # type: ignore[method-assign]
    assert recovered.chunk_ids == [] and recovered.chunk_by_index == {} and recovered.index.ntotal == 0
    assert await sqlite_kv.get(f"{FAISS_INDEX_PREFIX}bank-1") is None
    assert await recovered._list_stored_batch_ids() == []
    assert (await FaissIndex.create(dimension=dim, kvstore=sqlite_kv, bank_id="bank-1:child")).chunk_ids == ["child-c1"]
    assert (await FaissIndex.create(dimension=dim, kvstore=sqlite_kv, bank_id="bank1a")).chunk_ids == ["nbr-c1"]


async def test_legacy_v3_monolithic_blob_migrates_incrementally(sqlite_kv: SqliteKVStoreImpl) -> None:
    dim, faiss = 8, _get_faiss()
    c0, ghost = _make_embedded_chunk("legacy-0", "doc0", dim, 7), _make_embedded_chunk("ghost-1", "doc9", dim, 9)
    c1 = _make_embedded_chunk("new-1", "doc1", dim, 8)
    raw_idx, buf = faiss.IndexFlatL2(dim), io.BytesIO()
    raw_idx.add(np.array([c0.embedding], dtype=np.float32))
    np.save(buf, faiss.serialize_index(raw_idx), allow_pickle=False)
    b64_idx = base64.b64encode(buf.getvalue()).decode()
    await sqlite_kv.set(
        f"{FAISS_INDEX_PREFIX}legacy_bank",
        json.dumps(
            {
                "chunk_by_index": {"0": c0.model_dump_json(), "1": ghost.model_dump_json()},
                "faiss_index": b64_idx,
            }
        ),
    )
    loaded = await FaissIndex.create(dimension=dim, kvstore=sqlite_kv, bank_id="legacy_bank")
    assert loaded.chunk_ids == ["legacy-0"] and len(loaded.chunk_by_index) == 1
    await loaded.add_chunks([c1])
    manifest = json.loads(await sqlite_kv.get(f"{FAISS_INDEX_PREFIX}legacy_bank") or "{}")
    assert "chunk_by_index" not in manifest and manifest["chunk_ids"] == ["legacy-0", "new-1"]
    reloaded = await FaissIndex.create(dimension=dim, kvstore=sqlite_kv, bank_id="legacy_bank")
    assert reloaded.chunk_ids == ["legacy-0", "new-1"]
    for pos, src in ((0, c0), (1, c1)):
        assert np.allclose(reloaded.index.reconstruct(pos), np.array(src.embedding, dtype=np.float32))
    await reloaded.delete_chunks(
        [
            ChunkForDeletion(chunk_id="legacy-0", document_id="doc0"),
            ChunkForDeletion(chunk_id="new-1", document_id="doc1"),
        ]
    )
    assert reloaded.chunk_ids == [] and reloaded.chunk_by_index == {} and await reloaded._list_stored_batch_ids() == []


async def test_incremental_attach_and_delete_do_not_rewrite_store_or_stall_loop(
    sqlite_kv: SqliteKVStoreImpl,
) -> None:
    dim = 768
    store = await FaissIndex.create(dimension=dim, kvstore=sqlite_kv, bank_id="shared_store")
    await store.add_chunks([_make_embedded_chunk(f"base-{i}", "base-doc", dim, i) for i in range(1500)])
    bytes_written: list[int] = []
    orig_set = sqlite_kv.set

    async def tracked_set(key: str, value: str, expiration: datetime | None = None) -> None:
        bytes_written.append(len(value))
        await orig_set(key=key, value=value, expiration=expiration)

    sqlite_kv.set = tracked_set  # type: ignore[method-assign]
    stop, ticks = asyncio.Event(), 0

    async def stream_ticker() -> None:
        nonlocal ticks
        while not stop.is_set():
            await asyncio.sleep(0)
            ticks += 1

    ticker = asyncio.create_task(stream_ticker())
    try:
        note = [_make_embedded_chunk(f"note-{i}", "note-doc", dim, 5000 + i) for i in range(3)]
        t0 = ticks
        await store.add_chunks(note)
        attach_ticks, attach_bytes = ticks - t0, sum(bytes_written)
        bytes_written.clear()
        t1 = ticks
        await store.delete_chunks([ChunkForDeletion(chunk_id=c.chunk_id, document_id="note-doc") for c in note])
        delete_ticks, delete_bytes = ticks - t1, sum(bytes_written)
    finally:
        sqlite_kv.set = orig_set  # type: ignore[method-assign]
        stop.set()
        await ticker
    assert attach_bytes < 200_000 and delete_bytes < 100_000
    assert attach_ticks > 0 and delete_ticks > 0
