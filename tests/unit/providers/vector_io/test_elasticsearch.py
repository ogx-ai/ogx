# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from ogx.core.storage.datatypes import KVStoreReference
from ogx.providers.remote.vector_io.elasticsearch import elasticsearch as es_module
from ogx.providers.remote.vector_io.elasticsearch.config import ElasticsearchVectorIOConfig
from ogx.providers.remote.vector_io.elasticsearch.elasticsearch import (
    ElasticsearchIndex,
    ElasticsearchVectorIOAdapter,
)
from ogx.providers.utils.memory.vector_store import ChunkForDeletion
from ogx_api import ChunkMetadata, EmbeddedChunk, VectorStore


def _vector_store() -> VectorStore:
    return VectorStore(
        identifier="test-index",
        provider_id="elasticsearch",
        embedding_model="test-model",
        embedding_dimension=3,
    )


def _chunk(chunk_id: str) -> EmbeddedChunk:
    return EmbeddedChunk(
        content=f"content of {chunk_id}",
        chunk_id=chunk_id,
        metadata={"document_id": "doc-1"},
        chunk_metadata=ChunkMetadata(document_id="doc-1", chunk_id=chunk_id),
        embedding=[0.1, 0.2, 0.3],
        embedding_model="test-model",
        embedding_dimension=3,
    )


def _make_index() -> ElasticsearchIndex:
    return ElasticsearchIndex(client=MagicMock(), vector_store=_vector_store())


def _make_adapter(config: ElasticsearchVectorIOConfig | None = None) -> ElasticsearchVectorIOAdapter:
    if config is None:
        config = ElasticsearchVectorIOConfig(persistence=KVStoreReference(backend="kv_default", namespace="ns"))
    return ElasticsearchVectorIOAdapter(config=config, inference_api=MagicMock(), files_api=None)


def _search_response(hits: list) -> SimpleNamespace:
    # client.search() returns an ObjectApiResponse; only its .body is a dict
    return SimpleNamespace(body={"hits": {"hits": hits}})


# ---------------------------------------------------------------------------
# add_chunks / delete_chunks: async_bulk is typed to return
# Tuple[int, int | list[Any]], so the error count is narrowed with isinstance
# before comparison (with stats_only=True it is always an int at runtime).
# ---------------------------------------------------------------------------


async def test_add_chunks_rejects_unexpected_async_bulk_result(monkeypatch: pytest.MonkeyPatch):
    index = _make_index()
    monkeypatch.setattr(es_module, "async_bulk", AsyncMock(return_value=(1, ["error"])))

    with pytest.raises(RuntimeError, match="async_bulk returned an unexpected result"):
        await index.add_chunks([_chunk("chunk-a")])


async def test_delete_chunks_rejects_unexpected_async_bulk_result(monkeypatch: pytest.MonkeyPatch):
    index = _make_index()
    monkeypatch.setattr(es_module, "async_bulk", AsyncMock(return_value=(1, ["error"])))

    with pytest.raises(RuntimeError, match="async_bulk returned an unexpected result"):
        await index.delete_chunks([ChunkForDeletion(chunk_id="chunk-a", document_id="doc-1")])


async def test_add_chunks_accepts_count_result(monkeypatch: pytest.MonkeyPatch):
    index = _make_index()
    monkeypatch.setattr(es_module, "async_bulk", AsyncMock(return_value=(2, 0)))

    await index.add_chunks([_chunk("chunk-a"), _chunk("chunk-b")])


# ---------------------------------------------------------------------------
# Query methods pass the search response's .body (the dict) to
# _results_to_chunks, not the ObjectApiResponse wrapper itself.
# ---------------------------------------------------------------------------


async def test_query_vector_reads_response_body():
    index = _make_index()
    index.client.search = AsyncMock(return_value=_search_response([]))

    response = await index.query_vector(np.array([0.1, 0.2, 0.3]), 1, 0.0)

    index.client.search.assert_awaited_once()
    assert response.chunks == []


async def test_query_hybrid_reads_response_body():
    index = _make_index()
    index.client.search = AsyncMock(return_value=_search_response([]))

    response = await index.query_hybrid(np.array([0.1, 0.2, 0.3]), "hello", 1, 0.0, "rrf")

    index.client.search.assert_awaited_once()
    assert response.chunks == []


# ---------------------------------------------------------------------------
# RRF parameters: the allowed set is the single source of truth. The
# rank_windows_size spelling was never part of the API surface, so it is
# dropped with a warning like any other unsupported key instead of being
# silently renamed to rank_window_size.
# ---------------------------------------------------------------------------


async def _rrf_retriever(reranker_params: dict) -> dict:
    index = _make_index()
    index.client.search = AsyncMock(return_value=_search_response([]))

    await index.query_hybrid(np.array([0.1, 0.2, 0.3]), "hello", 5, 0.0, "rrf", reranker_params=reranker_params)

    return index.client.search.await_args.kwargs["retriever"]["rrf"]


async def test_query_hybrid_honors_rank_window_size():
    retriever = await _rrf_retriever({"rank_window_size": 50, "rank_constant": 20})

    assert retriever["rank_window_size"] == 50
    assert retriever["rank_constant"] == 20


async def test_query_hybrid_drops_rank_windows_size_typo(caplog: pytest.LogCaptureFixture):
    with caplog.at_level("WARNING"):
        retriever = await _rrf_retriever({"rank_windows_size": 50})

    # The typo is not honored: rank_window_size keeps the default of k.
    assert retriever["rank_window_size"] == 5
    assert "rank_windows_size" not in retriever
    assert "rank_windows_size" in caplog.text


# ---------------------------------------------------------------------------
# Adapter guards: the client is only created in initialize(), so the _client()
# accessor (used by register/unregister/shutdown/lookup) must fail cleanly
# before it, and a null persistence (optional in the config schema) must be
# rejected instead of crashing kvstore_impl().
# ---------------------------------------------------------------------------


def test_client_accessor_raises_before_initialize():
    adapter = _make_adapter()
    with pytest.raises(RuntimeError, match="Elasticsearch client not initialized"):
        adapter._client()


async def test_shutdown_raises_before_initialize():
    adapter = _make_adapter()
    with pytest.raises(RuntimeError, match="Elasticsearch client not initialized"):
        await adapter.shutdown()


async def test_register_vector_store_raises_before_initialize():
    adapter = _make_adapter()
    with pytest.raises(RuntimeError, match="Elasticsearch client not initialized"):
        await adapter.register_vector_store(_vector_store())


async def test_initialize_rejects_null_persistence(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(es_module, "kvstore_impl", AsyncMock())
    adapter = _make_adapter(ElasticsearchVectorIOConfig(persistence=None))

    with pytest.raises(ValueError, match="persistence is required"):
        await adapter.initialize()
