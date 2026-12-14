# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import ValidationError

from ogx.providers.remote.vector_io.pgvector.config import (
    PGVectorHNSWVectorIndex,
    PGVectorIVFFlatVectorIndex,
    PGVectorVectorIOConfig,
)
from ogx.providers.remote.vector_io.pgvector.pgvector import (
    PGVectorIndex,
    PGVectorVectorIOAdapter,
    check_extension_version,
)
from ogx_api import VectorStore


@pytest.fixture
def mock_vector_store():
    store = MagicMock(spec=VectorStore)
    store.identifier = "test-store-123"
    store.embedding_dimension = 128
    return store


@pytest.fixture
def mock_pool():
    pool = MagicMock()
    conn = AsyncMock()
    conn.execute = AsyncMock()
    conn.fetchrow = AsyncMock(return_value=None)
    conn.fetchval = AsyncMock(return_value=0)
    acm = AsyncMock()
    acm.__aenter__ = AsyncMock(return_value=conn)
    acm.__aexit__ = AsyncMock(return_value=False)
    pool.acquire = MagicMock(return_value=acm)
    return pool, conn


@pytest.fixture
def pool_factory(mock_pool):
    pool, _ = mock_pool
    return AsyncMock(return_value=pool)


def _make_index(mock_vector_store, pool_factory, vector_index, distance_metric: str | None = "COSINE") -> PGVectorIndex:
    return PGVectorIndex(
        vector_store=mock_vector_store,
        dimension=128,
        pool_factory=pool_factory,
        distance_metric=distance_metric,
        vector_index=vector_index,
    )


async def test_create_hnsw_vector_index_rejects_ivfflat_config(mock_vector_store, pool_factory, mock_pool):
    _, conn = mock_pool
    index = _make_index(mock_vector_store, pool_factory, PGVectorIVFFlatVectorIndex())
    with pytest.raises(RuntimeError, match="Failed to create HNSW vector index"):
        await index.create_hnsw_vector_index(conn)
    conn.execute.assert_not_awaited()


async def test_create_ivfflat_vector_index_rejects_hnsw_config(mock_vector_store, pool_factory, mock_pool):
    _, conn = mock_pool
    index = _make_index(mock_vector_store, pool_factory, PGVectorHNSWVectorIndex())
    with pytest.raises(RuntimeError, match="Failed to create IVFFlat vector index"):
        await index.create_ivfflat_vector_index(conn)
    conn.execute.assert_not_awaited()


async def test_fetch_number_of_records_returns_count(mock_vector_store, pool_factory, mock_pool):
    _, conn = mock_pool
    conn.fetchval = AsyncMock(return_value=42)
    index = _make_index(mock_vector_store, pool_factory, PGVectorHNSWVectorIndex())
    index.table_name = "vs_test"
    index._quoted_table = '"vs_test"'
    assert await index.fetch_number_of_records(conn) == 42


async def test_fetch_number_of_records_returns_zero_for_empty_table(mock_vector_store, pool_factory, mock_pool):
    _, conn = mock_pool
    conn.fetchval = AsyncMock(return_value=0)
    index = _make_index(mock_vector_store, pool_factory, PGVectorHNSWVectorIndex())
    index.table_name = "vs_test"
    index._quoted_table = '"vs_test"'
    assert await index.fetch_number_of_records(conn) == 0


async def test_check_extension_version_returns_version():
    conn = AsyncMock()
    conn.fetchval = AsyncMock(return_value="0.7.0")
    assert await check_extension_version(conn) == "0.7.0"


async def test_check_extension_version_returns_none_when_missing():
    conn = AsyncMock()
    conn.fetchval = AsyncMock(return_value=None)
    assert await check_extension_version(conn) is None


def test_ivfflat_config_rejects_probes_greater_than_lists():
    with pytest.raises(ValidationError):
        PGVectorIVFFlatVectorIndex(probes=100, lists=50)


def test_ivfflat_config_rejects_probes_equal_to_lists():
    with pytest.raises(ValidationError):
        PGVectorIVFFlatVectorIndex(probes=50, lists=50)


def test_vector_io_config_defaults_are_valid():
    config = PGVectorVectorIOConfig(host="localhost")
    assert config.distance_metric == "COSINE"
    assert config.vector_index.type == "HNSW"


def test_pgvector_index_rejects_null_distance_metric(mock_vector_store, pool_factory):
    with pytest.raises(ValueError, match="Failed to initialize PGVectorIndex: distance_metric is required"):
        _make_index(mock_vector_store, pool_factory, PGVectorHNSWVectorIndex(), distance_metric=None)


def test_pgvector_index_rejects_null_vector_index(mock_vector_store, pool_factory):
    with pytest.raises(ValueError, match="Failed to initialize PGVectorIndex: vector_index is required"):
        _make_index(mock_vector_store, pool_factory, None)


async def test_adapter_initialize_rejects_null_persistence(mock_pool):
    config = PGVectorVectorIOConfig(host="localhost")
    adapter = PGVectorVectorIOAdapter(config, MagicMock(), None)
    with pytest.raises(ValueError, match="Failed to initialize PGVector vector store: persistence is required"):
        await adapter.initialize()
    mock_pool[1].execute.assert_not_awaited()


async def test_create_ivfflat_vector_index_rejects_null_lists(mock_vector_store, pool_factory, mock_pool):
    _, conn = mock_pool
    conn.fetchval = AsyncMock(return_value=10_000)
    index = _make_index(mock_vector_store, pool_factory, PGVectorIVFFlatVectorIndex(lists=None))
    with pytest.raises(ValueError, match="Failed to create IVFFlat vector index: lists is required"):
        await index.create_ivfflat_vector_index(conn)
