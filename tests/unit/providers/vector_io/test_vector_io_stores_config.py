# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

import ast
import asyncio
import uuid
from functools import cache
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import asyncpg
import httpx2
import numpy as np
import pytest

import ogx.providers
from ogx.providers.utils.memory.openai_vector_store_mixin import OpenAIVectorStoreMixin
from ogx_api import (
    ChunkMetadata,
    EmbeddedChunk,
    InsertChunksRequest,
    InvalidParameterError,
    OpenAICreateVectorStoreRequestWithExtraBody,
    OpenAIEmbeddingData,
    OpenAIEmbeddingsRequestWithExtraBody,
    OpenAIEmbeddingsResponse,
    OpenAIEmbeddingUsage,
    OpenAISearchVectorStoreRequest,
    QueryChunksResponse,
    VectorStore,
)


def _make_mock_asyncpg_pool():
    """Create a mock asyncpg pool with acquire() as async context manager."""
    pool = MagicMock()
    mock_conn = MagicMock()
    mock_conn.execute = AsyncMock()
    mock_conn.executemany = AsyncMock()
    mock_conn.fetch = AsyncMock(return_value=[])
    mock_conn.fetchrow = AsyncMock(return_value=None)
    mock_conn.fetchval = AsyncMock(return_value=None)
    tx_acm = AsyncMock()
    tx_acm.__aenter__ = AsyncMock(return_value=None)
    tx_acm.__aexit__ = AsyncMock(return_value=False)
    mock_conn.transaction = MagicMock(return_value=tx_acm)

    acm = AsyncMock()
    acm.__aenter__ = AsyncMock(return_value=mock_conn)
    acm.__aexit__ = AsyncMock(return_value=False)
    pool.acquire = MagicMock(return_value=acm)
    pool.close = AsyncMock()

    return pool, mock_conn


# This test is a unit test for the inline VectorIO providers. This should only contain
# tests which are specific to this class. More general (API-level) tests should be placed in
# tests/integration/vector_io/
#
# How to run this test:
#
# pytest tests/unit/providers/vector_io/test_vector_io_stores_config.py \
# -v -s --tb=short --disable-warnings --asyncio-mode=auto


@pytest.fixture(autouse=True)
def mock_resume_file_batches(request):
    """Mock the resume functionality to prevent stale file batches from being processed during tests."""
    with patch(
        "ogx.providers.utils.memory.openai_vector_store_mixin.OpenAIVectorStoreMixin._resume_incomplete_batches",
        new_callable=AsyncMock,
    ):
        yield


async def test_embedding_config_from_metadata(vector_io_adapter):
    """Test that embedding configuration is correctly extracted from metadata."""

    # Set provider_id attribute for the adapter
    vector_io_adapter.__provider_id__ = "test_provider"

    # Test with embedding config in metadata
    params = OpenAICreateVectorStoreRequestWithExtraBody(
        name="test_store",
        metadata={
            "embedding_model": "test-embedding-model",
            "embedding_dimension": "512",
        },
        model_extra={},
    )

    result = await vector_io_adapter.openai_create_vector_store(params)

    # Verify the saved metadata contains the correct embedding config
    vector_store = vector_io_adapter.openai_vector_stores[result.id]
    assert vector_store["metadata"]["embedding_model"] == "test-embedding-model"
    assert vector_store["metadata"]["embedding_dimension"] == "512"


async def test_embedding_config_from_extra_body(vector_io_adapter):
    """Test that embedding configuration is correctly extracted from extra_body when metadata is empty."""

    # Set provider_id attribute for the adapter
    vector_io_adapter.__provider_id__ = "test_provider"

    # Test with embedding config in extra_body only (metadata has no embedding_model)
    params = OpenAICreateVectorStoreRequestWithExtraBody(
        name="test_store",
        metadata={},  # Empty metadata to ensure extra_body is used
        **{
            "embedding_model": "extra-body-model",
            "embedding_dimension": 1024,
        },
    )

    result = await vector_io_adapter.openai_create_vector_store(params)

    # Verify the saved metadata contains the correct embedding config
    vector_store = vector_io_adapter.openai_vector_stores[result.id]
    assert vector_store["metadata"]["embedding_model"] == "extra-body-model"
    assert vector_store["metadata"]["embedding_dimension"] == "1024"


async def test_embedding_config_consistency_check_passes(vector_io_adapter):
    """Test that consistent embedding config in both metadata and extra_body passes validation."""

    # Set provider_id attribute for the adapter
    vector_io_adapter.__provider_id__ = "test_provider"

    # Test with consistent embedding config in both metadata and extra_body
    params = OpenAICreateVectorStoreRequestWithExtraBody(
        name="test_store",
        metadata={
            "embedding_model": "consistent-model",
            "embedding_dimension": "768",
        },
        **{
            "embedding_model": "consistent-model",
            "embedding_dimension": 768,
        },
    )

    result = await vector_io_adapter.openai_create_vector_store(params)

    # Should not raise any error and use metadata config
    vector_store = vector_io_adapter.openai_vector_stores[result.id]
    assert vector_store["metadata"]["embedding_model"] == "consistent-model"
    assert vector_store["metadata"]["embedding_dimension"] == "768"


async def test_embedding_config_dimension_required(vector_io_adapter):
    """Test that embedding dimension is required when not provided."""

    # Set provider_id attribute for the adapter
    vector_io_adapter.__provider_id__ = "test_provider"

    # Test with only embedding model, no dimension (metadata empty to use extra_body)
    params = OpenAICreateVectorStoreRequestWithExtraBody(
        name="test_store",
        metadata={},  # Empty metadata to ensure extra_body is used
        **{
            "embedding_model": "model-without-dimension",
        },
    )

    # Should raise ValueError because embedding_dimension is not provided
    with pytest.raises(ValueError, match="Embedding dimension is required"):
        await vector_io_adapter.openai_create_vector_store(params)


async def test_embedding_config_required_model_missing(vector_io_adapter):
    """Test that missing embedding model raises error."""

    # Set provider_id attribute for the adapter
    vector_io_adapter.__provider_id__ = "test_provider"
    # Mock the default model lookup to return None (no default model available)
    vector_io_adapter._get_default_embedding_model_and_dimension = AsyncMock(return_value=None)

    # Test with no embedding model provided
    params = OpenAICreateVectorStoreRequestWithExtraBody(name="test_store", metadata={})

    with pytest.raises(ValueError, match="embedding_model is required"):
        await vector_io_adapter.openai_create_vector_store(params)


async def test_search_vector_store_ignores_rewrite_query(vector_io_adapter):
    """Test that the mixin ignores rewrite_query parameter since rewriting is done at router level."""

    # Create an OpenAI vector store for testing directly in the adapter's cache
    vector_store_id = "test_store_rewrite"
    openai_vector_store = {
        "id": vector_store_id,
        "name": "Test Store",
        "description": "A test OpenAI vector store",
        "vector_store_id": "test_db",
        "embedding_model": "test/embedding",
    }
    vector_io_adapter.openai_vector_stores[vector_store_id] = openai_vector_store

    # Mock query_chunks response from adapter
    mock_response = QueryChunksResponse(chunks=[], scores=[])

    async def mock_query_chunks(*args, **kwargs):
        return mock_response

    vector_io_adapter.query_chunks = mock_query_chunks

    # Test that rewrite_query=True doesn't cause an error (it's ignored at mixin level)
    # The mixin should process the search request without attempting to rewrite the query
    from ogx_api import OpenAISearchVectorStoreRequest

    request = OpenAISearchVectorStoreRequest(
        query="test query",
        max_num_results=5,
        rewrite_query=True,  # This should be ignored at mixin level
    )
    result = await vector_io_adapter.openai_search_vector_store(
        vector_store_id=vector_store_id,
        request=request,
    )

    # Search should succeed - the mixin ignores rewrite_query and just does the search
    assert result is not None
    assert result.search_query == ["test query"]  # Original query preserved


async def test_search_vector_store_propagates_backend_errors(vector_io_adapter):
    """Test that exceptions from the vector store backend propagate to the caller."""
    vector_store_id = "test_store_error"
    vector_io_adapter.openai_vector_stores[vector_store_id] = {
        "id": vector_store_id,
        "name": "Test Store",
        "description": "",
        "vector_store_id": "test_db",
        "embedding_model": "test/embedding",
    }

    async def mock_query_chunks(*args, **kwargs):
        raise KeyError("chunk_content")

    vector_io_adapter.query_chunks = mock_query_chunks

    from ogx_api import OpenAISearchVectorStoreRequest

    request = OpenAISearchVectorStoreRequest(query="test query", max_num_results=5)
    with pytest.raises(KeyError, match="chunk_content"):
        await vector_io_adapter.openai_search_vector_store(
            vector_store_id=vector_store_id,
            request=request,
        )


class _FixedQueryEmbeddingInference:
    """Embeds every search query as the same vector, so each chunk's stored embedding sets its vector rank."""

    async def openai_embeddings(self, request: OpenAIEmbeddingsRequestWithExtraBody) -> OpenAIEmbeddingsResponse:
        return OpenAIEmbeddingsResponse(
            data=[OpenAIEmbeddingData(embedding=[1.0, 0.0, 0.0], index=0)],
            model=request.model,
            usage=OpenAIEmbeddingUsage(prompt_tokens=1, total_tokens=1),
        )


# For the query "receipts": vector search ranks expense-report, parking, receipt-policy first,
# while keyword search only finds receipt-policy and then expense-report.
_HYBRID_SEARCH_CHUNKS = {
    "expense-report": ("Scan hotel and flight receipts and attach them to the expense report.", [0.9, 0.1, 0.0]),
    "parking": ("Parking permits for the north garage are renewed every January.", [0.7, 0.3, 0.0]),
    "receipt-policy": ("Keep receipts. Lost receipts delay receipts processing.", [0.5, 0.5, 0.0]),
    "cafeteria": ("The cafeteria serves vegetarian lunch on Mondays.", [0.3, 0.7, 0.0]),
    "holidays": ("Public holidays are listed on the intranet calendar.", [0.0, 1.0, 0.0]),
}


async def _create_hybrid_search_store(adapter) -> str:
    adapter.inference_api = _FixedQueryEmbeddingInference()
    vector_store_id = f"hybrid_search_{uuid.uuid4().hex}"
    await adapter.register_vector_store(
        VectorStore(
            identifier=vector_store_id,
            provider_id="test_provider",
            embedding_model="test_model",
            embedding_dimension=3,
        )
    )
    adapter.openai_vector_stores[vector_store_id] = {"id": vector_store_id, "name": "Hybrid Search Store"}
    chunks = [
        EmbeddedChunk(
            content=text,
            chunk_id=document_id,
            metadata={"document_id": document_id},
            chunk_metadata=ChunkMetadata(document_id=document_id, chunk_id=document_id),
            embedding=embedding,
            embedding_model="test_model",
            embedding_dimension=3,
        )
        for document_id, (text, embedding) in _HYBRID_SEARCH_CHUNKS.items()
    ]
    await adapter.insert_chunks(InsertChunksRequest(vector_store_id=vector_store_id, chunks=chunks))
    return vector_store_id


async def _search_document_ids(adapter, vector_store_id: str, **request_fields) -> list[str]:
    page = await adapter.openai_search_vector_store(
        vector_store_id=vector_store_id,
        request=OpenAISearchVectorStoreRequest(query="receipts", max_num_results=3, **request_fields),
    )
    return [item.file_id for item in page.data]


async def test_search_vector_store_hybrid_search_selects_hybrid_mode(sqlite_vec_adapter):
    """Test that hybrid_search switches a vector search to hybrid search and its weights decide the ranking."""
    vector_store_id = await _create_hybrid_search_store(sqlite_vec_adapter)

    async def search(**ranking_options) -> list[str]:
        return await _search_document_ids(sqlite_vec_adapter, vector_store_id, ranking_options=ranking_options)

    assert await search(ranker="auto") == ["expense-report", "parking", "receipt-policy"]
    assert await search(hybrid_search={"embedding_weight": 0.8, "text_weight": 0.2}) == [
        "expense-report",
        "receipt-policy",
        "parking",
    ]
    assert await search(hybrid_search={"embedding_weight": 0.2, "text_weight": 0.8}) == [
        "receipt-policy",
        "expense-report",
        "parking",
    ]
    assert await search(hybrid_search={"embedding_weight": 1, "text_weight": 0}) == [
        "expense-report",
        "parking",
        "receipt-policy",
    ]
    assert await search(hybrid_search={"embedding_weight": 0, "text_weight": 1}) == ["receipt-policy", "expense-report"]


async def test_search_vector_store_hybrid_search_score_threshold_uses_rrf_scores(sqlite_vec_adapter):
    """Test that score_threshold filters hybrid_search results by their fused RRF scores."""
    vector_store_id = await _create_hybrid_search_store(sqlite_vec_adapter)
    hybrid_search = {"embedding_weight": 0.5, "text_weight": 0.5}

    async def search(score_threshold: float) -> list[str]:
        return await _search_document_ids(
            sqlite_vec_adapter,
            vector_store_id,
            ranking_options={"hybrid_search": hybrid_search, "score_threshold": score_threshold},
        )

    assert await search(0.01) == ["expense-report", "receipt-policy"]
    assert await search(0.3) == []


async def test_search_vector_store_hybrid_search_without_hybrid_support(faiss_vec_adapter):
    """Test that a store whose provider cannot apply the weights rejects hybrid_search with a 400."""
    vector_store_id = await _create_hybrid_search_store(faiss_vec_adapter)
    ranking_options = {"hybrid_search": {"embedding_weight": 0.2, "text_weight": 0.8}}

    with pytest.raises(InvalidParameterError) as excinfo:
        await _search_document_ids(faiss_vec_adapter, vector_store_id, ranking_options=ranking_options)

    assert excinfo.value.status_code == httpx2.codes.BAD_REQUEST
    message = str(excinfo.value)
    assert "ranking_options.hybrid_search" in message
    assert vector_store_id in message
    assert "does not support weighted hybrid search" in message

    # An explicit hybrid search_mode still reaches the index and fails there, unchanged by this feature.
    with pytest.raises(NotImplementedError, match="Hybrid search is not supported"):
        await _search_document_ids(faiss_vec_adapter, vector_store_id, search_mode="hybrid")


async def test_search_vector_store_without_hybrid_search_option_is_unaffected(faiss_vec_adapter):
    """Test that a provider without hybrid support still serves searches that omit hybrid_search."""
    vector_store_id = await _create_hybrid_search_store(faiss_vec_adapter)

    assert await _search_document_ids(faiss_vec_adapter, vector_store_id) == [
        "expense-report",
        "parking",
        "receipt-policy",
    ]
    assert await _search_document_ids(
        faiss_vec_adapter, vector_store_id, ranking_options={"ranker": "auto", "score_threshold": 0.0}
    ) == [
        "expense-report",
        "parking",
        "receipt-policy",
    ]


# Every vector_io adapter, with whether its query_hybrid honours the weights hybrid_search sends
# (reranker_type="rrf" plus reranker_params["weights"]).
_ADAPTER_WEIGHTED_HYBRID_SEARCH_SUPPORT = [
    ("ogx.providers.inline.vector_io.faiss.faiss", "FaissVectorIOAdapter", False),
    ("ogx.providers.inline.vector_io.sqlite_vec.sqlite_vec", "SQLiteVecVectorIOAdapter", True),
    ("ogx.providers.remote.vector_io.chroma.chroma", "ChromaVectorIOAdapter", True),
    ("ogx.providers.remote.vector_io.elasticsearch.elasticsearch", "ElasticsearchVectorIOAdapter", False),
    ("ogx.providers.remote.vector_io.infinispan.infinispan", "InfinispanVectorIOAdapter", True),
    ("ogx.providers.remote.vector_io.milvus.milvus", "MilvusVectorIOAdapter", True),
    ("ogx.providers.remote.vector_io.neo4j.neo4j", "Neo4jVectorIOAdapter", True),
    ("ogx.providers.remote.vector_io.oci.oci26ai", "OCI26aiVectorIOAdapter", True),
    ("ogx.providers.remote.vector_io.pgvector.pgvector", "PGVectorVectorIOAdapter", True),
    ("ogx.providers.remote.vector_io.qdrant.qdrant", "QdrantVectorIOAdapter", False),
    ("ogx.providers.remote.vector_io.weaviate.weaviate", "WeaviateVectorIOAdapter", False),
]


def _class_def_base_names(class_def: ast.ClassDef) -> set[str]:
    """Names of a class's bases as written, covering both `Mixin` and `module.Mixin` spellings."""
    return {
        base.id if isinstance(base, ast.Name) else base.attr
        for base in class_def.bases
        if isinstance(base, ast.Name | ast.Attribute)
    }


@cache
def _openai_vector_store_adapters() -> dict[tuple[str, str], ast.ClassDef]:
    """Every OpenAIVectorStoreMixin subclass under ogx.providers, keyed by (module name, class name).

    The sources are parsed rather than imported so that every adapter is checked even where its
    optional client library is not installed, and so that the declaration is found however the
    formatter happens to wrap it.
    """
    package_root = Path(ogx.providers.__file__).parent
    adapters: dict[tuple[str, str], ast.ClassDef] = {}
    for path in sorted(package_root.rglob("*.py")):
        module_name = ".".join(["ogx", "providers", *path.relative_to(package_root).with_suffix("").parts])
        for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
            if isinstance(node, ast.ClassDef) and "OpenAIVectorStoreMixin" in _class_def_base_names(node):
                adapters[(module_name, node.name)] = node
    return adapters


def _class_attribute_literal(class_def: ast.ClassDef, attribute: str) -> object:
    """Value of a literal class-body assignment, or None when the class does not set the attribute."""
    for statement in class_def.body:
        if isinstance(statement, ast.Assign):
            targets = statement.targets
        elif isinstance(statement, ast.AnnAssign):
            targets = [statement.target]
        else:
            continue
        if statement.value is not None and any(
            isinstance(target, ast.Name) and target.id == attribute for target in targets
        ):
            return ast.literal_eval(statement.value)
    return None


@pytest.mark.parametrize(
    "module_name, class_name, expected",
    _ADAPTER_WEIGHTED_HYBRID_SEARCH_SUPPORT,
    ids=[class_name for _, class_name, _ in _ADAPTER_WEIGHTED_HYBRID_SEARCH_SUPPORT],
)
def test_adapter_supports_weighted_hybrid_search_flag(module_name, class_name, expected):
    """Test that each adapter advertises whether its hybrid search honours the hybrid_search weights."""
    class_def = _openai_vector_store_adapters()[(module_name, class_name)]

    # An adapter that does not set the flag inherits the mixin default, which is True.
    declared = _class_attribute_literal(class_def, "supports_weighted_hybrid_search")
    assert (True if declared is None else declared) is expected


def test_adapter_weighted_hybrid_search_support_list_covers_every_adapter():
    """Test that the list above names every adapter, so a new provider has to decide instead of defaulting to True."""
    assert set(_openai_vector_store_adapters()) == {
        (module_name, class_name) for module_name, class_name, _ in _ADAPTER_WEIGHTED_HYBRID_SEARCH_SUPPORT
    }


def test_mixin_default_allows_weighted_hybrid_search():
    """Test that the flag the adapters override defaults to True on the mixin itself."""
    assert OpenAIVectorStoreMixin.supports_weighted_hybrid_search is True


async def test_create_gin_index_executes_correct_sql():
    from ogx.providers.remote.vector_io.pgvector.config import PGVectorHNSWVectorIndex
    from ogx.providers.remote.vector_io.pgvector.pgvector import PGVectorIndex

    pool, mock_conn = _make_mock_asyncpg_pool()

    vector_store = VectorStore(
        identifier="test-vector-db",
        embedding_model="test-model",
        embedding_dimension=768,
        provider_id="pgvector",
    )

    index = PGVectorIndex(
        vector_store=vector_store,
        dimension=768,
        pool_factory=AsyncMock(return_value=pool),
        distance_metric="COSINE",
        vector_index=PGVectorHNSWVectorIndex(m=16, ef_construction=64),
    )
    index.table_name = "vs_test_table"
    index._quoted_table = '"vs_test_table"'

    await index.create_gin_index(mock_conn)

    mock_conn.execute.assert_called_once()
    executed_sql = mock_conn.execute.call_args[0][0]
    assert "CREATE INDEX IF NOT EXISTS" in executed_sql
    assert "vs_test_table_content_gin_idx" in executed_sql
    assert "vs_test_table" in executed_sql
    assert "USING GIN(tokenized_content)" in executed_sql


async def test_create_gin_index_raises_runtime_error_on_db_error():
    from ogx.providers.remote.vector_io.pgvector.config import PGVectorHNSWVectorIndex
    from ogx.providers.remote.vector_io.pgvector.pgvector import PGVectorIndex

    pool, mock_conn = _make_mock_asyncpg_pool()
    mock_conn.execute = AsyncMock(side_effect=asyncpg.PostgresError("mock database error"))

    vector_store = VectorStore(
        identifier="test-vector-db",
        embedding_model="test-model",
        embedding_dimension=768,
        provider_id="pgvector",
    )

    index = PGVectorIndex(
        vector_store=vector_store,
        dimension=768,
        pool_factory=AsyncMock(return_value=pool),
        distance_metric="COSINE",
        vector_index=PGVectorHNSWVectorIndex(m=16, ef_construction=64),
    )
    index.table_name = "vs_test_table"
    index._quoted_table = '"vs_test_table"'

    with pytest.raises(RuntimeError, match="Failed to create GIN index"):
        await index.create_gin_index(mock_conn)


async def test_gin_index_creation_in_initialize_call():
    from ogx.providers.remote.vector_io.pgvector.config import PGVectorHNSWVectorIndex
    from ogx.providers.remote.vector_io.pgvector.pgvector import PGVectorIndex

    pool, mock_conn = _make_mock_asyncpg_pool()

    vector_store = VectorStore(
        identifier="test-vector-db",
        embedding_model="test-model",
        embedding_dimension=768,
        provider_id="pgvector",
    )

    index = PGVectorIndex(
        vector_store=vector_store,
        dimension=768,
        pool_factory=AsyncMock(return_value=pool),
        distance_metric="COSINE",
        vector_index=PGVectorHNSWVectorIndex(m=16, ef_construction=64),
    )

    with patch.object(index, "create_gin_index", new_callable=AsyncMock) as mock_gin:
        await index.initialize()
        mock_gin.assert_called_once()


async def test_set_ef_search_called_before_select_in_query_vector(mock_asyncpg_pool, embedding_dimension):
    from ogx.providers.remote.vector_io.pgvector.config import PGVectorHNSWVectorIndex
    from ogx.providers.remote.vector_io.pgvector.pgvector import PGVectorIndex

    pool, mock_conn = mock_asyncpg_pool
    mock_conn.fetch = AsyncMock(return_value=[])

    index = PGVectorIndex(
        vector_store=VectorStore(
            identifier="test-vector-db",
            embedding_model="test-model",
            embedding_dimension=embedding_dimension,
            provider_id="pgvector",
        ),
        dimension=embedding_dimension,
        pool_factory=AsyncMock(return_value=pool),
        distance_metric="COSINE",
        vector_index=PGVectorHNSWVectorIndex(m=16, ef_construction=64, ef_search=50),
    )
    index.table_name = "test_table"
    index._quoted_table = '"test_table"'

    embedding = np.random.rand(embedding_dimension).astype(np.float32)
    await index.query_vector(embedding, k=5, score_threshold=0.5)

    execute_calls = mock_conn.execute.call_args_list
    fetch_calls = mock_conn.fetch.call_args_list

    assert len(execute_calls) == 1, f"Expected 1 execute call (SET), got {len(execute_calls)}"
    assert len(fetch_calls) == 1, f"Expected 1 fetch call (SELECT), got {len(fetch_calls)}"
    mock_conn.transaction.assert_called_once()

    set_call_args = execute_calls[0].args
    select_call_sql = str(fetch_calls[0])
    assert set_call_args[0] == "SELECT set_config('hnsw.ef_search', $1, true)", (
        f"First call should set hnsw.ef_search, got: {set_call_args[0]}"
    )
    assert set_call_args[1] == str(index.vector_index.ef_search), (
        f"Expected ef_search value {index.vector_index.ef_search}, got: {set_call_args[1]}"
    )
    assert "SELECT document" in select_call_sql, f"Second call should be SELECT, got: {select_call_sql}"


async def test_apply_default_ef_search_for_query_vector(mock_asyncpg_pool, embedding_dimension):
    from ogx.providers.remote.vector_io.pgvector.config import PGVectorHNSWVectorIndex
    from ogx.providers.remote.vector_io.pgvector.pgvector import PGVectorIndex

    pool, mock_conn = mock_asyncpg_pool
    mock_conn.fetch = AsyncMock(return_value=[])

    index = PGVectorIndex(
        vector_store=VectorStore(
            identifier="test-vector-db",
            embedding_model="test-model",
            embedding_dimension=embedding_dimension,
            provider_id="pgvector",
        ),
        dimension=embedding_dimension,
        pool_factory=AsyncMock(return_value=pool),
        distance_metric="COSINE",
        vector_index=PGVectorHNSWVectorIndex(m=16, ef_construction=64),
    )
    index.table_name = "test_table"
    index._quoted_table = '"test_table"'

    embedding = np.random.rand(embedding_dimension).astype(np.float32)
    await index.query_vector(embedding, k=5, score_threshold=0.5)

    execute_calls = mock_conn.execute.call_args_list
    set_call_args = execute_calls[0].args
    assert set_call_args[0] == "SELECT set_config('hnsw.ef_search', $1, true)", (
        f"Expected set_config call for hnsw.ef_search, got: {set_call_args[0]}"
    )
    assert set_call_args[1] == str(PGVectorHNSWVectorIndex().ef_search), (
        f"Expected default ef_search value {PGVectorHNSWVectorIndex().ef_search}, got: {set_call_args[1]}"
    )
    mock_conn.transaction.assert_called_once()


async def test_add_chunks_does_not_run_analyze_on_write():
    from ogx.providers.remote.vector_io.pgvector.config import PGVectorHNSWVectorIndex
    from ogx.providers.remote.vector_io.pgvector.pgvector import PGVectorIndex

    pool, mock_conn = _make_mock_asyncpg_pool()

    index = PGVectorIndex(
        vector_store=VectorStore(
            identifier="test-vector-db",
            embedding_model="test-model",
            embedding_dimension=2,
            provider_id="pgvector",
        ),
        dimension=2,
        pool_factory=AsyncMock(return_value=pool),
        distance_metric="COSINE",
        vector_index=PGVectorHNSWVectorIndex(m=16, ef_construction=64, ef_search=40),
    )
    index.table_name = "test_table"
    index._quoted_table = '"test_table"'

    await index.add_chunks(
        [
            EmbeddedChunk(
                content="hello world",
                chunk_id="chunk-1",
                chunk_metadata={},
                embedding=[0.1, 0.2],
                embedding_model="test-model",
                embedding_dimension=2,
            )
        ]
    )

    mock_conn.executemany.assert_called_once()
    mock_conn.execute.assert_not_called()


def _make_pgvector_adapter():
    """Create a PGVectorVectorIOAdapter with mock dependencies for pool tests."""
    from ogx.core.storage.datatypes import KVStoreReference
    from ogx.providers.remote.vector_io.pgvector.config import PGVectorHNSWVectorIndex, PGVectorVectorIOConfig
    from ogx.providers.remote.vector_io.pgvector.pgvector import PGVectorVectorIOAdapter

    config = PGVectorVectorIOConfig(
        host="localhost",
        port=5432,
        db="test_db",
        user="test_user",
        password="test_password",
        distance_metric="COSINE",
        vector_index=PGVectorHNSWVectorIndex(m=16, ef_construction=64),
        persistence=KVStoreReference(backend="kv_default", namespace="vector_io::pgvector_test"),
    )
    mock_inference = AsyncMock()
    return PGVectorVectorIOAdapter(config, mock_inference, None)


def _mock_asyncpg_connect():
    """Return a patch context manager that mocks asyncpg.connect for _ensure_pool's standalone connection."""
    mock_conn = AsyncMock()
    mock_conn.execute = AsyncMock()
    mock_conn.close = AsyncMock()
    return patch(
        "ogx.providers.remote.vector_io.pgvector.pgvector.asyncpg.connect",
        new_callable=AsyncMock,
        return_value=mock_conn,
    )


async def test_ensure_pool_concurrent_calls_create_single_pool():
    """Test that concurrent _ensure_pool() calls create only one pool."""
    adapter = _make_pgvector_adapter()
    pool, mock_conn = _make_mock_asyncpg_pool()
    call_count = 0

    async def mock_create_pool(**kwargs):
        nonlocal call_count
        call_count += 1
        return pool

    with _mock_asyncpg_connect():
        with patch(
            "ogx.providers.remote.vector_io.pgvector.pgvector.asyncpg.create_pool",
            side_effect=mock_create_pool,
        ):
            with patch(
                "ogx.providers.remote.vector_io.pgvector.pgvector.check_extension_version",
                new_callable=AsyncMock,
                return_value="0.5.1",
            ):
                results = await asyncio.gather(
                    adapter._ensure_pool(),
                    adapter._ensure_pool(),
                    adapter._ensure_pool(),
                )

    assert call_count == 1, f"Expected 1 pool creation, got {call_count}"
    assert all(r is pool for r in results)


async def test_ensure_pool_closes_pool_on_init_failure():
    """Test that pool is closed if one-time initialization fails."""
    adapter = _make_pgvector_adapter()
    pool, mock_conn = _make_mock_asyncpg_pool()

    mock_standalone = AsyncMock()
    mock_standalone.execute = AsyncMock(side_effect=asyncpg.PostgresError("init failure"))
    mock_standalone.close = AsyncMock()

    with patch(
        "ogx.providers.remote.vector_io.pgvector.pgvector.asyncpg.connect",
        new_callable=AsyncMock,
        return_value=mock_standalone,
    ):
        with patch(
            "ogx.providers.remote.vector_io.pgvector.pgvector.check_extension_version",
            new_callable=AsyncMock,
            return_value=None,
        ):
            with patch(
                "ogx.providers.remote.vector_io.pgvector.pgvector.create_vector_extension",
                new_callable=AsyncMock,
            ):
                with pytest.raises(asyncpg.PostgresError, match="init failure"):
                    await adapter._ensure_pool()

    assert adapter.pool is None
    assert adapter._pool_initialized is False


async def test_ensure_pool_recreates_on_stale_event_loop():
    """Test that stale pool is closed and recreated when health check fails."""
    adapter = _make_pgvector_adapter()
    stale_pool, stale_conn = _make_mock_asyncpg_pool()
    stale_conn.fetchval = AsyncMock(side_effect=RuntimeError("wrong event loop"))

    new_pool, new_conn = _make_mock_asyncpg_pool()

    adapter.pool = stale_pool
    adapter._pool_initialized = True

    with _mock_asyncpg_connect():
        with patch(
            "ogx.providers.remote.vector_io.pgvector.pgvector.asyncpg.create_pool",
            new_callable=AsyncMock,
            return_value=new_pool,
        ):
            with patch(
                "ogx.providers.remote.vector_io.pgvector.pgvector.check_extension_version",
                new_callable=AsyncMock,
                return_value="0.5.1",
            ):
                result = await adapter._ensure_pool()

    assert result is new_pool
    stale_pool.close.assert_awaited_once()
    assert adapter.pool is new_pool


async def test_adapter_initialize_cleans_up_pool_on_index_failure():
    """Test that adapter.initialize() closes pool if PGVectorIndex.initialize() fails."""
    adapter = _make_pgvector_adapter()
    pool, mock_conn = _make_mock_asyncpg_pool()

    with _mock_asyncpg_connect():
        with patch(
            "ogx.providers.remote.vector_io.pgvector.pgvector.kvstore_impl", new_callable=AsyncMock
        ) as mock_kvstore_impl:
            mock_kvstore = AsyncMock()
            mock_kvstore.values_in_range = AsyncMock(
                return_value=['{"identifier":"vs1","embedding_model":"m","embedding_dimension":768,"provider_id":"p"}']
            )
            mock_kvstore_impl.return_value = mock_kvstore

            with patch(
                "ogx.providers.remote.vector_io.pgvector.pgvector.asyncpg.create_pool",
                new_callable=AsyncMock,
                return_value=pool,
            ):
                with patch(
                    "ogx.providers.remote.vector_io.pgvector.pgvector.check_extension_version",
                    new_callable=AsyncMock,
                    return_value="0.5.1",
                ):
                    with patch.object(adapter, "initialize_openai_vector_stores", new_callable=AsyncMock):
                        with patch(
                            "ogx.providers.remote.vector_io.pgvector.pgvector.PGVectorIndex.initialize",
                            new_callable=AsyncMock,
                            side_effect=RuntimeError("index init failed"),
                        ):
                            with pytest.raises(RuntimeError, match="index init failed"):
                                await adapter.initialize()

    pool.close.assert_awaited_once()
