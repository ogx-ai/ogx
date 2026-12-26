# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

import heapq
import os
from typing import Any

from numpy.typing import NDArray
from pymilvus import (
    AnnSearchRequest,
    AsyncMilvusClient,
    DataType,
    Function,
    FunctionType,
    RRFRanker,
    WeightedRanker,
)

from ogx.core.storage.kvstore import kvstore_impl
from ogx.core.storage.sqlstore import authorized_sqlstore
from ogx.log import get_logger
from ogx.providers.inline.vector_io.milvus import MilvusVectorIOConfig as InlineMilvusVectorIOConfig
from ogx.providers.utils.memory.openai_vector_store_mixin import OpenAIVectorStoreMixin
from ogx.providers.utils.memory.vector_store import (
    RERANKER_TYPE_WEIGHTED,
    ChunkForDeletion,
    EmbeddingIndex,
    VectorStoreWithIndex,
)
from ogx.providers.utils.vector_io.vector_utils import (
    WeightedInMemoryAggregator,
    load_embedded_chunk_with_backward_compat,
    sanitize_collection_name,
)
from ogx_api import (
    ComparisonFilter,
    CompoundFilter,
    DeleteChunksRequest,
    EmbeddedChunk,
    FileProcessors,
    Files,
    Filter,
    Inference,
    InsertChunksRequest,
    ProviderSpec,
    QueryChunksRequest,
    QueryChunksResponse,
    VectorIO,
    VectorStore,
    VectorStoreNotFoundError,
    VectorStoresProtocolPrivate,
)
from ogx_api.internal.kvstore import KVStore

from .config import MilvusVectorIOConfig as RemoteMilvusVectorIOConfig

logger = get_logger(name=__name__, category="vector_io::milvus")


def _fmt(v: Any) -> str:
    """Format a scalar filter value as a Milvus expression literal.

    Strings are quoted with backslash escaping so a value cannot break out of
    its literal and inject expression syntax.
    """
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int | float):
        return str(v)
    if isinstance(v, str):
        escaped = v.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    raise ValueError(f"Failed to format filter value: unsupported type {type(v).__name__}")


_MILVUS_OPS: dict[str, str] = {
    "gt": ">",
    "gte": ">=",
    "lt": "<",
    "lte": "<=",
}

VERSION = "v3"
VECTOR_DBS_PREFIX = f"vector_stores:milvus:{VERSION}::"
VECTOR_INDEX_PREFIX = f"vector_index:milvus:{VERSION}::"
OPENAI_VECTOR_STORES_PREFIX = f"openai_vector_stores:milvus:{VERSION}::"
OPENAI_VECTOR_STORES_FILES_PREFIX = f"openai_vector_stores_files:milvus:{VERSION}::"
OPENAI_VECTOR_STORES_FILES_CONTENTS_PREFIX = f"openai_vector_stores_files_contents:milvus:{VERSION}::"


def _like_literal(text: str) -> str:
    """Escape text for use inside a double-quoted Milvus string literal."""
    return text.replace("\\", "\\\\").replace('"', '\\"')


class MilvusIndex(EmbeddingIndex):
    """Embedding index backed by a Milvus collection."""

    def __init__(
        self,
        client: AsyncMilvusClient,
        vector_store: VectorStore,
        consistency_level: str = "Strong",
        kvstore: KVStore | None = None,
        use_native_hybrid: bool = False,
    ):
        self.client = client
        self.collection_name = sanitize_collection_name(vector_store.identifier)
        self.consistency_level = consistency_level
        self.kvstore = kvstore
        self.use_native_hybrid = use_native_hybrid
        self.dimension = vector_store.embedding_dimension

    async def initialize(self):
        if await self.client.has_collection(self.collection_name):
            return

        # Create schema for vector search
        schema = self.client.create_schema()
        schema.add_field(field_name="chunk_id", datatype=DataType.VARCHAR, is_primary=True, max_length=100)
        schema.add_field(
            field_name="content",
            datatype=DataType.VARCHAR,
            max_length=65535,
            enable_analyzer=True,
        )
        schema.add_field(field_name="vector", datatype=DataType.FLOAT_VECTOR, dim=self.dimension)
        schema.add_field(field_name="chunk_content", datatype=DataType.JSON)
        schema.add_field(field_name="sparse", datatype=DataType.SPARSE_FLOAT_VECTOR)

        # Create indexes
        index_params = self.client.prepare_index_params()
        index_params.add_index(field_name="vector", index_type="FLAT", metric_type="COSINE")
        index_params.add_index(field_name="sparse", index_type="SPARSE_INVERTED_INDEX", metric_type="BM25")

        # Add BM25 function for full-text search
        bm25_function = Function(
            name="text_bm25_emb",
            input_field_names=["content"],
            output_field_names=["sparse"],
            function_type=FunctionType.BM25,
        )
        schema.add_function(bm25_function)

        logger.info("Creating Milvus collection", collection_name=self.collection_name)
        await self.client.create_collection(
            self.collection_name,
            schema=schema,
            index_params=index_params,
            consistency_level=self.consistency_level,
        )

    async def delete(self):
        await self.client.drop_collection(collection_name=self.collection_name)

    async def add_chunks(self, chunks: list[EmbeddedChunk]):
        if not chunks:
            return

        data = []
        for chunk in chunks:
            data.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "content": chunk.content,
                    "vector": chunk.embedding,  # Already a list[float]
                    "chunk_content": chunk.model_dump(),
                    # sparse field will be handled by BM25 function automatically
                }
            )
        try:
            await self.client.upsert(self.collection_name, data=data)
        except Exception as e:
            logger.error(
                "Failed to upsert chunks into Milvus collection", collection_name=self.collection_name, error=str(e)
            )
            raise e

    def _translate_filters(self, filters: Filter | None) -> str | None:
        """Translate OpenAI-compatible filters to Milvus expression format.

        Args:
            filters: The filter to translate (ComparisonFilter or CompoundFilter)

        Returns:
            A Milvus expression string or None if no filters
        """
        if filters is None:
            return None

        return self._translate_single_filter(filters)

    def _translate_single_filter(self, filter_obj: Filter) -> str:
        """Translate a single filter to Milvus expression."""
        if isinstance(filter_obj, ComparisonFilter):
            return self._translate_comparison_filter(filter_obj)
        elif isinstance(filter_obj, CompoundFilter):
            return self._translate_compound_filter(filter_obj)
        else:
            raise ValueError(f"Unknown filter type: {type(filter_obj)}")

    def _translate_comparison_filter(self, filter_obj: ComparisonFilter) -> str:
        """Translate a comparison filter to Milvus expression.

        Milvus uses JSONPath-like expressions to access metadata fields.
        The metadata is stored in the chunk_content JSON field.
        """
        key, value, op_type = filter_obj.key, filter_obj.value, filter_obj.type
        json_path = f"chunk_content['metadata']['{key}']"

        if op_type in ("eq", "ne"):
            sym = "==" if op_type == "eq" else "!="
            return f"{json_path} {sym} {_fmt(value)}"
        elif op_type in _MILVUS_OPS:
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise ValueError(
                    f"Failed to translate '{op_type}' filter: numeric value required, got {type(value).__name__}"
                )
            return f"{json_path} {_MILVUS_OPS[op_type]} {value}"
        elif op_type in ("in", "nin"):
            if not isinstance(value, list):
                raise ValueError(f"'{op_type}' filter requires a list value, got {type(value)}")
            formatted = [_fmt(v) for v in value]
            kw = "not in" if op_type == "nin" else "in"
            return f"{json_path} {kw} [{', '.join(formatted)}]"
        else:
            raise ValueError(f"Unsupported comparison operator: {op_type}")

    def _translate_compound_filter(self, filter_obj: CompoundFilter) -> str:
        """Translate a compound filter (and/or) to Milvus expression."""
        if not filter_obj.filters:
            return ""

        clauses = []
        for sub_filter in filter_obj.filters:
            clause = self._translate_single_filter(sub_filter)
            if clause:
                clauses.append(f"({clause})")

        if not clauses:
            return ""

        operator = " and " if filter_obj.type == "and" else " or "
        return operator.join(clauses)

    async def query_vector(
        self, embedding: NDArray, k: int, score_threshold: float, filters: Any = None
    ) -> QueryChunksResponse:
        # Translate filters to Milvus expression format
        filter_expr = self._translate_filters(filters) if filters else None

        search_kwargs = {
            "collection_name": self.collection_name,
            "data": [embedding],
            "anns_field": "vector",
            "limit": k,
            "output_fields": ["chunk_content"],
        }

        # Only apply radius threshold if score_threshold is meaningful
        # For cosine similarity, distance ranges from 0 (identical) to 2 (opposite)
        if score_threshold > 0:
            search_kwargs["search_params"] = {"params": {"radius": score_threshold}}

        if filter_expr:
            search_kwargs["filter"] = filter_expr

        search_res = await self.client.search(**search_kwargs)
        chunks = [load_embedded_chunk_with_backward_compat(res["entity"]["chunk_content"]) for res in search_res[0]]
        scores = [res["distance"] for res in search_res[0]]
        return QueryChunksResponse(chunks=chunks, scores=scores)

    async def query_keyword(
        self, query_string: str, k: int, score_threshold: float, filters: Filter | None = None
    ) -> QueryChunksResponse:
        """
        Perform BM25-based keyword search using Milvus's built-in full-text search.
        """
        # Translate filters to Milvus expression format. Done before the try so an
        # untranslatable filter raises instead of being dropped by the fallback.
        filter_expr = self._translate_filters(filters) if filters else None

        try:
            search_kwargs = {
                "collection_name": self.collection_name,
                "data": [query_string],  # Raw text query
                "anns_field": "sparse",  # Use sparse field for BM25
                "output_fields": ["chunk_content"],  # Output the chunk content
                "limit": k,
                "search_params": {
                    "params": {
                        "drop_ratio_search": 0.2,  # Ignore low-importance terms
                    }
                },
            }

            if filter_expr:
                search_kwargs["filter"] = filter_expr

            # Use Milvus's built-in BM25 search
            search_res = await self.client.search(**search_kwargs)

            chunks = []
            scores = []
            for res in search_res[0]:
                chunk = load_embedded_chunk_with_backward_compat(res["entity"]["chunk_content"])
                chunks.append(chunk)
                scores.append(res["distance"])  # BM25 score from Milvus

            # Filter by score threshold
            filtered_chunks = [chunk for chunk, score in zip(chunks, scores, strict=False) if score >= score_threshold]
            filtered_scores = [score for score in scores if score >= score_threshold]

            return QueryChunksResponse(chunks=filtered_chunks, scores=filtered_scores)

        except Exception as e:
            logger.error("Error performing BM25 search", error=str(e))
            # Fallback to simple text search
            return await self._fallback_keyword_search(query_string, k, score_threshold, filter_expr)

    async def _fallback_keyword_search(
        self, query_string: str, k: int, score_threshold: float, filter_expr: str | None = None
    ) -> QueryChunksResponse:
        """
        Fallback to simple text search when BM25 search is not available.
        """
        # Simple text search using content field, still restricted by the caller's filters.
        # Milvus only accepts a string literal after LIKE (a template placeholder is a parse
        # error there, and one inside quotes is never substituted), so the query is written
        # into the literal with backslashes and double quotes escaped.
        text_filter = f'content like "%{_like_literal(query_string)}%"'
        search_res = await self.client.query(
            collection_name=self.collection_name,
            filter=f"({filter_expr}) and {text_filter}" if filter_expr else text_filter,
            output_fields=["*"],
            limit=k,
        )
        chunks = [load_embedded_chunk_with_backward_compat(res["chunk_content"]) for res in search_res]
        scores = [1.0] * len(chunks)  # Simple binary score for text search
        return QueryChunksResponse(chunks=chunks, scores=scores)

    async def query_hybrid(
        self,
        embedding: NDArray,
        query_string: str,
        k: int,
        score_threshold: float,
        reranker_type: str,
        reranker_params: dict[str, Any] | None = None,
        filters: Filter | None = None,
    ) -> QueryChunksResponse:
        weighted_rrf = reranker_type != RERANKER_TYPE_WEIGHTED and bool((reranker_params or {}).get("weights"))
        if self.use_native_hybrid and not weighted_rrf:
            return await self._query_hybrid_native(
                embedding, query_string, k, score_threshold, reranker_type, reranker_params, filters
            )
        return await self._query_hybrid_in_memory(
            embedding, query_string, k, score_threshold, reranker_type, reranker_params, filters
        )

    async def _query_hybrid_native(
        self,
        embedding: NDArray,
        query_string: str,
        k: int,
        score_threshold: float,
        reranker_type: str,
        reranker_params: dict[str, Any] | None = None,
        filters: Filter | None = None,
    ) -> QueryChunksResponse:
        """
        Hybrid search using Milvus's native hybrid search capabilities.

        Uses Milvus's hybrid_search method which combines vector search and
        BM25 search server-side with configurable reranking strategies.
        """
        search_requests = []

        search_requests.append(
            AnnSearchRequest(data=[embedding.tolist()], anns_field="vector", param={"nprobe": 10}, limit=k)
        )

        search_requests.append(
            AnnSearchRequest(data=[query_string], anns_field="sparse", param={"drop_ratio_search": 0.2}, limit=k)
        )

        if reranker_type == RERANKER_TYPE_WEIGHTED:
            alpha = (reranker_params or {}).get("alpha", 0.5)
            weights = (reranker_params or {}).get("weights")
            if isinstance(weights, dict):
                vector_weight = float(weights.get("vector", 0.0))
                keyword_weight = float(weights.get("keyword", 0.0))
            else:
                vector_weight = alpha
                keyword_weight = 1 - alpha
            rerank = WeightedRanker(vector_weight, keyword_weight)
        else:
            impact_factor = (reranker_params or {}).get("impact_factor", 60.0)
            rerank = RRFRanker(impact_factor)

        filter_expr = self._translate_filters(filters) if filters else None

        search_kwargs = {
            "collection_name": self.collection_name,
            "reqs": search_requests,
            "ranker": rerank,
            "limit": k,
            "output_fields": ["chunk_content"],
        }

        if filter_expr:
            search_kwargs["filter"] = filter_expr

        search_res = await self.client.hybrid_search(**search_kwargs)

        chunks = []
        scores = []
        for res in search_res[0]:
            chunk = load_embedded_chunk_with_backward_compat(res["entity"]["chunk_content"])
            chunks.append(chunk)
            scores.append(res["distance"])

        return QueryChunksResponse(chunks=chunks, scores=scores)

    async def _query_hybrid_in_memory(
        self,
        embedding: NDArray,
        query_string: str,
        k: int,
        score_threshold: float,
        reranker_type: str,
        reranker_params: dict[str, Any] | None = None,
        filters: Filter | None = None,
    ) -> QueryChunksResponse:
        """
        Hybrid search combining vector similarity and keyword search using in-memory aggregation.

        Calls the standalone query_vector() and query_keyword() methods and combines
        results using WeightedInMemoryAggregator, consistent with pgvector, sqlite_vec,
        chroma, and oci providers.
        """
        if reranker_params is None:
            reranker_params = {}

        vector_response = await self.query_vector(embedding, k, score_threshold, filters)
        keyword_response = await self.query_keyword(query_string, k, score_threshold, filters)

        vector_scores = {
            chunk.chunk_id: score for chunk, score in zip(vector_response.chunks, vector_response.scores, strict=False)
        }
        keyword_scores = {
            chunk.chunk_id: score
            for chunk, score in zip(keyword_response.chunks, keyword_response.scores, strict=False)
        }

        combined_scores = WeightedInMemoryAggregator.combine_search_results(
            vector_scores, keyword_scores, reranker_type, reranker_params
        )

        top_k_items = heapq.nlargest(k, combined_scores.items(), key=lambda x: x[1])
        filtered_items = [(doc_id, score) for doc_id, score in top_k_items if score >= score_threshold]

        chunk_map = {c.chunk_id: c for c in vector_response.chunks + keyword_response.chunks}

        chunks = []
        scores = []
        for doc_id, score in filtered_items:
            if doc_id in chunk_map:
                chunks.append(chunk_map[doc_id])
                scores.append(score)

        return QueryChunksResponse(chunks=chunks, scores=scores)

    async def delete_chunks(self, chunks_for_deletion: list[ChunkForDeletion]) -> None:
        """Remove a chunk from the Milvus collection."""
        chunk_ids = [c.chunk_id for c in chunks_for_deletion]
        try:
            # Use IN clause with square brackets and single quotes for VARCHAR field
            chunk_ids_str = ", ".join(f"'{chunk_id}'" for chunk_id in chunk_ids)
            await self.client.delete(collection_name=self.collection_name, filter=f"chunk_id in [{chunk_ids_str}]")
        except Exception as e:
            logger.error(
                "Error deleting chunks from Milvus collection", collection_name=self.collection_name, error=str(e)
            )
            raise


class MilvusVectorIOAdapter(OpenAIVectorStoreMixin, VectorIO, VectorStoresProtocolPrivate):
    """Vector I/O adapter for remote Milvus instances."""

    # automatically set by the resolver when instantiating the provider
    __provider_id__: str
    __provider_spec__: ProviderSpec

    def __init__(
        self,
        config: RemoteMilvusVectorIOConfig | InlineMilvusVectorIOConfig,
        inference_api: Inference,
        files_api: Files | None,
        file_processor_api: FileProcessors | None = None,
        policy: list | None = None,
    ) -> None:
        super().__init__(
            inference_api=inference_api, files_api=files_api, kvstore=None, file_processor_api=file_processor_api
        )
        self.config = config
        self.cache: dict[str, VectorStoreWithIndex] = {}
        self.client: AsyncMilvusClient | None = None
        self.vector_store_table = None
        self.metadata_collection_name = "openai_vector_stores_metadata"
        self._policy = policy or []

    def _client(self) -> AsyncMilvusClient:
        client = self.client
        if client is None:
            raise RuntimeError("Milvus client not initialized. Call initialize() before using vector stores.")
        return client

    async def initialize(self) -> None:
        self.kvstore = await kvstore_impl(self.config.persistence)

        if self.config.metadata_store:
            self.metadata_store = await authorized_sqlstore(self.config.metadata_store, self._policy)

        if isinstance(self.config, RemoteMilvusVectorIOConfig):
            logger.info("Connecting to Milvus server at", uri=self.config.uri)
            self.client = AsyncMilvusClient(
                **self.config.model_dump(exclude_none=True, exclude={"persistence", "metadata_store"})
            )
        else:
            logger.info("Connecting to Milvus Lite at", db_path=self.config.db_path)
            uri = os.path.expanduser(self.config.db_path)
            self.client = AsyncMilvusClient(uri=uri)

        start_key = VECTOR_DBS_PREFIX
        end_key = f"{VECTOR_DBS_PREFIX}\xff"
        stored_vector_stores = await self.kvstore.values_in_range(start_key, end_key)

        use_native_hybrid = isinstance(self.config, RemoteMilvusVectorIOConfig)
        for vector_store_data in stored_vector_stores:
            vector_store = VectorStore.model_validate_json(vector_store_data)
            milvus_index = MilvusIndex(
                client=self.client,
                vector_store=vector_store,
                consistency_level=self.config.consistency_level,
                kvstore=self.kvstore,
                use_native_hybrid=use_native_hybrid,
            )
            await milvus_index.initialize()
            index = VectorStoreWithIndex(
                vector_store,
                index=milvus_index,
                inference_api=self.inference_api,
            )
            self.cache[vector_store.identifier] = index
        await self.initialize_openai_vector_stores()

    async def shutdown(self) -> None:
        await self._client().close()
        # Clean up mixin resources (file batch tasks)
        await super().shutdown()

    async def register_vector_store(self, vector_store: VectorStore) -> None:
        if self.kvstore is None:
            raise RuntimeError("KVStore not initialized. Call initialize() before registering vector stores.")
        key = f"{VECTOR_DBS_PREFIX}{vector_store.identifier}"
        await self.kvstore.set(key=key, value=vector_store.model_dump_json())

        use_native_hybrid = isinstance(self.config, RemoteMilvusVectorIOConfig)
        if isinstance(self.config, RemoteMilvusVectorIOConfig):
            consistency_level = self.config.consistency_level
        else:
            consistency_level = "Strong"
        milvus_index = MilvusIndex(
            self._client(),
            vector_store,
            consistency_level=consistency_level,
            use_native_hybrid=use_native_hybrid,
        )
        await milvus_index.initialize()
        index = VectorStoreWithIndex(
            vector_store=vector_store,
            index=milvus_index,
            inference_api=self.inference_api,
        )

        self.cache[vector_store.identifier] = index

    async def _get_and_cache_vector_store_index(self, vector_store_id: str) -> VectorStoreWithIndex | None:
        if vector_store_id in self.cache:
            return self.cache[vector_store_id]

        # Try to load from kvstore
        if self.kvstore is None:
            raise RuntimeError("KVStore not initialized. Call initialize() before using vector stores.")

        key = f"{VECTOR_DBS_PREFIX}{vector_store_id}"
        vector_store_data = await self.kvstore.get(key)
        if not vector_store_data:
            raise VectorStoreNotFoundError(vector_store_id)

        vector_store = VectorStore.model_validate_json(vector_store_data)
        use_native_hybrid = isinstance(self.config, RemoteMilvusVectorIOConfig)
        milvus_index = MilvusIndex(
            client=self._client(),
            vector_store=vector_store,
            kvstore=self.kvstore,
            use_native_hybrid=use_native_hybrid,
        )
        await milvus_index.initialize()
        index = VectorStoreWithIndex(
            vector_store=vector_store,
            index=milvus_index,
            inference_api=self.inference_api,
        )
        self.cache[vector_store_id] = index
        return index

    async def unregister_vector_store(self, vector_store_id: str) -> None:
        if vector_store_id in self.cache:
            await self.cache[vector_store_id].index.delete()
            del self.cache[vector_store_id]

        if self.kvstore is None:
            raise RuntimeError("KVStore not initialized. Call initialize() before unregistering vector stores.")
        await self.kvstore.delete(key=f"{VECTOR_DBS_PREFIX}{vector_store_id}")

    async def insert_chunks(self, request: InsertChunksRequest) -> None:
        index = await self._get_and_cache_vector_store_index(request.vector_store_id)
        if not index:
            raise VectorStoreNotFoundError(request.vector_store_id)

        await index.insert_chunks(request)

    async def query_chunks(self, request: QueryChunksRequest) -> QueryChunksResponse:
        index = await self._get_and_cache_vector_store_index(request.vector_store_id)
        if not index:
            raise VectorStoreNotFoundError(request.vector_store_id)
        return await index.query_chunks(request)

    async def delete_chunks(self, request: DeleteChunksRequest) -> None:
        """Delete a chunk from a milvus vector store."""
        index = await self._get_and_cache_vector_store_index(request.vector_store_id)
        if not index:
            raise VectorStoreNotFoundError(request.vector_store_id)

        await index.index.delete_chunks(request.chunks)
