# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.
import asyncio
import heapq
import json
from typing import Any
from urllib.parse import urlparse

import chromadb
from numpy.typing import NDArray

from ogx.core.storage.kvstore import kvstore_impl
from ogx.core.storage.sqlstore import authorized_sqlstore
from ogx.log import get_logger
from ogx.providers.inline.vector_io.chroma import ChromaVectorIOConfig as InlineChromaVectorIOConfig
from ogx.providers.utils.memory.openai_vector_store_mixin import OpenAIVectorStoreMixin
from ogx.providers.utils.memory.vector_store import ChunkForDeletion, EmbeddingIndex, VectorStoreWithIndex
from ogx.providers.utils.vector_io import load_embedded_chunk_with_backward_compat
from ogx.providers.utils.vector_io.vector_utils import WeightedInMemoryAggregator
from ogx_api import (
    ComparisonFilter,
    CompoundFilter,
    DeleteChunksRequest,
    EmbeddedChunk,
    FileProcessors,
    Files,
    Inference,
    InsertChunksRequest,
    ProviderSpec,
    QueryChunksRequest,
    QueryChunksResponse,
    VectorIO,
    VectorStore,
    VectorStoresProtocolPrivate,
)
from ogx_api.internal.kvstore import KVStore

from .config import ChromaVectorIOConfig as RemoteChromaVectorIOConfig

log = get_logger(name=__name__, category="vector_io::chroma")

type ChromaClientType = chromadb.api.AsyncClientAPI | chromadb.api.ClientAPI

VERSION = "v3"
VECTOR_DBS_PREFIX = f"vector_stores:chroma:{VERSION}::"
VECTOR_INDEX_PREFIX = f"vector_index:chroma:{VERSION}::"
OPENAI_VECTOR_STORES_PREFIX = f"openai_vector_stores:chroma:{VERSION}::"
OPENAI_VECTOR_STORES_FILES_PREFIX = f"openai_vector_stores_files:chroma:{VERSION}::"
OPENAI_VECTOR_STORES_FILES_CONTENTS_PREFIX = f"openai_vector_stores_files_contents:chroma:{VERSION}::"


# this is a helper to allow us to use async and non-async chroma clients interchangeably
async def maybe_await(result):
    """Await a coroutine if needed, otherwise return the value directly.

    Args:
        result: a coroutine or plain value

    Returns:
        The resolved value
    """
    if asyncio.iscoroutine(result):
        return await result
    return result


class ChromaIndex(EmbeddingIndex):
    """Embedding index backed by a ChromaDB collection."""

    def __init__(self, client: ChromaClientType, collection, kvstore: KVStore | None = None):
        self.client = client
        self.collection = collection
        self.kvstore = kvstore

    async def initialize(self):
        pass

    async def add_chunks(self, chunks: list[EmbeddedChunk]):
        if not chunks:
            return

        # Extract embeddings directly from chunks (already list[float])
        embeddings = [chunk.embedding for chunk in chunks]

        ids = [f"{c.metadata.get('document_id', '')}:{c.chunk_id}" for c in chunks]
        await maybe_await(
            self.collection.upsert(
                documents=[chunk.model_dump_json() for chunk in chunks], embeddings=embeddings, ids=ids
            )
        )

    async def query_vector(
        self, embedding: NDArray, k: int, score_threshold: float | None, filters: Any = None
    ) -> QueryChunksResponse:
        # Filters are not yet implemented for Chroma provider
        if filters is not None:
            raise NotImplementedError("Chroma provider does not yet support native filtering")

        results = await maybe_await(
            self.collection.query(
                query_embeddings=[embedding.tolist()], n_results=k, include=["documents", "distances"]
            )
        )
        distances = results["distances"][0]
        documents = results["documents"][0]

        chunks = []
        scores = []
        for dist, doc in zip(distances, documents, strict=False):
            try:
                doc = json.loads(doc)
                chunk = load_embedded_chunk_with_backward_compat(doc)
            except Exception:
                log.exception(f"Failed to parse document: {doc}")
                continue

            score = 1.0 / float(dist) if dist != 0 else float("inf")
            if score_threshold is not None and score < score_threshold:
                continue

            chunks.append(chunk)
            scores.append(score)

        return QueryChunksResponse(chunks=chunks, scores=scores)

    async def delete(self):
        await maybe_await(self.client.delete_collection(self.collection.name))

    async def query_keyword(
        self,
        query_string: str,
        k: int,
        score_threshold: float | None,
        filters: ComparisonFilter | CompoundFilter | None = None,
    ) -> QueryChunksResponse:
        """
        Perform keyword search using Chroma's built-in where_document feature.

        Args:
            query_string: The text query for keyword search
            k: Number of results to return
            score_threshold: Minimum similarity score threshold

        Returns:
            QueryChunksResponse with combined results
        """
        # Filters are not yet implemented for Chroma provider
        if filters is not None:
            raise NotImplementedError("Chroma provider does not yet support native filtering")

        try:
            results = await maybe_await(
                self.collection.query(
                    query_texts=[query_string],
                    where_document={"$contains": query_string},
                    n_results=k,
                    include=["documents", "distances"],
                )
            )
        except Exception as e:
            log.error(f"Chroma client keyword search failed: {e}")
            raise

        distances = results["distances"][0] if results["distances"] else []
        documents = results["documents"][0] if results["documents"] else []

        chunks = []
        scores = []

        for dist, doc in zip(distances, documents, strict=False):
            doc_data = json.loads(doc)
            chunk = load_embedded_chunk_with_backward_compat(doc_data)

            score = 1.0 / (1.0 + float(dist)) if dist is not None else 1.0

            if score_threshold is not None and score < score_threshold:
                continue

            chunks.append(chunk)
            scores.append(score)

        return QueryChunksResponse(chunks=chunks, scores=scores)

    async def delete_chunks(self, chunks_for_deletion: list[ChunkForDeletion]) -> None:
        """Delete a single chunk from the Chroma collection by its ID."""
        ids = [f"{chunk.document_id}:{chunk.chunk_id}" for chunk in chunks_for_deletion]
        await maybe_await(self.collection.delete(ids=ids))

    async def query_hybrid(
        self,
        embedding: NDArray,
        query_string: str,
        k: int,
        score_threshold: float | None,
        reranker_type: str,
        reranker_params: dict[str, Any] | None = None,
        filters: ComparisonFilter | CompoundFilter | None = None,
    ) -> QueryChunksResponse:
        """
        Hybrid search combining vector similarity and keyword search using configurable reranking.
        Args:
            embedding: The query embedding vector
            query_string: The text query for keyword search
            k: Number of results to return
            score_threshold: Minimum similarity score threshold
            reranker_type: Type of reranker to use ("rrf" or "weighted")
            reranker_params: Parameters for the reranker
        Returns:
            QueryChunksResponse with combined results
        """
        # Filters are not yet implemented for Chroma provider
        if filters is not None:
            raise NotImplementedError("Chroma provider does not yet support native filtering")

        if reranker_params is None:
            reranker_params = {}

        # Get results from both search methods
        vector_response = await self.query_vector(embedding, k, score_threshold)
        keyword_response = await self.query_keyword(query_string, k, score_threshold)

        # Convert responses to score dictionaries using chunk_id
        vector_scores = {
            chunk.chunk_id: score for chunk, score in zip(vector_response.chunks, vector_response.scores, strict=False)
        }
        keyword_scores = {
            chunk.chunk_id: score
            for chunk, score in zip(keyword_response.chunks, keyword_response.scores, strict=False)
        }

        # Combine scores using the reranking utility
        combined_scores = WeightedInMemoryAggregator.combine_search_results(
            vector_scores, keyword_scores, reranker_type, reranker_params
        )

        # Efficient top-k selection because it only tracks the k best candidates it's seen so far
        top_k_items = heapq.nlargest(k, combined_scores.items(), key=lambda x: x[1])

        # Filter by score threshold
        filtered_items = [
            (doc_id, score) for doc_id, score in top_k_items if score_threshold is None or score >= score_threshold
        ]

        # Create a map of chunk_id to chunk for both responses
        chunk_map = {c.chunk_id: c for c in vector_response.chunks + keyword_response.chunks}

        # Use the map to look up chunks by their IDs
        chunks = []
        scores = []
        for doc_id, score in filtered_items:
            if doc_id in chunk_map:
                chunks.append(chunk_map[doc_id])
                scores.append(score)

        return QueryChunksResponse(chunks=chunks, scores=scores)


class ChromaVectorIOAdapter(OpenAIVectorStoreMixin, VectorIO, VectorStoresProtocolPrivate):
    """Vector I/O adapter for remote ChromaDB instances."""

    # automatically set by the resolver when instantiating the provider
    __provider_id__: str
    __provider_spec__: ProviderSpec

    def __init__(
        self,
        config: RemoteChromaVectorIOConfig | InlineChromaVectorIOConfig,
        inference_api: Inference,
        files_api: Files | None,
        file_processor_api: FileProcessors | None = None,
        policy: list | None = None,
    ) -> None:
        super().__init__(
            inference_api=inference_api, files_api=files_api, kvstore=None, file_processor_api=file_processor_api
        )
        log.info(f"Initializing ChromaVectorIOAdapter with url: {config}")
        self.config = config
        self.client: ChromaClientType | None = None
        self.cache: dict[str, VectorStoreWithIndex] = {}
        self.vector_store_table = None
        self._policy = policy or []

    def _client(self) -> ChromaClientType:
        client = self.client
        if client is None:
            raise RuntimeError("Chroma client not initialized. Call initialize() before using vector stores.")
        return client

    async def initialize(self) -> None:
        self.kvstore = await kvstore_impl(self.config.persistence)

        if isinstance(self.config, RemoteChromaVectorIOConfig):
            if self.config.metadata_store:
                self.metadata_store = await authorized_sqlstore(self.config.metadata_store, self._policy)

            log.info(f"Connecting to Chroma server at: {self.config.url}")
            url = self.config.url
            if url is None:
                raise ValueError("Failed to initialize Chroma client: url is required")
            parsed = urlparse(url.rstrip("/"))

            if parsed.path and parsed.path != "/":
                raise ValueError("URL should not contain a path")

            if parsed.hostname is None:
                raise ValueError("Failed to initialize Chroma client: url must include a host")
            self.client = await chromadb.AsyncHttpClient(host=parsed.hostname, port=parsed.port or 8000)
        else:
            log.info(f"Connecting to Chroma local db at: {self.config.db_path}")
            self.client = chromadb.PersistentClient(path=self.config.db_path)
        await self.initialize_openai_vector_stores()

    async def shutdown(self) -> None:
        # Clean up mixin resources (file batch tasks)
        await super().shutdown()

    async def register_vector_store(self, vector_store: VectorStore) -> None:
        if self.kvstore is None:
            raise RuntimeError("KVStore not initialized. Call initialize() before registering vector stores.")
        key = f"{VECTOR_DBS_PREFIX}{vector_store.identifier}"
        await self.kvstore.set(key=key, value=vector_store.model_dump_json())

        client = self._client()
        collection = await maybe_await(
            client.get_or_create_collection(
                name=vector_store.identifier, metadata={"vector_store": vector_store.model_dump_json()}
            )
        )
        self.cache[vector_store.identifier] = VectorStoreWithIndex(
            vector_store, ChromaIndex(client, collection), self.inference_api
        )

    async def unregister_vector_store(self, vector_store_id: str) -> None:
        if vector_store_id in self.cache:
            await self.cache[vector_store_id].index.delete()
            del self.cache[vector_store_id]
        else:
            log.warning("Vector DB not found", vector_store_id=vector_store_id)

        if self.kvstore is None:
            raise RuntimeError("KVStore not initialized. Call initialize() before unregistering vector stores.")
        await self.kvstore.delete(key=f"{VECTOR_DBS_PREFIX}{vector_store_id}")

    async def insert_chunks(self, request: InsertChunksRequest) -> None:
        index = await self._get_and_cache_vector_store_index(request.vector_store_id)
        if index is None:
            raise ValueError(f"Vector DB {request.vector_store_id} not found in Chroma")

        await index.insert_chunks(request)

    async def query_chunks(self, request: QueryChunksRequest) -> QueryChunksResponse:
        index = await self._get_and_cache_vector_store_index(request.vector_store_id)

        if index is None:
            raise ValueError(f"Vector DB {request.vector_store_id} not found in Chroma")

        return await index.query_chunks(request)

    async def _get_and_cache_vector_store_index(self, vector_store_id: str) -> VectorStoreWithIndex:
        if vector_store_id in self.cache:
            return self.cache[vector_store_id]

        # Try to load from kvstore
        if self.kvstore is None:
            raise RuntimeError("KVStore not initialized. Call initialize() before using vector stores.")

        key = f"{VECTOR_DBS_PREFIX}{vector_store_id}"
        vector_store_data = await self.kvstore.get(key)
        if not vector_store_data:
            raise ValueError(f"Vector DB {vector_store_id} not found in OGX")

        client = self._client()
        vector_store = VectorStore.model_validate_json(vector_store_data)
        collection = await maybe_await(client.get_collection(vector_store_id))
        if not collection:
            raise ValueError(f"Vector DB {vector_store_id} not found in Chroma")
        index = VectorStoreWithIndex(vector_store, ChromaIndex(client, collection), self.inference_api)
        self.cache[vector_store_id] = index
        return index

    async def delete_chunks(self, request: DeleteChunksRequest) -> None:
        """Delete chunks from a Chroma vector store."""
        index = await self._get_and_cache_vector_store_index(request.vector_store_id)
        if not index:
            raise ValueError(f"Vector DB {request.vector_store_id} not found")

        await index.index.delete_chunks(request.chunks)
