# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

import asyncio
import base64
import io
import json
import os
import sys
import threading
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from numpy.typing import NDArray

_faiss: Any = None
_faiss_lock = threading.Lock()


def _get_faiss() -> Any:
    global _faiss
    if _faiss is not None:
        return _faiss
    with _faiss_lock:
        if _faiss is not None:
            return _faiss
        # faiss links against OpenMP; on macOS another dependency (e.g. torch,
        # scipy) may already have loaded libomp, causing a fatal duplicate-
        # runtime crash (OMP Error #15: "found libomp already initialized").
        if sys.platform == "darwin":
            os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
            logger.debug("Set KMP_DUPLICATE_LIB_OK=TRUE to avoid duplicate libomp crash")
        import faiss  # type: ignore[import-untyped]

        _faiss = faiss
        return _faiss


_numpy: Any = None
_numpy_lock = threading.Lock()


def _get_numpy() -> Any:
    global _numpy
    if _numpy is not None:
        return _numpy
    with _numpy_lock:
        if _numpy is not None:
            return _numpy
        import numpy

        _numpy = numpy
        return _numpy


from ogx.core.storage.kvstore import kvstore_impl
from ogx.log import get_logger
from ogx.providers.utils.memory.openai_vector_store_mixin import OpenAIVectorStoreMixin
from ogx.providers.utils.memory.vector_store import ChunkForDeletion, EmbeddingIndex, VectorStoreWithIndex
from ogx.providers.utils.vector_io import load_embedded_chunk_with_backward_compat
from ogx.providers.utils.vector_io.filters import CompoundFilter, Filter
from ogx_api import (
    DeleteChunksRequest,
    EmbeddedChunk,
    FileProcessors,
    Files,
    HealthResponse,
    HealthStatus,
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

from .config import FaissVectorIOConfig

logger = get_logger(name=__name__, category="vector_io")


def _list_op(mv: Any, fv: Any, *, negate: bool) -> bool:
    op = "nin" if negate else "in"
    if not isinstance(fv, list):
        raise ValueError(f"'{op}' filter requires a list value, got {type(fv)}")
    return (mv not in fv) if negate else (mv in fv)


_COMPARISON_OPS: dict[str, Any] = {
    "eq": lambda mv, fv: mv == fv,
    "ne": lambda mv, fv: mv != fv,
    "gt": lambda mv, fv: mv > fv,
    "gte": lambda mv, fv: mv >= fv,
    "lt": lambda mv, fv: mv < fv,
    "lte": lambda mv, fv: mv <= fv,
    "in": lambda mv, fv: _list_op(mv, fv, negate=False),
    "nin": lambda mv, fv: _list_op(mv, fv, negate=True),
}

VERSION = "v3"
VECTOR_DBS_PREFIX = f"vector_stores:{VERSION}::"
FAISS_INDEX_PREFIX = f"faiss_index:{VERSION}::"
FAISS_INDEX_BATCHES_PREFIX = f"faiss_index_batches:{VERSION}::"
OPENAI_VECTOR_STORES_PREFIX = f"openai_vector_stores:{VERSION}::"
OPENAI_VECTOR_STORES_FILES_PREFIX = f"openai_vector_stores_files:{VERSION}::"
OPENAI_VECTOR_STORES_FILES_CONTENTS_PREFIX = f"openai_vector_stores_files_contents:{VERSION}::"


def _rebuild_meta_index(chunk_by_index: dict[int, EmbeddedChunk]) -> dict[str, dict[Any, set[int]]]:
    meta_index: dict[str, dict[Any, set[int]]] = {}
    for pos, chunk in chunk_by_index.items():
        for key, val in chunk.metadata.items():
            meta_index.setdefault(key, {}).setdefault(val, set()).add(pos)
    return meta_index


class FaissIndex(EmbeddingIndex):
    """FAISS-based embedding index with optional KV store persistence."""

    def __init__(self, dimension: int, kvstore: KVStore | None = None, bank_id: str | None = None):
        self.index = _get_faiss().IndexFlatL2(dimension)
        self.chunk_by_index: dict[int, EmbeddedChunk] = {}
        self.kvstore = kvstore
        self.bank_id = bank_id

        # A list of chunk id's in the same order as they are in the index,
        # must be updated when chunks are added or removed
        self.chunk_id_lock = asyncio.Lock()
        self._index_lock = threading.RLock()
        self.chunk_ids: list[Any] = []

        # Inverted index: metadata_key -> metadata_value -> set of faiss positions
        # Rebuilt from chunk_by_index on initialize(); not persisted separately.
        self._meta_index: dict[str, dict[Any, set[int]]] = {}
        self._next_batch, self._legacy_persisted = 1, False
        self._chunk_batch: dict[str, int] = {}
        self._batch_live: dict[int, set[str]] = {}

    async def _list_stored_batch_ids(self) -> list[int]:
        if not self.kvstore or not self.bank_id:
            return []
        prefix = f"{FAISS_INDEX_BATCHES_PREFIX}{self.bank_id}:"
        found: set[int] = set()
        for key in await self.kvstore.keys_in_range(prefix, f"{prefix}\xff"):
            pos = key.find(FAISS_INDEX_BATCHES_PREFIX)
            if pos < 0 or (pos > 0 and key[pos - 1] != ":") or not key.startswith(prefix, pos):
                continue
            suffix = key[pos + len(prefix) :]
            if len(suffix) == 16 and all(ch in "0123456789abcdef" for ch in suffix):
                found.add(int(suffix, 16))
        return sorted(found)

    async def _delete_stored_batches(self, batch_ids: list[int]) -> None:
        if not self.kvstore or not self.bank_id:
            return
        for batch_id in batch_ids:
            await self.kvstore.delete(f"{FAISS_INDEX_BATCHES_PREFIX}{self.bank_id}:{batch_id:016x}")

    @classmethod
    async def create(cls, dimension: int, kvstore: KVStore | None = None, bank_id: str | None = None) -> "FaissIndex":
        instance = cls(dimension, kvstore, bank_id)
        await instance.initialize()
        return instance

    async def initialize(self) -> None:
        if not self.kvstore or not self.bank_id:
            return

        index_key = f"{FAISS_INDEX_PREFIX}{self.bank_id}"
        stored_data = await self.kvstore.get(index_key)

        if not stored_data:
            await self._delete_stored_batches(await self._list_stored_batch_ids())
            return

        data = json.loads(stored_data)
        if "chunk_by_index" in data:
            self.chunk_by_index = {}
            for k, v in data["chunk_by_index"].items():
                chunk_data = json.loads(v)
                # Use generic backward compatibility utility
                self.chunk_by_index[int(k)] = load_embedded_chunk_with_backward_compat(chunk_data)

            buffer = io.BytesIO(base64.b64decode(data["faiss_index"]))
            try:
                self.index = _get_faiss().deserialize_index(_get_numpy().load(buffer, allow_pickle=False))
                self.chunk_by_index = {pos: self.chunk_by_index[pos] for pos in range(self.index.ntotal)}
                self.chunk_ids = [embedded_chunk.chunk_id for embedded_chunk in self.chunk_by_index.values()]
                self._meta_index = _rebuild_meta_index(self.chunk_by_index)
                self._legacy_persisted = True
            except Exception as e:
                logger.debug("Failed to deserialize Faiss index", error=str(e), exc_info=True)
                raise ValueError(
                    "Error deserializing Faiss index from storage. If you recently upgraded your OGX, Faiss, "
                    "or NumPy versions, you may need to delete the index and re-create it again or downgrade versions.\n"
                    f"The problematic index is stored in the key value store {self.kvstore} under the key '{index_key}'."
                ) from e
            await self._delete_stored_batches(await self._list_stored_batch_ids())
            return

        bank_id = self.bank_id
        committed_next = int(data["next_batch"]) if "next_batch" in data else None
        prefix = f"{FAISS_INDEX_BATCHES_PREFIX}{bank_id}:"
        raw_batches = await self.kvstore.values_in_range(prefix, f"{prefix}\xff")

        def _decode() -> tuple[dict[str, EmbeddedChunk], dict[str, int], list[int]]:
            parsed = sorted(
                ((int(p["batch"]), p["chunks"]) for r in raw_batches if (p := json.loads(r)).get("bank_id") == bank_id),
                key=lambda item: item[0],
            )
            by_id: dict[str, EmbeddedChunk] = {}
            by_batch: dict[str, int] = {}
            for b_id, raw_chunks in parsed:
                if committed_next is not None and b_id >= committed_next:
                    continue
                for c_data in raw_chunks:
                    c = load_embedded_chunk_with_backward_compat(c_data)
                    by_id[c.chunk_id], by_batch[c.chunk_id] = c, b_id
            return by_id, by_batch, [b for b, _ in parsed]

        chunks_by_id, chunk_batch, all_batches = await asyncio.to_thread(_decode)
        max_batch = all_batches[-1] if all_batches else 0
        ordered_ids: list[str] = list(data.get("chunk_ids", []))
        ordered_chunks: list[EmbeddedChunk] = []
        new_chunk_batch: dict[str, int] = {}
        new_batch_live: dict[int, set[str]] = {}
        for chunk_id in ordered_ids:
            loaded_chunk = chunks_by_id.get(chunk_id)
            if loaded_chunk is None:
                raise ValueError(f"Failed to load Faiss chunk '{chunk_id}' from storage under key '{index_key}'.")
            ordered_chunks.append(loaded_chunk)
            b_id = chunk_batch[chunk_id]
            new_chunk_batch[chunk_id] = b_id
            new_batch_live.setdefault(b_id, set()).add(chunk_id)

        new_index = _get_faiss().IndexFlatL2(self.index.d)
        if ordered_chunks:
            np = _get_numpy()
            vecs = await asyncio.to_thread(lambda: np.array([c.embedding for c in ordered_chunks], dtype=np.float32))
            new_index.add(vecs)
        new_by_index = dict(enumerate(ordered_chunks))
        with self._index_lock:
            self.index = new_index
            self.chunk_by_index = new_by_index
            self.chunk_ids = list(ordered_ids)
            self._meta_index = _rebuild_meta_index(new_by_index)
        self._chunk_batch, self._batch_live = new_chunk_batch, new_batch_live
        self._next_batch = max(committed_next if committed_next is not None else 1, max_batch + 1)
        await self._delete_stored_batches([b for b in all_batches if b not in self._batch_live])

    async def delete(self) -> None:
        async with self.chunk_id_lock:
            if self.kvstore and self.bank_id:
                batch_ids = sorted(set(self._batch_live) | set(await self._list_stored_batch_ids()))
                await self.kvstore.delete(f"{FAISS_INDEX_PREFIX}{self.bank_id}")
                await self._delete_stored_batches(batch_ids)
            with self._index_lock:
                self.index.reset()
                self.chunk_by_index, self.chunk_ids, self._meta_index = {}, [], {}
            self._chunk_batch, self._batch_live = {}, {}
            self._next_batch, self._legacy_persisted = 1, False

    async def add_chunks(self, embedded_chunks: list[EmbeddedChunk]) -> None:
        if not embedded_chunks:
            return

        # Upsert semantics: when the same chunk_id appears more than once (within this
        # batch or already in the index) keep only the last occurrence, so re-ingesting a
        # chunk replaces its vector instead of silently duplicating it. IndexFlatL2 has no
        # native upsert, so existing entries are removed before the new ones are appended.
        deduped: dict[str, EmbeddedChunk] = {}
        for embedded_chunk in embedded_chunks:
            deduped[embedded_chunk.chunk_id] = embedded_chunk
        upserted_chunks = list(deduped.values())

        # Extract embeddings and validate dimensions
        np = _get_numpy()
        embeddings = await asyncio.to_thread(
            lambda: np.array([ec.embedding for ec in upserted_chunks], dtype=np.float32)
        )
        embedding_dim = embeddings.shape[1] if len(embeddings.shape) > 1 else embeddings.shape[0]
        if embedding_dim != self.index.d:
            raise ValueError(f"Embedding dimension mismatch. Expected {self.index.d}, got {embedding_dim}")

        async with self.chunk_id_lock:
            await self._apply_mutation([ec.chunk_id for ec in upserted_chunks], upserted_chunks, embeddings)

    async def _apply_mutation(
        self, remove_ids: list[str], added_chunks: list[EmbeddedChunk], added_embeddings: Any | None
    ) -> None:
        # Duplicates persisted before upsert semantics landed are only partially
        # cleaned up: remove the first occurrence of each matched chunk_id.
        first_pos: dict[str, int] = {}
        for pos, cid in enumerate(self.chunk_ids):
            first_pos.setdefault(cid, pos)
        matched_ids = [cid for cid in remove_ids if cid in first_pos]
        removed_positions = {first_pos[cid] for cid in matched_ids}
        if removed_positions or self._legacy_persisted:
            kept_chunks = [
                self.chunk_by_index[pos] for pos in range(len(self.chunk_ids)) if pos not in removed_positions
            ]
            final_chunks = kept_chunks + added_chunks
            final_ids = [c.chunk_id for c in final_chunks]
        else:
            final_chunks = []
            final_ids = self.chunk_ids + [c.chunk_id for c in added_chunks]

        batch_chunks = final_chunks if self._legacy_persisted else added_chunks
        written_batch: int | None = None
        if self.kvstore and self.bank_id:
            next_batch = self._next_batch
            if batch_chunks:
                bank_id, written_batch = self.bank_id, next_batch
                next_batch += 1
                hdr = json.dumps({"bank_id": bank_id, "batch": written_batch})[:-1]
                encoded = await asyncio.to_thread(
                    lambda: f'{hdr},"chunks":[{",".join(c.model_dump_json() for c in batch_chunks)}]}}'
                )
                await self.kvstore.set(
                    key=f"{FAISS_INDEX_BATCHES_PREFIX}{bank_id}:{written_batch:016x}",
                    value=encoded,
                )
            manifest = json.dumps({"chunk_ids": final_ids, "next_batch": next_batch})
            await self.kvstore.set(key=f"{FAISS_INDEX_PREFIX}{self.bank_id}", value=manifest)
            self._next_batch = next_batch

        np = _get_numpy()
        with self._index_lock:
            if removed_positions:
                self.index.remove_ids(np.array(sorted(removed_positions), dtype=np.int64))
                self.chunk_by_index = dict(enumerate(final_chunks))
                self.chunk_ids = final_ids
                self._meta_index = _rebuild_meta_index(self.chunk_by_index)
            else:
                indexlen = len(self.chunk_by_index)
                for i, embedded_chunk in enumerate(added_chunks):
                    faiss_pos = indexlen + i
                    self.chunk_by_index[faiss_pos] = embedded_chunk
                    for key, val in embedded_chunk.metadata.items():
                        self._meta_index.setdefault(key, {}).setdefault(val, set()).add(faiss_pos)
                self.chunk_ids = final_ids
            if added_embeddings is not None:
                self.index.add(added_embeddings)

        was_legacy = self._legacy_persisted
        self._legacy_persisted = False
        if not self.kvstore or not self.bank_id:
            return
        empty_batches: list[int] = []
        if was_legacy:
            self._chunk_batch, self._batch_live = {}, {}
        else:
            added_id_set, remaining_id_set = {c.chunk_id for c in added_chunks}, set(self.chunk_ids)
            for cid in matched_ids:
                if cid not in added_id_set and cid in remaining_id_set:
                    continue
                old_batch = self._chunk_batch.pop(cid, None)
                live = self._batch_live.get(old_batch) if old_batch is not None else None
                if live is not None and old_batch is not None:
                    live.discard(cid)
                    if not live:
                        del self._batch_live[old_batch]
                        empty_batches.append(old_batch)
        if written_batch is not None:
            for chunk in batch_chunks:
                self._chunk_batch[chunk.chunk_id] = written_batch
            self._batch_live[written_batch] = {chunk.chunk_id for chunk in batch_chunks}
        await self._delete_stored_batches(empty_batches)

    async def delete_chunks(self, chunks_for_deletion: list[ChunkForDeletion]) -> None:
        if not chunks_for_deletion:
            return
        delete_ids = list(dict.fromkeys(c.chunk_id for c in chunks_for_deletion))
        async with self.chunk_id_lock:
            if not set(delete_ids).issubset(self.chunk_ids):
                return
            await self._apply_mutation(delete_ids, [], None)

    def _resolve_filter_positions(self, filter_obj: Filter) -> set[int]:
        """
        Return the set of faiss positions that match filter_obj.

        Uses the inverted _meta_index for O(1) equality/set lookups and falls
        back to a linear scan of chunk_by_index for range ops (gt/gte/lt/lte/ne).
        """
        if isinstance(filter_obj, CompoundFilter):
            sub_sets = [self._resolve_filter_positions(f) for f in filter_obj.filters]
            if not sub_sets:
                return set()
            if filter_obj.type == "and":
                return set.intersection(*sub_sets)
            else:  # "or"
                return set.union(*sub_sets)

        # ComparisonFilter
        key, value, op_type = filter_obj.key, filter_obj.value, filter_obj.type
        if op_type == "eq":
            return self._meta_index.get(key, {}).get(value, set()).copy()
        if op_type == "in":
            result: set[int] = set()
            for v in value:
                result |= self._meta_index.get(key, {}).get(v, set())
            return result
        if op_type == "nin":
            excluded: set[int] = set()
            for v in value:
                excluded |= self._meta_index.get(key, {}).get(v, set())
            all_positions = {pos for s in self._meta_index.get(key, {}).values() for pos in s}
            return all_positions - excluded
        # Range ops and ne: linear scan over chunk_by_index metadata
        op = _COMPARISON_OPS.get(op_type)
        if op is None:
            raise ValueError(f"Unknown comparison operator: {op_type}")
        return {
            pos
            for pos, chunk in self.chunk_by_index.items()
            if key in chunk.metadata and op(chunk.metadata[key], value)
        }

    async def query_vector(
        self, embedding: "NDArray", k: int, score_threshold: float, filters: Filter | None = None
    ) -> QueryChunksResponse:
        """
        Performs vector-based search using Faiss similarity search.
        When filters are provided, pre-computes matching positions via the
        inverted _meta_index and passes them directly to Faiss via IDSelectorBatch,
        eliminating the need for post-hoc filtering or over-retrieval heuristics.
        """
        np = _get_numpy()
        faiss = _get_faiss()
        query_vec = embedding.reshape(1, -1).astype(np.float32)

        def _run_search() -> tuple[Any, Any, dict[int, EmbeddedChunk]]:
            with self._index_lock:
                search_kwargs: dict[str, Any] = {}
                if filters is not None:
                    candidate_positions = self._resolve_filter_positions(filters)
                    if not candidate_positions:
                        return None, None, {}
                    sel = faiss.IDSelectorBatch(np.array(sorted(candidate_positions), dtype=np.int64))
                    search_kwargs["params"] = faiss.SearchParameters(sel=sel)
                d_arr, idx_arr = self.index.search(query_vec, k, **search_kwargs)
                return d_arr, idx_arr, {int(i): self.chunk_by_index[int(i)] for i in idx_arr[0] if i >= 0}

        distances, indices, matched = await asyncio.to_thread(_run_search)
        if distances is None or indices is None:
            return QueryChunksResponse(chunks=[], scores=[])

        chunks: list[EmbeddedChunk] = []
        scores: list[float] = []
        for d, i in zip(distances[0], indices[0], strict=False):
            if i < 0:
                continue
            score = 1.0 / float(d) if d != 0 else float("inf")
            if score < score_threshold:
                continue
            chunks.append(matched[int(i)])
            scores.append(score)

        return QueryChunksResponse(chunks=chunks, scores=scores)

    async def query_keyword(
        self, query_string: str, k: int, score_threshold: float, filters: Filter | None = None
    ) -> QueryChunksResponse:
        raise NotImplementedError(
            "Keyword search is not supported - underlying DB FAISS does not support this search mode"
        )

    async def query_hybrid(
        self,
        embedding: "NDArray",
        query_string: str,
        k: int,
        score_threshold: float,
        reranker_type: str,
        reranker_params: dict[str, Any] | None = None,
        filters: Filter | None = None,
    ) -> QueryChunksResponse:
        raise NotImplementedError(
            "Hybrid search is not supported - underlying DB FAISS does not support this search mode"
        )


class FaissVectorIOAdapter(OpenAIVectorStoreMixin, VectorIO, VectorStoresProtocolPrivate):
    """VectorIO adapter that uses FAISS for similarity search and vector storage."""

    # automatically set by the resolver when instantiating the provider
    __provider_id__: str
    __provider_spec__: ProviderSpec

    # FaissIndex.query_hybrid raises NotImplementedError: FAISS has no keyword search to fuse with.
    supports_weighted_hybrid_search = False

    def __init__(
        self,
        config: FaissVectorIOConfig,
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
        self._policy = policy or []

    async def initialize(self) -> None:
        self.kvstore = await kvstore_impl(self.config.persistence)

        if self.config.metadata_store:
            from ogx.core.storage.sqlstore import authorized_sqlstore

            self.metadata_store = await authorized_sqlstore(self.config.metadata_store, self._policy)
        # Load existing banks from kvstore
        start_key = VECTOR_DBS_PREFIX
        end_key = f"{VECTOR_DBS_PREFIX}\xff"
        stored_vector_stores = await self.kvstore.values_in_range(start_key, end_key)

        for vector_store_data in stored_vector_stores:
            vector_store = VectorStore.model_validate_json(vector_store_data)
            index = VectorStoreWithIndex(
                vector_store,
                await FaissIndex.create(vector_store.embedding_dimension, self.kvstore, vector_store.identifier),
                self.inference_api,
            )
            self.cache[vector_store.identifier] = index

        # Load existing OpenAI vector stores into the in-memory cache
        await self.initialize_openai_vector_stores()

    async def shutdown(self) -> None:
        # Clean up mixin resources (file batch tasks)
        await super().shutdown()

    async def health(self) -> HealthResponse:
        """
        Performs a health check by verifying connectivity to the inline faiss DB.
        This method is used by the Provider API to verify
        that the service is running correctly.
        Returns:

            HealthResponse: A dictionary containing the health status.
        """
        try:
            vector_dimension = 128  # sample dimension
            _get_faiss().IndexFlatL2(vector_dimension)
            return HealthResponse(status=HealthStatus.OK)
        except Exception as e:
            return HealthResponse(status=HealthStatus.ERROR, message=f"Health check failed: {str(e)}")

    async def register_vector_store(self, vector_store: VectorStore) -> None:
        if self.kvstore is None:
            raise RuntimeError("KVStore not initialized. Call initialize() before registering vector stores.")

        key = f"{VECTOR_DBS_PREFIX}{vector_store.identifier}"
        await self.kvstore.set(key=key, value=vector_store.model_dump_json())

        # Store in cache
        self.cache[vector_store.identifier] = VectorStoreWithIndex(
            vector_store=vector_store,
            index=await FaissIndex.create(vector_store.embedding_dimension, self.kvstore, vector_store.identifier),
            inference_api=self.inference_api,
        )

    async def list_vector_stores(self) -> list[VectorStore]:
        return [i.vector_store for i in self.cache.values()]

    async def unregister_vector_store(self, vector_store_id: str) -> None:
        if self.kvstore is None:
            raise RuntimeError("KVStore not initialized. Call initialize() before unregistering vector stores.")

        if vector_store_id not in self.cache:
            return

        await self.cache[vector_store_id].index.delete()
        del self.cache[vector_store_id]
        await self.kvstore.delete(f"{VECTOR_DBS_PREFIX}{vector_store_id}")

    async def _get_and_cache_vector_store_index(self, vector_store_id: str) -> VectorStoreWithIndex | None:
        if vector_store_id in self.cache:
            return self.cache[vector_store_id]

        if self.kvstore is None:
            raise RuntimeError("KVStore not initialized. Call initialize() before using vector stores.")

        key = f"{VECTOR_DBS_PREFIX}{vector_store_id}"
        vector_store_data = await self.kvstore.get(key)
        if not vector_store_data:
            raise VectorStoreNotFoundError(vector_store_id)

        vector_store = VectorStore.model_validate_json(vector_store_data)
        index = VectorStoreWithIndex(
            vector_store=vector_store,
            index=await FaissIndex.create(vector_store.embedding_dimension, self.kvstore, vector_store.identifier),
            inference_api=self.inference_api,
        )
        self.cache[vector_store_id] = index
        return index

    async def insert_chunks(self, request: InsertChunksRequest) -> None:
        index = self.cache.get(request.vector_store_id)
        if index is None:
            raise VectorStoreNotFoundError(request.vector_store_id)

        await index.insert_chunks(request)

    async def query_chunks(self, request: QueryChunksRequest) -> QueryChunksResponse:
        index = self.cache.get(request.vector_store_id)
        if index is None:
            raise VectorStoreNotFoundError(request.vector_store_id)

        return await index.query_chunks(request)

    async def delete_chunks(self, request: DeleteChunksRequest) -> None:
        """Delete chunks from a faiss index"""
        faiss_index = self.cache[request.vector_store_id].index
        await faiss_index.delete_chunks(request.chunks)
