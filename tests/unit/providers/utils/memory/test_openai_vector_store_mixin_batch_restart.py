# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

import asyncio
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from ogx.core.storage.datatypes import KVStoreReference, SqliteKVStoreConfig
from ogx.core.storage.kvstore import KVStore, kvstore_impl, register_kvstore_backends
from ogx.providers.utils.memory.openai_vector_store_mixin import (
    OPENAI_VECTOR_STORES_FILE_BATCHES_PREFIX,
    OpenAIVectorStoreMixin,
)
from ogx_api import OpenAICreateVectorStoreFileBatchRequestWithExtraBody
from ogx_api.vector_io.models import Chunk, ChunkMetadata

STORE_ID = "vs_1"


class _TestMixin(OpenAIVectorStoreMixin):
    async def register_vector_store(self, vector_store: Any) -> None:
        pass

    async def unregister_vector_store(self, vector_store_id: str) -> None:
        pass

    async def insert_chunks(self, request: Any) -> None:
        pass

    async def query_chunks(self, request: Any) -> Any:
        return None

    async def delete_chunks(self, request: Any) -> None:
        pass


class _FileProcessor:
    """Processes files at once, except those in ``blocked``, which never finish."""

    def __init__(self, blocked: set[str]) -> None:
        self.blocked = blocked
        self.started: list[str] = []

    async def process_file(self, request: Any) -> Any:
        self.started.append(request.file_id)
        if request.file_id in self.blocked:
            await asyncio.Event().wait()
        chunk = Chunk(content="text", chunk_id=f"chunk-{request.file_id}", chunk_metadata=ChunkMetadata())
        return MagicMock(chunks=[chunk])


@pytest.fixture
async def kvstore(tmp_path: Path) -> KVStore:
    backend = f"kv_{tmp_path.name}"
    register_kvstore_backends({backend: SqliteKVStoreConfig(db_path=str(tmp_path / "kv.db"))})
    return await kvstore_impl(KVStoreReference(backend=backend, namespace="vector_io"))


async def _start_server(kvstore: KVStore, processor: _FileProcessor) -> _TestMixin:
    """Create a provider on the shared storage and run its startup, like a server boot."""
    inference_api = AsyncMock()
    inference_api.openai_embeddings.return_value = MagicMock(data=[MagicMock(embedding=[1.0])])
    files_api = AsyncMock()
    files_api.openai_retrieve_file.return_value = MagicMock(filename="doc.txt")
    mixin = _TestMixin(inference_api=inference_api, files_api=files_api, kvstore=kvstore, file_processor_api=processor)
    await mixin.initialize_openai_vector_stores()
    return mixin


async def _create_store(mixin: _TestMixin) -> None:
    store_info = {
        "id": STORE_ID,
        "object": "vector_store",
        "created_at": 1,
        "name": "store",
        "usage_bytes": 0,
        "file_counts": {"total": 0, "completed": 0, "cancelled": 0, "failed": 0, "in_progress": 0},
        "status": "completed",
        "metadata": {"embedding_model": "model", "embedding_dimension": "1"},
        "file_ids": [],
    }
    await mixin._save_openai_vector_store(STORE_ID, store_info)
    mixin.openai_vector_stores[STORE_ID] = store_info


async def _wait_until(condition: Callable[[], bool]) -> None:
    async with asyncio.timeout(10):
        while not condition():
            await asyncio.sleep(0.01)


async def _stored_batch(kvstore: KVStore, batch_id: str) -> dict[str, Any]:
    raw = await kvstore.get(f"{OPENAI_VECTOR_STORES_FILE_BATCHES_PREFIX}{batch_id}")
    assert raw is not None
    return json.loads(raw)


async def _batch_with_one_file_left(mixin: _TestMixin, processor: _FileProcessor) -> str:
    """Create a batch and wait until file_1 is attached and file_2 is being processed."""
    await _create_store(mixin)
    batch = await mixin.openai_create_vector_store_file_batch(
        STORE_ID, OpenAICreateVectorStoreFileBatchRequestWithExtraBody(file_ids=["file_1", "file_2"])
    )
    await _wait_until(
        lambda: mixin.openai_vector_stores[STORE_ID]["file_ids"] == ["file_1"] and "file_2" in processor.started
    )
    return batch.id


async def test_file_batch_resumes_after_graceful_restart(kvstore: KVStore) -> None:
    """A batch interrupted by a server shutdown is finished by the next server start."""
    processor = _FileProcessor(blocked={"file_2"})
    server = await _start_server(kvstore, processor)
    batch_id = await _batch_with_one_file_left(server, processor)

    await server.shutdown()

    assert (await _stored_batch(kvstore, batch_id))["status"] == "in_progress"

    processor = _FileProcessor(blocked=set())
    server = await _start_server(kvstore, processor)
    try:
        await _wait_until(lambda: server.openai_file_batches[batch_id]["status"] != "in_progress")

        batch = await server.openai_retrieve_vector_store_file_batch(batch_id, STORE_ID)
        assert batch.status == "completed"
        assert batch.file_counts.completed == 2
        assert server.openai_vector_stores[STORE_ID]["file_ids"] == ["file_1", "file_2"]
        # file_1 was attached before the restart and must not be processed again.
        assert processor.started == ["file_2"]
    finally:
        await server.shutdown()


async def test_cancelled_file_batch_stays_cancelled_after_restart(kvstore: KVStore) -> None:
    """A batch the user cancelled is not resumed by the next server start."""
    processor = _FileProcessor(blocked={"file_2"})
    server = await _start_server(kvstore, processor)
    batch_id = await _batch_with_one_file_left(server, processor)

    cancelled = await server.openai_cancel_vector_store_file_batch(batch_id, STORE_ID)
    assert cancelled.status == "cancelled"
    await server.shutdown()

    processor = _FileProcessor(blocked=set())
    server = await _start_server(kvstore, processor)
    try:
        assert (await _stored_batch(kvstore, batch_id))["status"] == "cancelled"
        assert batch_id not in server._file_batch_tasks
        assert processor.started == []
    finally:
        await server.shutdown()


async def test_file_batch_is_stored_as_cancelled_before_its_task_stops(kvstore: KVStore) -> None:
    """A server that dies while a cancel request stops the task must not resume the batch."""
    processor = _FileProcessor(blocked={"file_2"})
    server = await _start_server(kvstore, processor)
    batch_id = await _batch_with_one_file_left(server, processor)

    status_when_stopped: list[str] = []

    async def process_until_stopped() -> None:
        try:
            await asyncio.Event().wait()
        finally:
            status_when_stopped.append((await _stored_batch(kvstore, batch_id))["status"])

    original_task = server._file_batch_tasks[batch_id]
    server._file_batch_tasks[batch_id] = asyncio.create_task(process_until_stopped())
    await asyncio.sleep(0)
    try:
        cancelled = await server.openai_cancel_vector_store_file_batch(batch_id, STORE_ID)
        assert cancelled.status == "cancelled"
        assert status_when_stopped == ["cancelled"]
    finally:
        original_task.cancel()
        await asyncio.gather(original_task, return_exceptions=True)
        await server.shutdown()
