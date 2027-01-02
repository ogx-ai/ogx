# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""DELETE /v1/files/{file_id} also removes the file from every vector store that holds it (#7283).

These run a real localfs files provider and a vector store mixin on one SQLite backend with
owner-only access control, so the cross-owner case (a file attached to another user's store)
goes through the same AuthorizedSqlStore checks as a server.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from ogx.core.access_control.access_control import default_policy
from ogx.core.access_control.conditions import User
from ogx.core.request_headers import PROVIDER_DATA_VAR
from ogx.core.resolver import _wire_file_deletion_into_vector_stores
from ogx.core.routers.vector_io import VectorIORouter
from ogx.core.storage.datatypes import SqliteSqlStoreConfig, SqlStoreReference
from ogx.core.storage.sqlstore.authorized_sqlstore import authorized_sqlstore
from ogx.core.storage.sqlstore.sqlstore import register_sqlstore_backends
from ogx.providers.inline.files.localfs.config import LocalfsFilesImplConfig
from ogx.providers.inline.files.localfs.files import LocalfsFilesImpl
from ogx.providers.utils.memory.openai_vector_store_mixin import (
    TABLE_VECTOR_STORE_FILES,
    TABLE_VECTOR_STORES,
    OpenAIVectorStoreMixin,
)
from ogx_api import Api, OpenAIFilePurpose, ResourceNotFoundError
from ogx_api.files.models import DeleteFileRequest, UploadFileRequest
from ogx_api.vector_io.models import Chunk, ChunkMetadata, DeleteChunksRequest

ALICE = User("alice", attributes=None)
BOB = User("bob", attributes=None)


@contextmanager
def _as(user: User) -> Iterator[None]:
    token = PROVIDER_DATA_VAR.set({"__authenticated_user": user})
    try:
        yield
    finally:
        PROVIDER_DATA_VAR.reset(token)


class _Upload:
    filename = "notes.txt"
    content_type = "text/plain"

    async def read(self) -> bytes:
        return b"the unique marker"


class _RecordingVectorStores(OpenAIVectorStoreMixin):
    """A vector store provider whose index only records the chunks it is asked to delete."""

    def __init__(self, metadata_store: Any) -> None:
        super().__init__(inference_api=AsyncMock(), files_api=AsyncMock(), metadata_store=metadata_store)
        self.deleted_chunks: dict[str, list[str]] = {}

    async def register_vector_store(self, vector_store: Any) -> None:
        pass

    async def unregister_vector_store(self, vector_store_id: str) -> None:
        pass

    async def insert_chunks(self, request: Any) -> None:
        pass

    async def query_chunks(self, request: Any) -> Any:
        pass

    async def delete_chunks(self, request: DeleteChunksRequest) -> None:
        self.deleted_chunks.setdefault(request.vector_store_id, []).extend(c.chunk_id for c in request.chunks)


@pytest.fixture
async def stack(tmp_path) -> tuple[LocalfsFilesImpl, _RecordingVectorStores]:
    backend = f"sql_files_cascade_{uuid4().hex}"
    register_sqlstore_backends({backend: SqliteSqlStoreConfig(db_path=(tmp_path / "ogx.db").as_posix())})
    policy = default_policy()

    files = LocalfsFilesImpl(
        LocalfsFilesImplConfig(
            storage_dir=(tmp_path / "files").as_posix(),
            metadata_store=SqlStoreReference(backend=backend, table_name="files_metadata"),
        ),
        policy,
    )
    await files.initialize()

    vector_stores = _RecordingVectorStores(
        await authorized_sqlstore(SqlStoreReference(backend=backend, table_name="vector_stores"), policy)
    )
    await vector_stores._create_metadata_tables()

    # What the resolver wires up when a vector_io API is configured.
    files.remove_file_from_vector_stores = vector_stores.remove_file_from_all_vector_stores
    return files, vector_stores


async def _upload(files: LocalfsFilesImpl) -> str:
    uploaded = await files.openai_upload_file(
        request=UploadFileRequest(purpose=OpenAIFilePurpose.ASSISTANTS), file=_Upload()
    )
    return uploaded.id


async def _store_holding(vector_stores: _RecordingVectorStores, store_id: str, file_id: str) -> None:
    """Persist a store with the file attached, as openai_attach_file_to_vector_store leaves it."""
    await vector_stores._save_openai_vector_store(
        store_id,
        {
            "id": store_id,
            "object": "vector_store",
            "created_at": 1,
            "name": store_id,
            "usage_bytes": 17,
            "file_counts": {"total": 1, "completed": 1, "cancelled": 0, "failed": 0, "in_progress": 0},
            "status": "completed",
            "expires_after": None,
            "expires_at": None,
            "last_active_at": 1,
            "metadata": {},
            "file_ids": [file_id],
        },
    )
    chunk = Chunk(
        content="the unique marker",
        chunk_id=f"{store_id}-chunk",
        metadata={"document_id": file_id},
        chunk_metadata=ChunkMetadata(chunk_id=f"{store_id}-chunk", document_id=file_id),
    )
    await vector_stores._save_openai_vector_store_file(
        store_id,
        file_id,
        {
            "id": file_id,
            "chunking_strategy": {"type": "auto"},
            "created_at": 1,
            "status": "completed",
            "usage_bytes": 17,
            "vector_store_id": store_id,
        },
        [chunk.model_dump()],
    )


async def _persisted(vector_stores: _RecordingVectorStores, table: str, **where: str) -> list[dict[str, Any]]:
    return await vector_stores._fetch_all_metadata_rows_unfiltered(table=table, where=where)


async def test_deleting_a_file_removes_it_from_every_vector_store_that_holds_it(stack):
    files, vector_stores = stack
    with _as(ALICE):
        file_id = await _upload(files)
        await _store_holding(vector_stores, "vs_alice", file_id)
    with _as(BOB):
        await _store_holding(vector_stores, "vs_bob", file_id)

    with _as(ALICE):
        await files.openai_delete_file(DeleteFileRequest(file_id=file_id))

    assert vector_stores.deleted_chunks == {"vs_alice": ["vs_alice-chunk"], "vs_bob": ["vs_bob-chunk"]}
    assert await _persisted(vector_stores, TABLE_VECTOR_STORE_FILES, file_id=file_id) == []
    for store_id, owner in (("vs_alice", "alice"), ("vs_bob", "bob")):
        (row,) = await _persisted(vector_stores, TABLE_VECTOR_STORES, id=store_id)
        assert row["store_data"]["file_ids"] == []
        assert row["store_data"]["file_counts"]["total"] == 0
        assert row["store_data"]["file_counts"]["completed"] == 0
        assert row["store_data"]["usage_bytes"] == 0
        # The store itself stays, owned by whoever created it.
        assert row["owner_principal"] == owner


async def test_a_refused_file_delete_leaves_the_vector_stores_alone(stack):
    files, vector_stores = stack
    with _as(ALICE):
        file_id = await _upload(files)
        await _store_holding(vector_stores, "vs_alice", file_id)

    with _as(BOB), pytest.raises(ResourceNotFoundError):
        await files.openai_delete_file(DeleteFileRequest(file_id=file_id))

    assert vector_stores.deleted_chunks == {}
    assert len(await _persisted(vector_stores, TABLE_VECTOR_STORE_FILES, file_id=file_id)) == 1


async def test_deleting_a_vector_store_file_still_requires_access_to_the_store(stack):
    files, vector_stores = stack
    with _as(ALICE):
        file_id = await _upload(files)
    with _as(BOB):
        await _store_holding(vector_stores, "vs_bob", file_id)

    with _as(ALICE), pytest.raises(ResourceNotFoundError):
        await vector_stores.openai_delete_vector_store_file("vs_bob", file_id)

    assert vector_stores.deleted_chunks == {}


async def test_router_removes_the_file_from_every_vector_io_provider():
    providers = [MagicMock(spec=OpenAIVectorStoreMixin) for _ in range(2)]
    for provider in providers:
        provider.remove_file_from_all_vector_stores = AsyncMock()
    routing_table = MagicMock()
    routing_table.impls_by_provider_id = {"first": providers[0], "second": providers[1]}

    await VectorIORouter(routing_table=routing_table).remove_file_from_all_vector_stores("file-123")

    for provider in providers:
        provider.remove_file_from_all_vector_stores.assert_awaited_once_with("file-123")


def test_resolver_hands_the_vector_io_cleanup_to_every_files_provider(tmp_path):
    router = VectorIORouter(routing_table=MagicMock())
    files_providers = {
        provider_id: LocalfsFilesImpl(
            LocalfsFilesImplConfig(
                storage_dir=(tmp_path / provider_id).as_posix(),
                metadata_store=SqlStoreReference(backend="unused", table_name="files_metadata"),
            ),
            default_policy(),
        )
        for provider_id in ("primary", "secondary")
    }

    _wire_file_deletion_into_vector_stores({Api.vector_io: router}, {Api.files.value: files_providers})

    for files_impl in files_providers.values():
        assert files_impl.remove_file_from_vector_stores == router.remove_file_from_all_vector_stores


def test_resolver_leaves_files_providers_alone_without_vector_io(tmp_path):
    files_impl = LocalfsFilesImpl(
        LocalfsFilesImplConfig(
            storage_dir=tmp_path.as_posix(),
            metadata_store=SqlStoreReference(backend="unused", table_name="files_metadata"),
        ),
        default_policy(),
    )

    _wire_file_deletion_into_vector_stores({}, {Api.files.value: {"primary": files_impl}})

    assert files_impl.remove_file_from_vector_stores is None
