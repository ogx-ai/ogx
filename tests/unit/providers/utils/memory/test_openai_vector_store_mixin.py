# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy import inspect

from ogx.core.access_control.access_control import default_policy
from ogx.core.access_control.datatypes import Action
from ogx.core.datatypes import TenancyConfig, TenancyMode, User
from ogx.core.storage.sqlstore.authorized_sqlstore import AuthorizedSqlStore, set_default_tenancy_config
from ogx.core.storage.sqlstore.sqlalchemy_sqlstore import SqlAlchemySqlStoreImpl
from ogx.core.storage.sqlstore.sqlstore import SqliteSqlStoreConfig
from ogx.providers.utils.memory.openai_vector_store_mixin import (
    OPENAI_VECTOR_STORES_FILE_BATCHES_PREFIX,
    OPENAI_VECTOR_STORES_FILES_CONTENTS_PREFIX,
    OPENAI_VECTOR_STORES_FILES_PREFIX,
    OPENAI_VECTOR_STORES_PREFIX,
    OPENAI_VECTOR_STORES_SQL_MIGRATION_KEY,
    TABLE_VECTOR_STORE_FILE_CONTENTS,
    TABLE_VECTOR_STORE_FILES,
    OpenAIVectorStoreMixin,
)
from ogx_api import (
    OpenAICreateVectorStoreRequestWithExtraBody,
    OpenAIUpdateVectorStoreFileRequest,
    OpenAIUpdateVectorStoreRequest,
    ResourceNotFoundError,
    VectorStoreChunkingStrategyAuto,
    VectorStoreNotFoundError,
)
from ogx_api.vector_io.models import Chunk, ChunkMetadata, OpenAIAttachFileRequest


def _make_store_info():
    """Build a minimal in-memory vector store dict matching the mixin's expectations."""
    return {
        "file_ids": [],
        "file_counts": {"total": 0, "completed": 0, "cancelled": 0, "failed": 0, "in_progress": 0},
        "metadata": {},
    }


def _make_full_store_info(store_id: str, name: str) -> dict:
    return {
        "id": store_id,
        "object": "vector_store",
        "created_at": 1,
        "name": name,
        "usage_bytes": 0,
        "file_counts": {"total": 0, "completed": 0, "cancelled": 0, "failed": 0, "in_progress": 0},
        "status": "completed",
        "expires_after": None,
        "expires_at": None,
        "last_active_at": 1,
        "metadata": {},
        "file_ids": [],
    }


def _make_kvstore(data: dict[str, str]) -> AsyncMock:
    """Build a mock KVStore populated with the given key-value pairs."""
    kv = AsyncMock()

    async def _set(key: str, value: str, expiration=None) -> None:
        data[key] = value

    async def _delete(key: str) -> None:
        data.pop(key, None)

    kv.set = AsyncMock(side_effect=_set)
    kv.get = AsyncMock(side_effect=lambda key: data.get(key))
    kv.delete = AsyncMock(side_effect=_delete)

    def _values_in_range(start: str, end: str) -> list[str]:
        return [v for k, v in sorted(data.items()) if start <= k < end]

    def _keys_in_range(start: str, end: str) -> list[str]:
        return [k for k in sorted(data.keys()) if start <= k < end]

    kv.values_in_range = AsyncMock(side_effect=_values_in_range)
    kv.keys_in_range = AsyncMock(side_effect=_keys_in_range)
    return kv


class MockVectorStoreMixin(OpenAIVectorStoreMixin):
    """Mock implementation of OpenAIVectorStoreMixin for testing."""

    def __init__(self, inference_api, files_api, kvstore=None, file_processor_api=None, metadata_store=None):
        super().__init__(
            inference_api=inference_api,
            files_api=files_api,
            kvstore=kvstore,
            file_processor_api=file_processor_api,
            metadata_store=metadata_store,
        )

    async def register_vector_store(self, vector_store):
        pass

    async def unregister_vector_store(self, vector_store_id):
        pass

    async def insert_chunks(self, request):
        pass

    async def query_chunks(self, request):
        pass

    async def delete_chunks(self, request):
        pass


class TestOpenAIVectorStoreMixin:
    """Unit tests for OpenAIVectorStoreMixin."""

    @pytest.fixture
    def mock_files_api(self):
        mock = AsyncMock()
        mock.openai_retrieve_file = AsyncMock()
        mock.openai_retrieve_file.return_value = MagicMock(filename="test.pdf")
        return mock

    @pytest.fixture
    def mock_inference_api(self):
        return AsyncMock()

    @pytest.fixture
    def mock_kvstore(self):
        return _make_kvstore({})

    async def test_missing_file_processor_api_returns_failed_status(
        self, mock_inference_api, mock_files_api, mock_kvstore
    ):
        """Test that missing file_processor_api marks the file as failed with a clear error."""
        mixin = MockVectorStoreMixin(
            inference_api=mock_inference_api,
            files_api=mock_files_api,
            kvstore=mock_kvstore,
            file_processor_api=None,
        )

        vector_store_id = "test_vector_store"
        file_id = "test_file_id"
        mixin.openai_vector_stores[vector_store_id] = _make_store_info()

        result = await mixin.openai_attach_file_to_vector_store(
            vector_store_id=vector_store_id,
            request=OpenAIAttachFileRequest(
                file_id=file_id,
                chunking_strategy=VectorStoreChunkingStrategyAuto(),
            ),
        )

        assert result.status == "failed"
        assert result.last_error is not None
        assert "FileProcessor API is required" in result.last_error.message

    async def test_file_processor_api_configured_succeeds(self, mock_inference_api, mock_files_api, mock_kvstore):
        """Test that with file_processor_api configured, processing proceeds past the check."""
        mock_file_processor_api = AsyncMock()
        mock_file_processor_api.process_file = AsyncMock()
        mock_file_processor_api.process_file.return_value = MagicMock(chunks=[], metadata={"processor": "pypdf"})

        mixin = MockVectorStoreMixin(
            inference_api=mock_inference_api,
            files_api=mock_files_api,
            kvstore=mock_kvstore,
            file_processor_api=mock_file_processor_api,
        )

        vector_store_id = "test_vector_store"
        file_id = "test_file_id"
        mixin.openai_vector_stores[vector_store_id] = _make_store_info()

        result = await mixin.openai_attach_file_to_vector_store(
            vector_store_id=vector_store_id,
            request=OpenAIAttachFileRequest(
                file_id=file_id,
                chunking_strategy=VectorStoreChunkingStrategyAuto(),
            ),
        )

        # Should not fail with the file_processor_api error
        if result.last_error:
            assert "FileProcessor API is required" not in result.last_error.message

    async def test_file_processor_options_are_forwarded(self, mock_inference_api, mock_files_api, mock_kvstore):
        mock_file_processor_api = AsyncMock()
        mock_file_processor_api.process_file.return_value = MagicMock(chunks=[], metadata={})
        mixin = MockVectorStoreMixin(
            inference_api=mock_inference_api,
            files_api=mock_files_api,
            kvstore=mock_kvstore,
            file_processor_api=mock_file_processor_api,
        )
        vector_store_id = "test_vector_store"
        file_id = "test_file_id"
        options = {"use_markdown_tables": True}
        mixin.openai_vector_stores[vector_store_id] = _make_store_info()

        await mixin.openai_attach_file_to_vector_store(
            vector_store_id=vector_store_id,
            request=OpenAIAttachFileRequest(file_id=file_id, options=options),
        )

        process_request = mock_file_processor_api.process_file.await_args.args[0]
        assert process_request.file_id == file_id
        assert process_request.options == options
        assert isinstance(process_request.chunking_strategy, VectorStoreChunkingStrategyAuto)

    async def test_usage_bytes_reflects_indexed_content(self, mock_inference_api, mock_files_api, mock_kvstore):
        """usage_bytes must be computed from the indexed chunks, not left at its 0 default (#6542)."""
        text = "hello world"
        mock_file_processor_api = AsyncMock()
        mock_file_processor_api.process_file.return_value = MagicMock(
            chunks=[Chunk(content=text, chunk_id="c1", chunk_metadata=ChunkMetadata())],
            metadata={},
        )
        mock_inference_api.openai_embeddings.return_value = MagicMock(data=[MagicMock(embedding=[0.1, 0.2])])

        mixin = MockVectorStoreMixin(
            inference_api=mock_inference_api,
            files_api=mock_files_api,
            kvstore=mock_kvstore,
            file_processor_api=mock_file_processor_api,
        )
        vector_store_id = "test_vector_store"
        store_info = _make_full_store_info(vector_store_id, "store")
        store_info["metadata"] = {"embedding_model": "ollama/nomic-embed-text", "embedding_dimension": "2"}
        mixin.openai_vector_stores[vector_store_id] = store_info

        result = await mixin.openai_attach_file_to_vector_store(
            vector_store_id=vector_store_id,
            request=OpenAIAttachFileRequest(
                file_id="test_file_id", chunking_strategy=VectorStoreChunkingStrategyAuto()
            ),
        )

        expected_bytes = len(text.encode("utf-8"))
        assert result.status == "completed"
        assert result.usage_bytes == expected_bytes
        assert (await mixin.openai_retrieve_vector_store(vector_store_id)).usage_bytes == expected_bytes

    @pytest.mark.parametrize(
        "failing_step",
        [
            pytest.param("openai_embeddings", id="embeddings_request_fails"),
            pytest.param("insert_chunks", id="insert_chunks_fails"),
        ],
    )
    async def test_failed_attach_does_not_add_to_usage_bytes(
        self, mock_inference_api, mock_files_api, mock_kvstore, failing_step
    ):
        """A failed embed or insert must leave usage_bytes at 0 on the file and not inflate
        the store's usage total -- per OpenAI semantics, usage_bytes counts content that was
        actually indexed, not attempted input (#6542, #6551)."""
        mock_file_processor_api = AsyncMock()
        mock_file_processor_api.process_file.return_value = MagicMock(
            chunks=[Chunk(content="hello world", chunk_id="c1", chunk_metadata=ChunkMetadata())],
            metadata={},
        )
        mock_inference_api.openai_embeddings.return_value = MagicMock(data=[MagicMock(embedding=[0.1, 0.2])])

        mixin = MockVectorStoreMixin(
            inference_api=mock_inference_api,
            files_api=mock_files_api,
            kvstore=mock_kvstore,
            file_processor_api=mock_file_processor_api,
        )
        if failing_step == "openai_embeddings":
            mock_inference_api.openai_embeddings.side_effect = RuntimeError("embeddings failed")
        else:
            mixin.insert_chunks = AsyncMock(side_effect=RuntimeError("insert failed"))

        vector_store_id = "test_vector_store"
        store_info = _make_full_store_info(vector_store_id, "store")
        store_info["metadata"] = {"embedding_model": "ollama/nomic-embed-text", "embedding_dimension": "2"}
        mixin.openai_vector_stores[vector_store_id] = store_info

        result = await mixin.openai_attach_file_to_vector_store(
            vector_store_id=vector_store_id,
            request=OpenAIAttachFileRequest(
                file_id="test_file_id", chunking_strategy=VectorStoreChunkingStrategyAuto()
            ),
        )

        assert result.status == "failed"
        assert result.usage_bytes == 0
        assert (await mixin.openai_retrieve_vector_store(vector_store_id)).usage_bytes == 0

    def _make_attach_mixin(self, mock_inference_api, mock_files_api, mock_kvstore, num_chunks):
        mock_file_processor_api = AsyncMock()
        mock_file_processor_api.process_file.return_value = MagicMock(
            chunks=[
                Chunk(content=f"chunk {i}", chunk_id=f"c{i}", chunk_metadata=ChunkMetadata()) for i in range(num_chunks)
            ],
            metadata={},
        )
        mock_inference_api.openai_embeddings.side_effect = _fake_embeddings
        mixin = MockVectorStoreMixin(
            inference_api=mock_inference_api,
            files_api=mock_files_api,
            kvstore=mock_kvstore,
            file_processor_api=mock_file_processor_api,
        )
        mixin.insert_chunks = AsyncMock()
        store_info = _make_store_info()
        store_info["metadata"] = {"embedding_model": "ollama/nomic-embed-text", "embedding_dimension": "1"}
        mixin.openai_vector_stores["test_vector_store"] = store_info
        return mixin

    async def _attach(self, mixin):
        return await mixin.openai_attach_file_to_vector_store(
            vector_store_id="test_vector_store",
            request=OpenAIAttachFileRequest(
                file_id="test_file_id", chunking_strategy=VectorStoreChunkingStrategyAuto()
            ),
        )

    async def test_attach_embeds_large_file_in_batches(self, mock_inference_api, mock_files_api, mock_kvstore):
        """A file with more chunks than one embeddings request accepts (2048) is embedded in
        batches, in order, and every chunk is inserted with its own embedding."""
        num_chunks = 2049
        mixin = self._make_attach_mixin(mock_inference_api, mock_files_api, mock_kvstore, num_chunks)

        result = await self._attach(mixin)

        assert result.status == "completed", result.last_error
        batch_size = mixin.vector_stores_config.file_ingestion_params.embedding_batch_size
        calls = mock_inference_api.openai_embeddings.await_args_list
        assert len(calls) == (num_chunks + batch_size - 1) // batch_size
        assert all(len(call.args[0].input) <= batch_size for call in calls)
        assert [text for call in calls for text in call.args[0].input] == [f"chunk {i}" for i in range(num_chunks)]
        inserted = mixin.insert_chunks.await_args.args[0].chunks
        assert [c.chunk_id for c in inserted] == [f"c{i}" for i in range(num_chunks)]
        assert [c.embedding for c in inserted] == [[float(i)] for i in range(num_chunks)]

    async def test_attach_uses_configured_embedding_batch_size(self, mock_inference_api, mock_files_api, mock_kvstore):
        mixin = self._make_attach_mixin(mock_inference_api, mock_files_api, mock_kvstore, num_chunks=5)
        mixin.vector_stores_config.file_ingestion_params.embedding_batch_size = 2

        result = await self._attach(mixin)

        assert result.status == "completed", result.last_error
        calls = mock_inference_api.openai_embeddings.await_args_list
        assert [call.args[0].input for call in calls] == [["chunk 0", "chunk 1"], ["chunk 2", "chunk 3"], ["chunk 4"]]
        assert len(mixin.insert_chunks.await_args.args[0].chunks) == 5

    async def test_attach_small_file_makes_one_embeddings_call(self, mock_inference_api, mock_files_api, mock_kvstore):
        mixin = self._make_attach_mixin(mock_inference_api, mock_files_api, mock_kvstore, num_chunks=3)

        result = await self._attach(mixin)

        assert result.status == "completed", result.last_error
        mock_inference_api.openai_embeddings.assert_awaited_once()
        assert mock_inference_api.openai_embeddings.await_args.args[0].input == ["chunk 0", "chunk 1", "chunk 2"]

    async def test_attach_failed_batch_inserts_nothing(self, mock_inference_api, mock_files_api, mock_kvstore):
        """If any batch fails, no chunk is inserted, so the file is not left half indexed."""
        mixin = self._make_attach_mixin(mock_inference_api, mock_files_api, mock_kvstore, num_chunks=5)
        mixin.vector_stores_config.file_ingestion_params.embedding_batch_size = 2
        mock_inference_api.openai_embeddings.side_effect = [
            _fake_embeddings(MagicMock(input=["chunk 0", "chunk 1"])),
            RuntimeError("Failed to embed batch"),
        ]

        result = await self._attach(mixin)

        assert result.status == "failed"
        assert result.last_error.code == "server_error"
        assert result.usage_bytes == 0
        assert mock_inference_api.openai_embeddings.await_count == 2
        mixin.insert_chunks.assert_not_awaited()


def _fake_embeddings(params):
    """Embed "chunk <i>" as [i] so tests can check each chunk got its own embedding."""
    return MagicMock(data=[MagicMock(embedding=[float(text.removeprefix("chunk "))]) for text in params.input])


class TestKVStoreToSQLMigration:
    """Tests for automatic KVStore-to-SQL migration during initialization."""

    def _make_sql_store(self, existing_rows: list | None = None) -> AsyncMock:
        """Build a mock SqlStore backing the AuthorizedSqlStore."""
        sql = AsyncMock()
        fetch_result = MagicMock()
        fetch_result.data = existing_rows or []
        sql.fetch_all = AsyncMock(return_value=fetch_result)
        sql.upsert = AsyncMock()
        return sql

    def _make_metadata_store(self, sql_store: AsyncMock) -> MagicMock:
        """Build a mock AuthorizedSqlStore wrapping the given SqlStore."""
        meta = MagicMock()
        meta.sql_store = sql_store
        meta.create_table = AsyncMock()
        meta.fetch_all = AsyncMock(return_value=MagicMock(data=[]))
        return meta

    async def test_migration_copies_stores_from_kvstore_to_sql(self):
        store_info = {"id": "vs_abc", "name": "test", "status": "completed"}
        kv_data = {f"{OPENAI_VECTOR_STORES_PREFIX}vs_abc": json.dumps(store_info)}

        kvstore = _make_kvstore(kv_data)
        sql_store = self._make_sql_store()
        metadata_store = self._make_metadata_store(sql_store)

        mixin = MockVectorStoreMixin(
            inference_api=AsyncMock(),
            files_api=AsyncMock(),
            kvstore=kvstore,
            metadata_store=metadata_store,
        )
        mixin.metadata_store = metadata_store

        await mixin._migrate_kvstore_to_sql()

        sql_store.upsert.assert_any_call(
            table="vector_stores",
            data={
                "id": "vs_abc",
                "store_data": store_info,
                "owner_principal": "",
                "access_attributes": None,
            },
            conflict_columns=["id"],
            update_columns=["store_data"],
        )

    async def test_migration_stamps_single_tenant_on_raw_sql_rows(self):
        set_default_tenancy_config(TenancyConfig(mode=TenancyMode.SINGLE, default_tenant_id="default-tenant"))
        try:
            store_info = {"id": "vs_abc", "name": "test", "status": "completed"}
            kv_data = {f"{OPENAI_VECTOR_STORES_PREFIX}vs_abc": json.dumps(store_info)}

            kvstore = _make_kvstore(kv_data)
            sql_store = self._make_sql_store()
            metadata_store = self._make_metadata_store(sql_store)

            mixin = MockVectorStoreMixin(
                inference_api=AsyncMock(),
                files_api=AsyncMock(),
                kvstore=kvstore,
                metadata_store=metadata_store,
            )
            mixin.metadata_store = metadata_store

            await mixin._migrate_kvstore_to_sql()

            sql_store.upsert.assert_any_call(
                table="vector_stores",
                data={
                    "id": "vs_abc",
                    "store_data": store_info,
                    "owner_principal": "",
                    "access_attributes": None,
                    "tenant_id": "default-tenant",
                },
                conflict_columns=["id"],
                update_columns=["store_data", "tenant_id"],
            )
        finally:
            set_default_tenancy_config(TenancyConfig())

    async def test_migration_requires_default_tenant_for_multi_tenancy(self):
        set_default_tenancy_config(TenancyConfig(mode=TenancyMode.MULTI))
        try:
            kvstore = _make_kvstore({f"{OPENAI_VECTOR_STORES_PREFIX}vs_abc": json.dumps({"id": "vs_abc"})})
            sql_store = self._make_sql_store()
            metadata_store = self._make_metadata_store(sql_store)

            mixin = MockVectorStoreMixin(
                inference_api=AsyncMock(),
                files_api=AsyncMock(),
                kvstore=kvstore,
                metadata_store=metadata_store,
            )
            mixin.metadata_store = metadata_store

            with pytest.raises(ValueError, match="Failed to migrate vector store metadata"):
                await mixin._migrate_kvstore_to_sql()
            sql_store.upsert.assert_not_called()
        finally:
            set_default_tenancy_config(TenancyConfig())

    async def test_migration_skipped_when_migration_marker_exists(self):
        kvstore = _make_kvstore(
            {
                f"{OPENAI_VECTOR_STORES_PREFIX}vs_abc": json.dumps({"id": "vs_abc"}),
                OPENAI_VECTOR_STORES_SQL_MIGRATION_KEY: "1",
            }
        )
        sql_store = self._make_sql_store()
        metadata_store = self._make_metadata_store(sql_store)

        mixin = MockVectorStoreMixin(
            inference_api=AsyncMock(),
            files_api=AsyncMock(),
            kvstore=kvstore,
            metadata_store=metadata_store,
        )
        mixin.metadata_store = metadata_store

        await mixin._migrate_kvstore_to_sql()

        sql_store.upsert.assert_not_called()

    async def test_migration_skipped_when_kvstore_is_empty(self):
        kvstore = _make_kvstore({})
        sql_store = self._make_sql_store()
        metadata_store = self._make_metadata_store(sql_store)

        mixin = MockVectorStoreMixin(
            inference_api=AsyncMock(),
            files_api=AsyncMock(),
            kvstore=kvstore,
            metadata_store=metadata_store,
        )
        mixin.metadata_store = metadata_store

        await mixin._migrate_kvstore_to_sql()

        sql_store.upsert.assert_not_called()
        kvstore.set.assert_any_call(key=OPENAI_VECTOR_STORES_SQL_MIGRATION_KEY, value="1")

    async def test_migration_copies_files_and_chunks(self):
        store_info = {"id": "vs_1", "name": "s", "status": "completed"}
        file_info = {"id": "file_a", "status": "completed"}
        chunk_0 = {"content": "hello"}
        chunk_1 = {"content": "world"}

        kv_data = {
            f"{OPENAI_VECTOR_STORES_PREFIX}vs_1": json.dumps(store_info),
            f"{OPENAI_VECTOR_STORES_FILES_PREFIX}vs_1:file_a": json.dumps(file_info),
            f"{OPENAI_VECTOR_STORES_FILES_CONTENTS_PREFIX}vs_1:file_a:0": json.dumps(chunk_0),
            f"{OPENAI_VECTOR_STORES_FILES_CONTENTS_PREFIX}vs_1:file_a:1": json.dumps(chunk_1),
        }

        kvstore = _make_kvstore(kv_data)
        sql_store = self._make_sql_store()
        metadata_store = self._make_metadata_store(sql_store)

        mixin = MockVectorStoreMixin(
            inference_api=AsyncMock(),
            files_api=AsyncMock(),
            kvstore=kvstore,
            metadata_store=metadata_store,
        )
        mixin.metadata_store = metadata_store

        await mixin._migrate_kvstore_to_sql()

        assert sql_store.upsert.call_count == 4  # 1 store + 1 file + 2 chunks

        sql_store.upsert.assert_any_call(
            table="vector_store_files",
            data={
                "id": "vs_1:file_a",
                "store_id": "vs_1",
                "file_id": "file_a",
                "file_data": file_info,
                "owner_principal": "",
                "access_attributes": None,
            },
            conflict_columns=["id"],
            update_columns=["store_id", "file_id", "file_data"],
        )

    async def test_migration_copies_batches(self):
        store_info = {"id": "vs_1", "name": "s", "status": "completed"}
        batch_info = {"id": "batch_1", "vector_store_id": "vs_1", "expires_at": 99}

        kv_data = {
            f"{OPENAI_VECTOR_STORES_PREFIX}vs_1": json.dumps(store_info),
            f"{OPENAI_VECTOR_STORES_FILE_BATCHES_PREFIX}batch_1": json.dumps(batch_info),
        }

        kvstore = _make_kvstore(kv_data)
        sql_store = self._make_sql_store()
        metadata_store = self._make_metadata_store(sql_store)

        mixin = MockVectorStoreMixin(
            inference_api=AsyncMock(),
            files_api=AsyncMock(),
            kvstore=kvstore,
            metadata_store=metadata_store,
        )
        mixin.metadata_store = metadata_store

        await mixin._migrate_kvstore_to_sql()

        sql_store.upsert.assert_any_call(
            table="vector_store_file_batches",
            data={
                "id": "batch_1",
                "store_id": "vs_1",
                "batch_data": batch_info,
                "expires_at": 99,
                "owner_principal": "",
                "access_attributes": None,
            },
            conflict_columns=["id"],
            update_columns=["store_id", "batch_data", "expires_at"],
        )


class TestMetadataStoreEnforcement:
    """Tests for mandatory metadata_store when access control policies are active."""

    async def test_initialize_raises_when_policy_set_but_no_metadata_store(self):
        mixin = MockVectorStoreMixin(
            inference_api=AsyncMock(),
            files_api=AsyncMock(),
            kvstore=AsyncMock(),
        )
        mixin._policy = [MagicMock()]

        with pytest.raises(ValueError, match="metadata_store is required"):
            await mixin.initialize_openai_vector_stores()

    async def test_initialize_raises_when_multi_tenancy_set_but_no_metadata_store(self):
        set_default_tenancy_config(TenancyConfig(mode=TenancyMode.MULTI))
        try:
            mixin = MockVectorStoreMixin(
                inference_api=AsyncMock(),
                files_api=AsyncMock(),
                kvstore=AsyncMock(),
            )
            mixin._policy = []

            with pytest.raises(ValueError, match="tenancy mode is 'multi'"):
                await mixin.initialize_openai_vector_stores()
        finally:
            set_default_tenancy_config(TenancyConfig())

    async def test_initialize_succeeds_when_no_policy(self):
        kvstore = AsyncMock()
        kvstore.values_in_range = AsyncMock(return_value=[])

        mixin = MockVectorStoreMixin(
            inference_api=AsyncMock(),
            files_api=AsyncMock(),
            kvstore=kvstore,
        )
        mixin._policy = []

        await mixin.initialize_openai_vector_stores()

    async def test_openai_vector_store_api_uses_authorized_metadata_store(self):
        allowed = _make_full_store_info("vs_allowed", "allowed")
        hidden = _make_full_store_info("vs_hidden", "hidden")

        metadata_store = MagicMock()
        metadata_store.fetch_all = AsyncMock(return_value=MagicMock(data=[{"store_data": allowed}]))

        async def _fetch_one(table, where, action=Action.READ):
            if where["id"] == "vs_allowed":
                return {"store_data": allowed}
            return None

        metadata_store.fetch_one = AsyncMock(side_effect=_fetch_one)
        metadata_store.update = AsyncMock()
        metadata_store.delete = AsyncMock()
        metadata_store.sql_store.fetch_all = AsyncMock(return_value=MagicMock(data=[]))
        metadata_store.sql_store.aggregate = AsyncMock(return_value=[])

        mixin = MockVectorStoreMixin(
            inference_api=AsyncMock(),
            files_api=AsyncMock(),
            metadata_store=metadata_store,
        )
        mixin.openai_vector_stores = {
            "vs_allowed": allowed,
            "vs_hidden": hidden,
        }

        listed = await mixin.openai_list_vector_stores()
        assert [store.id for store in listed.data] == ["vs_allowed"]

        retrieved = await mixin.openai_retrieve_vector_store("vs_allowed")
        assert retrieved.id == "vs_allowed"

        with pytest.raises(VectorStoreNotFoundError):
            await mixin.openai_retrieve_vector_store("vs_hidden")
        with pytest.raises(VectorStoreNotFoundError):
            await mixin.openai_update_vector_store("vs_hidden", OpenAIUpdateVectorStoreRequest(name="blocked"))
        with pytest.raises(VectorStoreNotFoundError):
            await mixin.openai_delete_vector_store("vs_hidden")

        assert "vs_hidden" in mixin.openai_vector_stores
        metadata_store.update.assert_not_called()
        metadata_store.delete.assert_not_called()

    async def test_delete_vector_store_file_uses_delete_authorization_only(self):
        store_info = _make_full_store_info("vs_allowed", "allowed")
        file_info = {
            "id": "file_1",
            "object": "vector_store.file",
            "usage_bytes": 100,
            "created_at": 1,
            "vector_store_id": "vs_allowed",
            "status": "completed",
            "chunking_strategy": {"type": "auto"},
        }
        actions = []

        async def _fetch_one(table, where, action=Action.READ):
            actions.append(action)
            if action == Action.DELETE:
                return {"store_data": store_info}
            return None

        async def _raw_fetch_all(table, **kwargs):
            if table == TABLE_VECTOR_STORE_FILES:
                return MagicMock(data=[{"file_data": file_info}])
            if table == TABLE_VECTOR_STORE_FILE_CONTENTS:
                return MagicMock(data=[])
            return MagicMock(data=[])

        metadata_store = MagicMock()
        metadata_store.fetch_one = AsyncMock(side_effect=_fetch_one)
        metadata_store.sql_store = MagicMock()
        metadata_store.sql_store.fetch_all = AsyncMock(side_effect=_raw_fetch_all)
        metadata_store.sql_store.delete_many = AsyncMock()
        metadata_store.delete = AsyncMock()
        metadata_store.upsert = AsyncMock()

        mixin = MockVectorStoreMixin(
            inference_api=AsyncMock(),
            files_api=AsyncMock(),
            metadata_store=metadata_store,
        )

        result = await mixin.openai_delete_vector_store_file("vs_allowed", "file_1")

        assert result.deleted is True
        assert actions == [Action.DELETE]
        metadata_store.sql_store.delete_many.assert_awaited_once()

    async def test_initialize_succeeds_when_policy_and_metadata_store_set(self):
        metadata_store = MagicMock()
        metadata_store.create_table = AsyncMock()
        metadata_store.create_index = AsyncMock()
        metadata_store.sql_store = AsyncMock()
        metadata_store.sql_store.fetch_all = AsyncMock(return_value=MagicMock(data=[]))
        metadata_store.fetch_all = AsyncMock(return_value=MagicMock(data=[]))

        kvstore = AsyncMock()
        kvstore.get = AsyncMock(return_value="1")
        kvstore.values_in_range = AsyncMock(return_value=[])

        mixin = MockVectorStoreMixin(
            inference_api=AsyncMock(),
            files_api=AsyncMock(),
            kvstore=kvstore,
            metadata_store=metadata_store,
        )
        mixin._policy = [MagicMock()]

        await mixin.initialize_openai_vector_stores()


class TestFileBatchCleanup:
    """Tests for metadata-store file batch cleanup behavior."""

    async def test_cleanup_uses_unfiltered_sql_store_access(self):
        sql_store = AsyncMock()
        sql_store.fetch_all = AsyncMock(
            return_value=MagicMock(
                data=[
                    {
                        "id": "batch_1",
                        "batch_data": {"id": "batch_1", "expires_at": 1},
                    }
                ]
            )
        )
        sql_store.delete = AsyncMock()

        metadata_store = MagicMock()
        metadata_store.sql_store = sql_store
        metadata_store.fetch_all = AsyncMock(side_effect=AssertionError("filtered fetch_all should not be used"))

        mixin = MockVectorStoreMixin(
            inference_api=AsyncMock(),
            files_api=AsyncMock(),
            kvstore=AsyncMock(),
            metadata_store=metadata_store,
        )
        mixin.openai_file_batches = {"batch_1": {"id": "batch_1"}}

        await mixin._cleanup_expired_file_batches()

        metadata_store.fetch_all.assert_not_called()
        sql_store.fetch_all.assert_called_once_with(table="vector_store_file_batches")
        sql_store.delete.assert_called_once_with(
            table="vector_store_file_batches",
            where={"id": "batch_1"},
        )
        assert "batch_1" not in mixin.openai_file_batches


class TestBeforeCursorPagination:
    """A `before` cursor must return the page immediately preceding it, not the head of the list."""

    async def test_list_vector_stores_before_returns_previous_page(self):
        mixin = MockVectorStoreMixin(inference_api=AsyncMock(), files_api=AsyncMock(), kvstore=_make_kvstore({}))
        for i in range(1, 7):
            store_info = _make_full_store_info(f"vs_{i}", f"store {i}")
            store_info["created_at"] = i
            mixin.openai_vector_stores[f"vs_{i}"] = store_info

        third_page = await mixin.openai_list_vector_stores(limit=2, order="asc", after="vs_4")
        assert [store.id for store in third_page.data] == ["vs_5", "vs_6"]

        previous_page = await mixin.openai_list_vector_stores(limit=2, order="asc", before=third_page.first_id)
        assert [store.id for store in previous_page.data] == ["vs_3", "vs_4"]
        assert previous_page.first_id == "vs_3"
        assert previous_page.last_id == "vs_4"
        assert previous_page.has_more is True

        first_page = await mixin.openai_list_vector_stores(limit=2, order="asc", before=previous_page.first_id)
        assert [store.id for store in first_page.data] == ["vs_1", "vs_2"]
        assert first_page.has_more is False

    async def test_list_files_in_vector_store_before_returns_previous_page(self):
        mixin = MockVectorStoreMixin(inference_api=AsyncMock(), files_api=AsyncMock())
        file_ids = [f"file_{i}" for i in range(1, 7)]
        files = {
            file_id: {
                "id": file_id,
                "usage_bytes": 0,
                "created_at": i,
                "vector_store_id": "vs_1",
                "status": "completed",
                "chunking_strategy": VectorStoreChunkingStrategyAuto().model_dump(),
            }
            for i, file_id in enumerate(file_ids, start=1)
        }
        mixin.openai_vector_stores["vs_1"] = {"id": "vs_1"}
        mixin._load_openai_vector_store_files = AsyncMock(return_value=list(files.values()))

        previous_page = await mixin.openai_list_files_in_vector_store(
            vector_store_id="vs_1", limit=2, order="desc", before="file_2"
        )
        assert [file.id for file in previous_page.data] == ["file_4", "file_3"]
        assert previous_page.has_more is True


class TestFileRowsAcrossWorkers:
    """Two mixins share one metadata store but keep their own in-memory state, as server replicas do."""

    @pytest.fixture
    async def metadata_store(self, tmp_path):
        sql_store = SqlAlchemySqlStoreImpl(SqliteSqlStoreConfig(db_path=str(tmp_path / "vector_stores.db")))
        store = AuthorizedSqlStore(sql_store, default_policy(), TenancyMode.DISABLED, None)
        yield store
        await sql_store.shutdown()

    @pytest.fixture
    async def workers(self, metadata_store):
        a, b = self._worker(metadata_store), self._worker(metadata_store)
        await a._create_metadata_tables()
        return a, b

    @staticmethod
    def _worker(metadata_store: AuthorizedSqlStore) -> MockVectorStoreMixin:
        files_api = AsyncMock()
        files_api.openai_retrieve_file = AsyncMock(side_effect=lambda req: MagicMock(filename=f"{req.file_id}.txt"))

        async def _process_file(req):
            chunk_id = f"{req.file_id}-chunk-0"
            return MagicMock(
                chunks=[
                    Chunk(
                        content=f"text of {req.file_id}",
                        chunk_id=chunk_id,
                        metadata={"document_id": req.file_id},
                        chunk_metadata=ChunkMetadata(document_id=req.file_id, chunk_id=chunk_id),
                    )
                ]
            )

        file_processor_api = AsyncMock()
        file_processor_api.process_file = AsyncMock(side_effect=_process_file)

        inference_api = AsyncMock()
        inference_api.openai_embeddings = AsyncMock(
            side_effect=lambda params: MagicMock(data=[MagicMock(embedding=[0.1, 0.2]) for _ in params.input])
        )
        return MockVectorStoreMixin(
            inference_api=inference_api,
            files_api=files_api,
            file_processor_api=file_processor_api,
            metadata_store=metadata_store,
        )

    @staticmethod
    async def _create_store(worker: MockVectorStoreMixin) -> str:
        store = await worker.openai_create_vector_store(
            OpenAICreateVectorStoreRequestWithExtraBody(
                name="store", embedding_model="test-model", embedding_dimension=2, provider_id="test"
            )
        )
        return store.id

    @staticmethod
    def _hold_processing(worker: MockVectorStoreMixin, started: asyncio.Event, release: asyncio.Event) -> None:
        process_file = worker.file_processor_api.process_file.side_effect

        async def _held(req):
            started.set()
            await release.wait()
            return await process_file(req)

        worker.file_processor_api.process_file.side_effect = _held

    @staticmethod
    async def _rows(metadata_store: AuthorizedSqlStore, table: str, store_id: str) -> list:
        result = await metadata_store.sql_store.fetch_all(table=table, where={"store_id": store_id})
        return result.data

    async def test_detaches_on_two_workers_both_take_effect(self, workers):
        a, b = workers
        store_id = await self._create_store(a)
        await a.openai_attach_file_to_vector_store(store_id, OpenAIAttachFileRequest(file_id="file-1"))
        await a.openai_attach_file_to_vector_store(store_id, OpenAIAttachFileRequest(file_id="file-2"))

        both_detaching = asyncio.Barrier(2)

        async def _wait_for_other_detach(request):
            await both_detaching.wait()

        a.delete_chunks = _wait_for_other_detach
        b.delete_chunks = _wait_for_other_detach
        await asyncio.gather(
            a.openai_delete_vector_store_file(store_id, "file-1"),
            b.openai_delete_vector_store_file(store_id, "file-2"),
        )

        listed = await b.openai_list_files_in_vector_store(store_id)
        assert listed.data == []
        store = await a.openai_retrieve_vector_store(store_id)
        assert store.file_counts.total == 0
        assert store.usage_bytes == 0

    async def test_attaches_on_two_workers_are_both_listed(self, workers):
        a, b = workers
        store_id = await self._create_store(a)

        both_processing = asyncio.Barrier(2)
        for worker in (a, b):
            process_file = worker.file_processor_api.process_file.side_effect

            async def _wait_for_other_attach(req, process_file=process_file):
                await both_processing.wait()
                return await process_file(req)

            worker.file_processor_api.process_file.side_effect = _wait_for_other_attach

        await asyncio.gather(
            a.openai_attach_file_to_vector_store(store_id, OpenAIAttachFileRequest(file_id="file-1")),
            b.openai_attach_file_to_vector_store(store_id, OpenAIAttachFileRequest(file_id="file-2")),
        )

        listed = await a.openai_list_files_in_vector_store(store_id)
        assert sorted(f.id for f in listed.data) == ["file-1", "file-2"]
        store = await b.openai_retrieve_vector_store(store_id)
        assert store.file_counts.total == 2
        assert store.file_counts.completed == 2
        assert store.usage_bytes == len(b"text of file-1") + len(b"text of file-2")

    async def test_attach_in_progress_is_listed_on_another_worker(self, workers):
        a, b = workers
        store_id = await self._create_store(a)
        started, release = asyncio.Event(), asyncio.Event()
        self._hold_processing(a, started, release)

        attach = asyncio.create_task(
            a.openai_attach_file_to_vector_store(store_id, OpenAIAttachFileRequest(file_id="file-1"))
        )
        await started.wait()
        try:
            listed = await b.openai_list_files_in_vector_store(store_id)
            assert [(f.id, f.status) for f in listed.data] == [("file-1", "in_progress")]
            store = await b.openai_retrieve_vector_store(store_id)
            assert store.file_counts.in_progress == 1
            assert store.file_counts.total == 1
        finally:
            release.set()
            await attach

    async def test_file_detached_during_its_attach_stays_detached(self, workers, metadata_store):
        a, b = workers
        store_id = await self._create_store(a)
        started, release = asyncio.Event(), asyncio.Event()
        self._hold_processing(a, started, release)
        a.insert_chunks = AsyncMock()

        attach = asyncio.create_task(
            a.openai_attach_file_to_vector_store(store_id, OpenAIAttachFileRequest(file_id="file-1"))
        )
        await started.wait()
        await b.openai_delete_vector_store_file(store_id, "file-1")
        release.set()
        result = await attach

        assert result.status == "cancelled"
        a.insert_chunks.assert_not_awaited()
        assert (await a.openai_list_files_in_vector_store(store_id)).data == []
        assert await self._rows(metadata_store, TABLE_VECTOR_STORE_FILE_CONTENTS, store_id) == []

    async def test_file_detached_during_insert_chunks_deletes_inserted_chunks(self, workers, metadata_store):
        a, b = workers
        store_id = await self._create_store(a)
        inserting, release = asyncio.Event(), asyncio.Event()

        async def _held_insert(request):
            inserting.set()
            await release.wait()

        a.insert_chunks = AsyncMock(side_effect=_held_insert)
        a.delete_chunks = AsyncMock()

        attach = asyncio.create_task(
            a.openai_attach_file_to_vector_store(store_id, OpenAIAttachFileRequest(file_id="file-1"))
        )
        await inserting.wait()
        await b.openai_delete_vector_store_file(store_id, "file-1")
        release.set()
        result = await attach

        assert result.status == "cancelled"
        a.delete_chunks.assert_awaited_once()
        deleted_req = a.delete_chunks.await_args.args[0]
        assert deleted_req.vector_store_id == store_id
        assert [(c.chunk_id, c.document_id) for c in deleted_req.chunks] == [("file-1-chunk-0", "file-1")]
        assert (await a.openai_list_files_in_vector_store(store_id)).data == []
        assert await self._rows(metadata_store, TABLE_VECTOR_STORE_FILE_CONTENTS, store_id) == []

    async def test_detaching_a_file_gives_back_its_usage_bytes(self, workers):
        """The store's usage_bytes drops by the detached file's share (#6542, #6550)."""
        a, b = workers
        store_id = await self._create_store(a)
        await a.openai_attach_file_to_vector_store(store_id, OpenAIAttachFileRequest(file_id="file-1"))
        await a.openai_attach_file_to_vector_store(store_id, OpenAIAttachFileRequest(file_id="file-22"))

        await b.openai_delete_vector_store_file(store_id, "file-1")

        store = await a.openai_retrieve_vector_store(store_id)
        assert store.usage_bytes == len(b"text of file-22")
        assert store.file_counts.total == 1

    async def test_deleting_a_store_removes_its_file_rows(self, workers, metadata_store):
        a, b = workers
        store_id = await self._create_store(a)
        await a.openai_attach_file_to_vector_store(store_id, OpenAIAttachFileRequest(file_id="file-1"))

        await b.openai_delete_vector_store(store_id)

        assert await self._rows(metadata_store, TABLE_VECTOR_STORE_FILES, store_id) == []
        assert await self._rows(metadata_store, TABLE_VECTOR_STORE_FILE_CONTENTS, store_id) == []

    async def test_store_deleted_during_an_attach_leaves_nothing_behind(self, workers, metadata_store):
        a, b = workers
        store_id = await self._create_store(a)
        started, release = asyncio.Event(), asyncio.Event()
        self._hold_processing(a, started, release)

        attach = asyncio.create_task(
            a.openai_attach_file_to_vector_store(store_id, OpenAIAttachFileRequest(file_id="file-1"))
        )
        await started.wait()
        await b.openai_delete_vector_store(store_id)
        release.set()
        result = await attach

        assert result.status == "cancelled"
        with pytest.raises(VectorStoreNotFoundError):
            await a.openai_retrieve_vector_store(store_id)
        assert await self._rows(metadata_store, TABLE_VECTOR_STORE_FILES, store_id) == []
        assert await self._rows(metadata_store, TABLE_VECTOR_STORE_FILE_CONTENTS, store_id) == []

    async def test_file_missing_from_a_store_is_not_found(self, workers):
        a, _ = workers
        store_id = await self._create_store(a)

        with pytest.raises(ResourceNotFoundError):
            await a.openai_retrieve_vector_store_file(store_id, "file-missing")
        with pytest.raises(ResourceNotFoundError):
            await a.openai_delete_vector_store_file(store_id, "file-missing")

    async def test_metadata_tables_create_lookup_indexes(self, workers, metadata_store):
        engine = metadata_store.sql_store._engine
        assert engine is not None
        async with engine.connect() as conn:
            file_indexes = await conn.run_sync(
                lambda sync_conn: inspect(sync_conn).get_indexes(TABLE_VECTOR_STORE_FILES)
            )
            content_indexes = await conn.run_sync(
                lambda sync_conn: inspect(sync_conn).get_indexes(TABLE_VECTOR_STORE_FILE_CONTENTS)
            )

        assert any(
            idx["name"] == f"idx_{TABLE_VECTOR_STORE_FILES}_store_id" and idx["column_names"] == ["store_id"]
            for idx in file_indexes
        )
        assert any(
            idx["name"] == f"idx_{TABLE_VECTOR_STORE_FILE_CONTENTS}_store_file"
            and idx["column_names"] == ["store_id", "file_id", "chunk_index"]
            for idx in content_indexes
        )

    async def test_list_vector_stores_batches_file_summary_query(self, workers, metadata_store):
        a, b = workers
        real_aggregate = metadata_store.sql_store.aggregate
        real_fetch_all = metadata_store.sql_store.fetch_all
        aggregate_spy = AsyncMock(side_effect=real_aggregate)
        fetch_all_spy = AsyncMock(side_effect=real_fetch_all)

        with (
            patch.object(metadata_store.sql_store, "aggregate", aggregate_spy),
            patch.object(metadata_store.sql_store, "fetch_all", fetch_all_spy),
        ):
            vs_empty = await self._create_store(a)
            vs_one = await self._create_store(a)
            vs_two = await self._create_store(a)
            # Empty store creation does not run an aggregate query.
            assert aggregate_spy.await_count == 0

            await a.openai_attach_file_to_vector_store(vs_one, OpenAIAttachFileRequest(file_id="file-1"))
            await a.openai_attach_file_to_vector_store(vs_two, OpenAIAttachFileRequest(file_id="file-2"))
            await a.openai_attach_file_to_vector_store(vs_two, OpenAIAttachFileRequest(file_id="file-3"))

            aggregate_spy.reset_mock()
            fetch_all_spy.reset_mock()

            listed = await b.openai_list_vector_stores()

        assert aggregate_spy.await_count == 1
        assert not any(call.kwargs.get("table") == TABLE_VECTOR_STORE_FILES for call in fetch_all_spy.await_args_list)
        by_id = {s.id: s for s in listed.data}
        assert by_id[vs_empty].file_counts.total == 0
        assert by_id[vs_empty].usage_bytes == 0
        assert by_id[vs_one].file_counts.completed == 1
        assert by_id[vs_one].usage_bytes == len(b"text of file-1")
        assert by_id[vs_two].file_counts.completed == 2
        assert by_id[vs_two].usage_bytes == len(b"text of file-2") + len(b"text of file-3")

    async def test_detach_after_contents_write_does_not_resurrect_file(self, workers, metadata_store):
        a, b = workers
        store_id = await self._create_store(a)
        a.delete_chunks = AsyncMock()

        orig_save_contents = a._save_openai_vector_store_file_contents

        async def _save_then_detach(sid, fid, contents, *, prune_trailing=False):
            await orig_save_contents(sid, fid, contents, prune_trailing=prune_trailing)
            if contents:
                # Simulate a detach landing between chunk contents save and final file row UPDATE.
                await b.openai_delete_vector_store_file(sid, fid)

        a._save_openai_vector_store_file_contents = _save_then_detach

        result = await a.openai_attach_file_to_vector_store(store_id, OpenAIAttachFileRequest(file_id="file-1"))

        assert result.status == "cancelled"
        a.delete_chunks.assert_awaited_once()
        assert (await a.openai_list_files_in_vector_store(store_id)).data == []
        assert await self._rows(metadata_store, TABLE_VECTOR_STORE_FILES, store_id) == []
        assert await self._rows(metadata_store, TABLE_VECTOR_STORE_FILE_CONTENTS, store_id) == []

    async def test_concurrent_attach_does_not_clobber_newer_attach_or_delete_its_chunks(self, workers, metadata_store):
        a, b = workers
        store_id = await self._create_store(a)

        # Pre-seed stale extra chunk row from an interrupted earlier attempt so retry prunes it.
        await a._save_openai_vector_store_file(
            store_id,
            "file-1",
            {
                "id": "file-1",
                "object": "vector_store.file",
                "usage_bytes": 0,
                "created_at": 1,
                "vector_store_id": store_id,
                "status": "in_progress",
                "chunking_strategy": {"type": "auto"},
            },
            [
                {"content": "stale 0", "metadata": {"document_id": "file-1"}},
                {"content": "stale 1", "metadata": {"document_id": "file-1"}},
            ],
        )

        inserting, release = asyncio.Event(), asyncio.Event()

        async def _held_insert(request):
            inserting.set()
            await release.wait()

        a.insert_chunks = AsyncMock(side_effect=_held_insert)
        a.delete_chunks = AsyncMock()

        attach_old = asyncio.create_task(
            a.openai_attach_file_to_vector_store(store_id, OpenAIAttachFileRequest(file_id="file-1"))
        )
        await inserting.wait()

        # Newer attach on worker b takes over the in_progress file and finishes with 1 chunk.
        result_new = await b.openai_attach_file_to_vector_store(store_id, OpenAIAttachFileRequest(file_id="file-1"))
        assert result_new.status == "completed"

        release.set()
        result_old = await attach_old

        assert result_old.status == "cancelled"
        a.delete_chunks.assert_not_awaited()
        stored = await b.openai_retrieve_vector_store_file(store_id, "file-1")
        assert stored.status == "completed"
        content_rows = await self._rows(metadata_store, TABLE_VECTOR_STORE_FILE_CONTENTS, store_id)
        assert len(content_rows) == 1

    async def test_cancelled_attach_cleans_up_in_progress_row(self, workers, metadata_store):
        a, _ = workers
        store_id = await self._create_store(a)
        inserting = asyncio.Event()

        async def _block_in_insert(request):
            inserting.set()
            await asyncio.Future()

        a.insert_chunks = AsyncMock(side_effect=_block_in_insert)
        a.delete_chunks = AsyncMock()

        attach = asyncio.create_task(
            a.openai_attach_file_to_vector_store(store_id, OpenAIAttachFileRequest(file_id="file-1"))
        )
        await inserting.wait()
        attach.cancel()
        with pytest.raises(asyncio.CancelledError):
            await attach

        a.delete_chunks.assert_awaited_once()
        assert (await a.openai_list_files_in_vector_store(store_id)).data == []
        assert await self._rows(metadata_store, TABLE_VECTOR_STORE_FILES, store_id) == []
        assert await self._rows(metadata_store, TABLE_VECTOR_STORE_FILE_CONTENTS, store_id) == []

    async def test_store_owner_can_manage_files_attached_by_another_user_without_reading_chunks_on_store_delete(
        self, workers, metadata_store
    ):
        a, b = workers
        alice_initial = User(principal="alice", attributes={"teams": ["alpha"]})
        bob = User(principal="bob", attributes={"teams": ["alpha"]})
        # Alice still owns the store, even without the shared team attribute.
        alice_later = User(principal="alice", attributes={"teams": ["other"]})

        with patch("ogx.core.storage.sqlstore.authorized_sqlstore.get_authenticated_user") as mock_user:
            mock_user.return_value = alice_initial
            store_id = await self._create_store(a)

            mock_user.return_value = bob
            await b.openai_attach_file_to_vector_store(store_id, OpenAIAttachFileRequest(file_id="file-1"))
            await b.openai_attach_file_to_vector_store(store_id, OpenAIAttachFileRequest(file_id="file-2"))

            mock_user.return_value = alice_later
            updated = await a.openai_update_vector_store_file(
                store_id, "file-1", OpenAIUpdateVectorStoreFileRequest(attributes={"reviewed": True})
            )
            assert updated.attributes == {"reviewed": True}

            deleted_file = await a.openai_delete_vector_store_file(store_id, "file-1")
            assert deleted_file.deleted is True

            real_fetch_all = metadata_store.sql_store.fetch_all
            fetch_all_spy = AsyncMock(side_effect=real_fetch_all)
            with patch.object(metadata_store.sql_store, "fetch_all", fetch_all_spy):
                deleted_store = await a.openai_delete_vector_store(store_id)

            assert deleted_store.deleted is True
            assert not any(
                call.kwargs.get("table") == TABLE_VECTOR_STORE_FILE_CONTENTS for call in fetch_all_spy.await_args_list
            )
            assert await self._rows(metadata_store, TABLE_VECTOR_STORE_FILES, store_id) == []
            assert await self._rows(metadata_store, TABLE_VECTOR_STORE_FILE_CONTENTS, store_id) == []
