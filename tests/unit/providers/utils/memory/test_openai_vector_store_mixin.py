# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import ValidationError

from ogx.core.access_control.datatypes import Action
from ogx.core.datatypes import TenancyConfig, TenancyMode
from ogx.core.storage.sqlstore.authorized_sqlstore import set_default_tenancy_config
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
    OpenAIUpdateVectorStoreRequest,
    VectorStoreChunkingStrategyAuto,
    VectorStoreNotFoundError,
)
from ogx_api.vector_io.models import Chunk, ChunkMetadata, OpenAIAttachFileRequest, OpenAIUpdateVectorStoreFileRequest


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
        kv = AsyncMock()
        kv.set = AsyncMock()
        kv.get = AsyncMock(return_value=None)
        return kv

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
        store_info = _make_store_info()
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
        assert mixin.openai_vector_stores[vector_store_id]["usage_bytes"] == expected_bytes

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
        store_info = _make_store_info()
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
        assert mixin.openai_vector_stores[vector_store_id]["usage_bytes"] == 0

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

    def _make_kvstore(self, data: dict[str, str]) -> AsyncMock:
        """Build a mock KVStore populated with the given key-value pairs."""
        kv = AsyncMock()

        async def _set(key: str, value: str, expiration=None) -> None:
            data[key] = value

        kv.set = AsyncMock(side_effect=_set)
        kv.get = AsyncMock(side_effect=lambda key: data.get(key))

        def _values_in_range(start: str, end: str) -> list[str]:
            return [v for k, v in sorted(data.items()) if start <= k < end]

        def _keys_in_range(start: str, end: str) -> list[str]:
            return [k for k in sorted(data.keys()) if start <= k < end]

        kv.values_in_range = AsyncMock(side_effect=_values_in_range)
        kv.keys_in_range = AsyncMock(side_effect=_keys_in_range)
        return kv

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

        kvstore = self._make_kvstore(kv_data)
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

            kvstore = self._make_kvstore(kv_data)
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
            kvstore = self._make_kvstore({f"{OPENAI_VECTOR_STORES_PREFIX}vs_abc": json.dumps({"id": "vs_abc"})})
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
        kvstore = self._make_kvstore(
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
        kvstore = self._make_kvstore({})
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

        kvstore = self._make_kvstore(kv_data)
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

        kvstore = self._make_kvstore(kv_data)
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
        store_info["file_ids"] = ["file_1"]
        store_info["file_counts"] = {
            "total": 1,
            "completed": 1,
            "cancelled": 0,
            "failed": 0,
            "in_progress": 0,
        }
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
        assert mixin.openai_vector_stores["vs_allowed"]["file_ids"] == []
        metadata_store.delete.assert_awaited()
        metadata_store.upsert.assert_awaited()

    @pytest.mark.parametrize(
        ("store_usage_bytes", "file_usage_bytes", "expected_usage_bytes"),
        [
            pytest.param(150, 100, 50, id="decrements_by_files_usage_bytes"),
            pytest.param(20, 100, 0, id="clamps_at_zero_when_store_total_is_stale"),
        ],
    )
    async def test_delete_vector_store_file_decrements_usage_bytes(
        self, store_usage_bytes, file_usage_bytes, expected_usage_bytes
    ):
        """Deleting a file must give back its share of the store's usage_bytes, without going
        negative if the store's total was ever undercounted (#6542, #6550)."""
        store_info = _make_full_store_info("vs_allowed", "allowed")
        store_info["file_ids"] = ["file_1"]
        store_info["usage_bytes"] = store_usage_bytes
        store_info["file_counts"] = {
            "total": 1,
            "completed": 1,
            "cancelled": 0,
            "failed": 0,
            "in_progress": 0,
        }
        file_info = {
            "id": "file_1",
            "object": "vector_store.file",
            "usage_bytes": file_usage_bytes,
            "created_at": 1,
            "vector_store_id": "vs_allowed",
            "status": "completed",
            "chunking_strategy": {"type": "auto"},
        }

        async def _fetch_one(table, where, action=Action.READ):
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
        metadata_store.delete = AsyncMock()
        metadata_store.upsert = AsyncMock()

        mixin = MockVectorStoreMixin(
            inference_api=AsyncMock(),
            files_api=AsyncMock(),
            metadata_store=metadata_store,
        )

        await mixin.openai_delete_vector_store_file("vs_allowed", "file_1")

        # In-memory cache reflects the new total...
        assert mixin.openai_vector_stores["vs_allowed"]["usage_bytes"] == expected_usage_bytes
        # ...and so does what was actually persisted, not just the in-memory copy.
        persisted = metadata_store.upsert.await_args.kwargs["data"]["store_data"]
        assert persisted["usage_bytes"] == expected_usage_bytes

    async def test_initialize_succeeds_when_policy_and_metadata_store_set(self):
        metadata_store = MagicMock()
        metadata_store.create_table = AsyncMock()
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


class TestVectorStoreFileDeletionRace:
    @staticmethod
    def _file_info(file_id: str) -> dict:
        return {
            "id": file_id,
            "usage_bytes": 1,
            "created_at": 1,
            "vector_store_id": "vs_1",
            "status": "completed",
            "chunking_strategy": {"type": "auto"},
        }

    @staticmethod
    def _mixin() -> MockVectorStoreMixin:
        mixin = MockVectorStoreMixin(inference_api=AsyncMock(), files_api=AsyncMock(), kvstore=AsyncMock())
        store = _make_full_store_info("vs_1", "store")
        store["file_ids"] = ["file_deleted", "file_healthy"]
        store["file_counts"].update(total=2, completed=2)
        store["usage_bytes"] = 2
        mixin.openai_vector_stores["vs_1"] = store
        return mixin

    async def test_list_skips_missing_metadata_and_keeps_healthy_files(self):
        mixin = self._mixin()
        mixin._load_openai_vector_store_file = AsyncMock(
            side_effect=lambda store_id, file_id: {} if file_id == "file_deleted" else self._file_info(file_id)
        )

        with patch("ogx.providers.utils.memory.openai_vector_store_mixin.logger") as logger:
            response = await mixin.openai_list_files_in_vector_store("vs_1")

        assert [file.id for file in response.data] == ["file_healthy"]
        logger.warning.assert_called_once_with(
            "Vector store file metadata is missing, skipping", vector_store_id="vs_1", file_id="file_deleted"
        )

    async def test_list_returns_empty_page_when_all_metadata_is_missing(self):
        mixin = self._mixin()
        mixin._load_openai_vector_store_file = AsyncMock(return_value={})

        response = await mixin.openai_list_files_in_vector_store("vs_1")

        assert response.data == []
        assert response.has_more is False
        assert response.first_id == response.last_id == ""

    async def test_list_with_snapshot_taken_before_concurrent_delete(self):
        mixin = self._mixin()
        files = {file_id: self._file_info(file_id) for file_id in ["file_deleted", "file_healthy"]}
        list_started = asyncio.Event()
        resume_list = asyncio.Event()
        listing_task = None

        async def load_file(store_id, file_id):
            if asyncio.current_task() is listing_task and file_id == "file_deleted":
                list_started.set()
                await resume_list.wait()
            return files.get(file_id, {})

        async def delete_file(store_id, file_id):
            del files[file_id]

        mixin._load_openai_vector_store_file = AsyncMock(side_effect=load_file)
        mixin._load_openai_vector_store_file_contents = AsyncMock(return_value=[])
        mixin._delete_openai_vector_store_file_from_storage = AsyncMock(side_effect=delete_file)
        mixin._save_openai_vector_store = AsyncMock()

        listing_task = asyncio.create_task(mixin.openai_list_files_in_vector_store("vs_1"))
        try:
            await asyncio.wait_for(list_started.wait(), timeout=5)
            await mixin.openai_delete_vector_store_file("vs_1", "file_deleted")
            resume_list.set()
            response = await asyncio.wait_for(listing_task, timeout=5)
        finally:
            if not listing_task.done():
                listing_task.cancel()
                await asyncio.gather(listing_task, return_exceptions=True)

        assert [file.id for file in response.data] == ["file_healthy"]
        assert mixin.openai_vector_stores["vs_1"]["file_ids"] == ["file_healthy"]

    async def test_list_while_deleted_file_still_in_store_metadata(self):
        mixin = self._mixin()
        files = {file_id: self._file_info(file_id) for file_id in ["file_deleted", "file_healthy"]}
        metadata_deleted = asyncio.Event()

        async def delete_file(store_id, file_id):
            del files[file_id]
            metadata_deleted.set()

        mixin._load_openai_vector_store_file = AsyncMock(side_effect=lambda store_id, file_id: files.get(file_id, {}))
        mixin._load_openai_vector_store_file_contents = AsyncMock(return_value=[])
        mixin._delete_openai_vector_store_file_from_storage = AsyncMock(side_effect=delete_file)
        mixin._save_openai_vector_store = AsyncMock()

        deletion_task = None
        try:
            async with mixin._get_vector_store_lock("vs_1"):
                deletion_task = asyncio.create_task(mixin.openai_delete_vector_store_file("vs_1", "file_deleted"))
                await asyncio.wait_for(metadata_deleted.wait(), timeout=5)
                response = await mixin.openai_list_files_in_vector_store("vs_1")
                assert [file.id for file in response.data] == ["file_healthy"]

            await asyncio.wait_for(deletion_task, timeout=5)
        finally:
            if deletion_task is not None and not deletion_task.done():
                deletion_task.cancel()
                await asyncio.gather(deletion_task, return_exceptions=True)

    @pytest.mark.parametrize("operation", ["retrieve", "update", "delete", "attach"])
    async def test_missing_metadata_reports_file_not_found(self, operation):
        mixin = self._mixin()
        mixin._load_openai_vector_store_file = AsyncMock(return_value={})
        mixin._update_openai_vector_store_file = AsyncMock()
        mixin._delete_openai_vector_store_file_from_storage = AsyncMock()

        with pytest.raises(ValueError, match="File file_deleted not found in vector store vs_1"):
            if operation == "retrieve":
                await mixin.openai_retrieve_vector_store_file("vs_1", "file_deleted")
            elif operation == "update":
                await mixin.openai_update_vector_store_file(
                    "vs_1", "file_deleted", OpenAIUpdateVectorStoreFileRequest(attributes={"key": "value"})
                )
            elif operation == "delete":
                await mixin.openai_delete_vector_store_file("vs_1", "file_deleted")
            else:
                await mixin.openai_attach_file_to_vector_store("vs_1", OpenAIAttachFileRequest(file_id="file_deleted"))

        mixin._update_openai_vector_store_file.assert_not_awaited()
        mixin._delete_openai_vector_store_file_from_storage.assert_not_awaited()

    async def test_list_propagates_storage_errors(self):
        mixin = self._mixin()
        mixin._load_openai_vector_store_file = AsyncMock(side_effect=RuntimeError("storage unavailable"))

        with pytest.raises(RuntimeError, match="storage unavailable"):
            await mixin.openai_list_files_in_vector_store("vs_1")

    async def test_list_does_not_hide_invalid_metadata(self):
        mixin = self._mixin()
        mixin._load_openai_vector_store_file = AsyncMock(return_value={"id": "file_deleted"})

        with pytest.raises(ValidationError):
            await mixin.openai_list_files_in_vector_store("vs_1")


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
        mixin = MockVectorStoreMixin(inference_api=AsyncMock(), files_api=AsyncMock())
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
        mixin.openai_vector_stores["vs_1"] = {"id": "vs_1", "file_ids": file_ids}
        mixin._load_openai_vector_store_file = AsyncMock(side_effect=lambda store_id, file_id: files[file_id])

        previous_page = await mixin.openai_list_files_in_vector_store(
            vector_store_id="vs_1", limit=2, order="desc", before="file_2"
        )
        assert [file.id for file in previous_page.data] == ["file_4", "file_3"]
        assert previous_page.has_more is True
