# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""Files providers must store metadata in the configured SqlStoreReference.table_name."""

import sqlite3
from pathlib import Path
from uuid import uuid4

from moto import mock_aws

from ogx.core.access_control.access_control import default_policy
from ogx.core.storage.datatypes import SqliteSqlStoreConfig, SqlStoreReference
from ogx.core.storage.sqlstore.sqlstore import register_sqlstore_backends
from ogx.providers.inline.files.localfs import LocalfsFilesImpl, LocalfsFilesImplConfig
from ogx.providers.remote.files.openai import OpenAIFilesImplConfig
from ogx.providers.remote.files.openai import get_adapter_impl as get_openai_files_impl
from ogx.providers.remote.files.s3 import S3FilesImplConfig
from ogx.providers.remote.files.s3 import get_adapter_impl as get_s3_files_impl
from ogx_api import OpenAIFilePurpose
from ogx_api.files.models import ListFilesRequest, RetrieveFileRequest, UploadFileRequest

CONFIGURED_TABLE = "my_custom_table"
HARD_CODED_TABLE = "openai_files"


class FakeUpload:
    filename = "hello.txt"
    content_type = "text/plain"

    async def read(self) -> bytes:
        return b"hello"


def _user_tables(db_path: Path) -> list[str]:
    with sqlite3.connect(db_path) as connection:
        return [
            name
            for (name,) in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
        ]


def _ids_in_table(db_path: Path, table: str) -> list[str]:
    quoted = table.replace('"', '""')
    with sqlite3.connect(db_path) as connection:
        return [row[0] for row in connection.execute(f'SELECT id FROM "{quoted}"')]


def _register_backend(tmp_path: Path) -> tuple[str, Path]:
    db_path = tmp_path / "repro.db"
    backend = f"sql_files_table_name_{uuid4().hex}"
    register_sqlstore_backends({backend: SqliteSqlStoreConfig(db_path=db_path.as_posix())})
    return backend, db_path


async def test_localfs_uses_configured_metadata_table_name(tmp_path: Path) -> None:
    backend, db_path = _register_backend(tmp_path)
    config = LocalfsFilesImplConfig(
        storage_dir=(tmp_path / "files").as_posix(),
        metadata_store=SqlStoreReference(backend=backend, table_name=CONFIGURED_TABLE),
    )
    provider = LocalfsFilesImpl(config, default_policy())
    await provider.initialize()
    uploaded = await provider.openai_upload_file(
        request=UploadFileRequest(purpose=OpenAIFilePurpose.ASSISTANTS),
        file=FakeUpload(),
    )

    tables = _user_tables(db_path)
    assert CONFIGURED_TABLE in tables
    assert HARD_CODED_TABLE not in tables
    assert uploaded.id in _ids_in_table(db_path, CONFIGURED_TABLE)

    retrieved = await provider.openai_retrieve_file(request=RetrieveFileRequest(file_id=uploaded.id))
    assert retrieved.id == uploaded.id
    await provider.shutdown()


async def test_s3_uses_configured_metadata_table_name(tmp_path: Path) -> None:
    backend, db_path = _register_backend(tmp_path)
    config = S3FilesImplConfig(
        bucket_name=f"test-bucket-{tmp_path.name}",
        region="us-east-1",
        auto_create_bucket=True,
        metadata_store=SqlStoreReference(backend=backend, table_name=CONFIGURED_TABLE),
    )
    with mock_aws():
        provider = await get_s3_files_impl(config, {})
        uploaded = await provider.openai_upload_file(
            request=UploadFileRequest(purpose=OpenAIFilePurpose.ASSISTANTS),
            file=FakeUpload(),
        )

        tables = _user_tables(db_path)
        assert CONFIGURED_TABLE in tables
        assert HARD_CODED_TABLE not in tables
        assert uploaded.id in _ids_in_table(db_path, CONFIGURED_TABLE)

        retrieved = await provider.openai_retrieve_file(request=RetrieveFileRequest(file_id=uploaded.id))
        assert retrieved.id == uploaded.id
        await provider.shutdown()


async def test_openai_files_uses_configured_metadata_table_name(tmp_path: Path) -> None:
    backend, db_path = _register_backend(tmp_path)
    config = OpenAIFilesImplConfig(
        api_key="sk-test",
        metadata_store=SqlStoreReference(backend=backend, table_name=CONFIGURED_TABLE),
    )
    provider = await get_openai_files_impl(config, {})
    # list_files hits the metadata store without calling the OpenAI API
    listed = await provider.openai_list_files(request=ListFilesRequest())
    assert listed.data == []

    tables = _user_tables(db_path)
    assert CONFIGURED_TABLE in tables
    assert HARD_CODED_TABLE not in tables
    await provider.shutdown()
