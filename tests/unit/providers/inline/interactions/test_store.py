# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""Unit tests for the real InteractionsStore SQL roundtrip and value narrowing.

The provider-level tests mock ``store`` wholesale; these exercise the actual
``InteractionsStore`` methods against a sqlite backend, including the
narrowing path where a stored ``interaction_data`` is not a dict.
"""

import tempfile
from pathlib import Path

import pytest
from sqlalchemy import text

from ogx.core.access_control.access_control import default_policy
from ogx.core.storage.datatypes import SqliteSqlStoreConfig, SqlStoreReference
from ogx.core.storage.sqlstore.sqlstore import register_sqlstore_backends
from ogx.providers.utils.interactions.interactions_store import InteractionsStore


@pytest.fixture
async def store():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "interactions.db"
        backend_name = "sql_interactions_test"
        register_sqlstore_backends({backend_name: SqliteSqlStoreConfig(db_path=str(db_path))})
        store = InteractionsStore(SqlStoreReference(backend=backend_name, table_name="interactions"), default_policy())
        await store.initialize()
        yield store
        await store.shutdown()


async def test_get_interaction_roundtrip(store):
    """A stored interaction's messages and output come back unchanged."""
    messages = [{"role": "user", "parts": [{"text": "hi"}]}]
    await store.store_interaction("interaction-1", 1234, "model-x", messages, "hello!")

    data = await store.get_interaction("interaction-1")
    assert data == {
        "messages": messages,
        "output_text": "hello!",
    }


async def test_get_interaction_missing_returns_none(store):
    assert await store.get_interaction("interaction-missing") is None


async def test_get_interaction_corrupted_data_returns_none(store):
    """A stored interaction_data that is not a JSON object is reported as missing."""
    await store.store_interaction("interaction-1", 1234, "model-x", [{"role": "user"}], "out")

    # A valid-JSON list decodes to a list, not a dict, on read.
    raw = store.sql_store.sql_store
    await raw._ensure_engine()
    async with raw._engine.connect() as conn:
        await conn.execute(
            text("UPDATE interactions SET interaction_data = :v WHERE id = :id"),
            {"v": '["a", "b"]', "id": "interaction-1"},
        )
        await conn.commit()

    assert await store.get_interaction("interaction-1") is None
