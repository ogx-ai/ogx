# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from ogx.core.storage.datatypes import KVStoreReference
from ogx.providers.remote.vector_io.chroma import chroma as chroma_module
from ogx.providers.remote.vector_io.chroma.chroma import ChromaIndex, ChromaVectorIOAdapter
from ogx.providers.remote.vector_io.chroma.config import ChromaVectorIOConfig


def _make_index() -> tuple[ChromaIndex, MagicMock]:
    client = MagicMock()
    collection = MagicMock()
    return ChromaIndex(client=client, collection=collection), collection


def _make_adapter(config: ChromaVectorIOConfig) -> ChromaVectorIOAdapter:
    return ChromaVectorIOAdapter(config=config, inference_api=MagicMock(), files_api=None)


# ---------------------------------------------------------------------------
# query_keyword / query_hybrid accept the supertype's filters parameter and
# reject native filtering, matching query_vector's existing behavior.
# ---------------------------------------------------------------------------


async def test_query_keyword_rejects_filters():
    index, _ = _make_index()
    with pytest.raises(NotImplementedError, match="does not yet support native filtering"):
        await index.query_keyword("hello", 1, 0.0, filters={"$contains": "x"})


async def test_query_hybrid_rejects_filters():
    index, _ = _make_index()
    with pytest.raises(NotImplementedError, match="does not yet support native filtering"):
        await index.query_hybrid(np.array([0.1, 0.2]), "hello", 1, 0.0, "rrf", filters={"$contains": "x"})


# ---------------------------------------------------------------------------
# initialize() guards: the remote config's url is optional in the schema, so
# a missing/unparsable url must fail with a clean error instead of an
# AttributeError on url.rstrip() / None host/port being passed to the client.
# ---------------------------------------------------------------------------


async def test_initialize_rejects_null_url(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(chroma_module, "kvstore_impl", AsyncMock())
    config = ChromaVectorIOConfig(url=None, persistence=KVStoreReference(backend="kv_default", namespace="ns"))
    adapter = _make_adapter(config)

    with pytest.raises(ValueError, match="url is required"):
        await adapter.initialize()


async def test_initialize_rejects_url_without_host(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(chroma_module, "kvstore_impl", AsyncMock())
    config = ChromaVectorIOConfig(url="http://", persistence=KVStoreReference(backend="kv_default", namespace="ns"))
    adapter = _make_adapter(config)

    with pytest.raises(ValueError, match="url must include a host"):
        await adapter.initialize()


async def test_initialize_defaults_missing_port_to_8000(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(chroma_module, "kvstore_impl", AsyncMock())
    mock_http_client = AsyncMock(name="AsyncHttpClient")
    monkeypatch.setattr(chroma_module.chromadb, "AsyncHttpClient", mock_http_client)
    config = ChromaVectorIOConfig(
        url="http://localhost", persistence=KVStoreReference(backend="kv_default", namespace="ns")
    )
    adapter = _make_adapter(config)
    monkeypatch.setattr(adapter, "initialize_openai_vector_stores", AsyncMock())

    await adapter.initialize()

    mock_http_client.assert_awaited_once_with(host="localhost", port=8000)


async def test_initialize_passes_explicit_port(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(chroma_module, "kvstore_impl", AsyncMock())
    mock_http_client = AsyncMock(name="AsyncHttpClient")
    monkeypatch.setattr(chroma_module.chromadb, "AsyncHttpClient", mock_http_client)
    config = ChromaVectorIOConfig(
        url="http://localhost:9000", persistence=KVStoreReference(backend="kv_default", namespace="ns")
    )
    adapter = _make_adapter(config)
    monkeypatch.setattr(adapter, "initialize_openai_vector_stores", AsyncMock())

    await adapter.initialize()

    mock_http_client.assert_awaited_once_with(host="localhost", port=9000)


def test_client_accessor_raises_before_initialize():
    config = ChromaVectorIOConfig(
        url="http://localhost:8000", persistence=KVStoreReference(backend="kv_default", namespace="ns")
    )
    adapter = _make_adapter(config)

    with pytest.raises(RuntimeError, match="Chroma client not initialized"):
        adapter._client()
