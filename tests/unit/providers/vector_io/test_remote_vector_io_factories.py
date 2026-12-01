# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

from unittest.mock import AsyncMock, MagicMock, patch

from ogx.core.storage.datatypes import KVStoreReference
from ogx.providers.remote.vector_io.chroma import get_adapter_impl as get_chroma_adapter_impl
from ogx.providers.remote.vector_io.chroma.chroma import ChromaVectorIOAdapter
from ogx.providers.remote.vector_io.chroma.config import ChromaVectorIOConfig
from ogx.providers.remote.vector_io.elasticsearch import get_adapter_impl as get_elasticsearch_adapter_impl
from ogx.providers.remote.vector_io.elasticsearch.config import ElasticsearchVectorIOConfig
from ogx.providers.remote.vector_io.elasticsearch.elasticsearch import ElasticsearchVectorIOAdapter
from ogx.providers.remote.vector_io.milvus import get_adapter_impl as get_milvus_adapter_impl
from ogx.providers.remote.vector_io.milvus.config import MilvusVectorIOConfig
from ogx.providers.remote.vector_io.milvus.milvus import MilvusVectorIOAdapter
from ogx.providers.remote.vector_io.pgvector import get_adapter_impl as get_pgvector_adapter_impl
from ogx.providers.remote.vector_io.pgvector.config import PGVectorVectorIOConfig
from ogx.providers.remote.vector_io.pgvector.pgvector import PGVectorVectorIOAdapter
from ogx.providers.remote.vector_io.qdrant import get_adapter_impl as get_qdrant_adapter_impl
from ogx.providers.remote.vector_io.qdrant.config import QdrantVectorIOConfig
from ogx.providers.remote.vector_io.qdrant.qdrant import QdrantVectorIOAdapter
from ogx.providers.remote.vector_io.weaviate import get_adapter_impl as get_weaviate_adapter_impl
from ogx.providers.remote.vector_io.weaviate.config import WeaviateVectorIOConfig
from ogx.providers.remote.vector_io.weaviate.weaviate import WeaviateVectorIOAdapter
from ogx_api import Api


def _kvstore(namespace: str) -> KVStoreReference:
    return KVStoreReference(backend="kv_default", namespace=namespace)


async def test_chroma_factory_returns_initialized_adapter():
    config = ChromaVectorIOConfig(url="http://localhost:8000", persistence=_kvstore("vector_io::chroma_test"))
    inference_api = MagicMock()
    deps = {Api.inference: inference_api}
    with patch.object(ChromaVectorIOAdapter, "initialize", new_callable=AsyncMock) as mock_initialize:
        impl = await get_chroma_adapter_impl(config, deps)
    assert isinstance(impl, ChromaVectorIOAdapter)
    assert impl.inference_api is inference_api
    mock_initialize.assert_awaited_once()


async def test_elasticsearch_factory_returns_initialized_adapter():
    config = ElasticsearchVectorIOConfig(
        elasticsearch_url="http://localhost:9200", persistence=_kvstore("vector_io::elasticsearch_test")
    )
    inference_api = MagicMock()
    deps = {Api.inference: inference_api}
    with patch.object(ElasticsearchVectorIOAdapter, "initialize", new_callable=AsyncMock) as mock_initialize:
        impl = await get_elasticsearch_adapter_impl(config, deps)
    assert isinstance(impl, ElasticsearchVectorIOAdapter)
    assert impl.inference_api is inference_api
    mock_initialize.assert_awaited_once()


async def test_milvus_factory_returns_initialized_adapter():
    config = MilvusVectorIOConfig(
        uri="http://localhost:19530", token=None, persistence=_kvstore("vector_io::milvus_test")
    )
    inference_api = MagicMock()
    deps = {Api.inference: inference_api}
    with patch.object(MilvusVectorIOAdapter, "initialize", new_callable=AsyncMock) as mock_initialize:
        impl = await get_milvus_adapter_impl(config, deps)
    assert isinstance(impl, MilvusVectorIOAdapter)
    assert impl.inference_api is inference_api
    mock_initialize.assert_awaited_once()


async def test_pgvector_factory_returns_initialized_adapter():
    config = PGVectorVectorIOConfig(persistence=_kvstore("vector_io::pgvector_test"))
    inference_api = MagicMock()
    deps = {Api.inference: inference_api}
    with patch.object(PGVectorVectorIOAdapter, "initialize", new_callable=AsyncMock) as mock_initialize:
        impl = await get_pgvector_adapter_impl(config, deps)
    assert isinstance(impl, PGVectorVectorIOAdapter)
    assert impl.inference_api is inference_api
    mock_initialize.assert_awaited_once()


async def test_qdrant_factory_returns_initialized_adapter():
    config = QdrantVectorIOConfig(url="http://localhost:6333", persistence=_kvstore("vector_io::qdrant_test"))
    inference_api = MagicMock()
    deps = {Api.inference: inference_api}
    with patch.object(QdrantVectorIOAdapter, "initialize", new_callable=AsyncMock) as mock_initialize:
        impl = await get_qdrant_adapter_impl(config, deps)
    assert isinstance(impl, QdrantVectorIOAdapter)
    assert impl.inference_api is inference_api
    mock_initialize.assert_awaited_once()


async def test_weaviate_factory_returns_initialized_adapter():
    config = WeaviateVectorIOConfig(
        weaviate_cluster_url="http://localhost:8080", persistence=_kvstore("vector_io::weaviate_test")
    )
    inference_api = MagicMock()
    deps = {Api.inference: inference_api}
    with patch.object(WeaviateVectorIOAdapter, "initialize", new_callable=AsyncMock) as mock_initialize:
        impl = await get_weaviate_adapter_impl(config, deps)
    assert isinstance(impl, WeaviateVectorIOAdapter)
    assert impl.inference_api is inference_api
    mock_initialize.assert_awaited_once()
