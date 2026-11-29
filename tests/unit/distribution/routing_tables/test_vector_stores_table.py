# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""Unit tests for VectorStoresRoutingTable."""

from unittest.mock import Mock

import pytest

from ogx.core.routing_tables.vector_stores import VectorStoresRoutingTable


def _make_table():
    return VectorStoresRoutingTable(
        impls_by_provider_id={"test-provider": Mock()},
        dist_registry=Mock(),
        policy=[],
    )


async def test_register_vector_store_requires_embedding_model():
    """A vector store cannot be registered without an embedding model."""
    table = _make_table()
    with pytest.raises(ValueError, match="embedding_model is required"):
        await table.register_vector_store(vector_store_id="vs_1")
