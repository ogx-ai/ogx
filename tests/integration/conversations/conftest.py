# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""Pytest fixtures for conversation tests."""

# Import fixtures from common module to make them available in this test directory
from tests.integration.fixtures.common import (  # noqa: F401
    ogx_client,
    openai_client,
    require_server,
)

# Item-id semantics fixtures and divergence-marker hook (see the fixtures module)
from tests.integration.fixtures.item_id_semantics import (  # noqa: F401
    conversation_registry,
    id_sem_client,
    pytest_collection_modifyitems,
)
