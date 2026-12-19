# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

import os

import pytest

# Import fixtures from common module to make them available in this test directory
from tests.integration.fixtures.common import (  # noqa: F401
    openai_client,
)
from tests.integration.fixtures.thinking_off import is_library_client


def pytest_configure(config):
    """Disable stderr pipe to prevent Rich logging from blocking on buffer saturation.

    When tests intentionally trigger errors, the server writes extensive error logs to stderr.
    Since stderr is piped to a subprocess buffer with limited pre-allocated memory, the buffer
    can fill up and cause the server's logging calls to block, making the server unresponsive.
    Most tests don't need to inspect server logs, so disabling the pipe prevents this deadlock.

    This runs before any fixtures, ensuring the server starts with stderr disabled.
    """
    os.environ["OGX_TEST_LOG_STDERR"] = "0"


@pytest.fixture
def responses_client(compat_client):
    """Provide a client for responses tests, skipping library client mode."""
    if is_library_client(compat_client):
        pytest.skip("Responses API tests are not supported in library client mode")
    return compat_client


@pytest.fixture
def responses_client_with_prompts(responses_client, mock_sentinel):
    """Skip clients without Prompts API support or setups without the echo mock.

    The prompt tests assert on the mock backend's echo of the expanded system
    message, which only the mock setup produces.
    """
    if mock_sentinel is None:
        pytest.skip("Prompt echo tests require the mock setup")
    if not hasattr(responses_client, "prompts"):
        client_type = type(responses_client).__name__
        client_module = type(responses_client).__module__
        pytest.skip(f"Client does not support Prompts API: {client_module}.{client_type}")
    return responses_client
