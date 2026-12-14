# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""
Unit tests for the shared bedrock boto client helpers.

Covers the typed client construction in create_bedrock_client and the
refreshable credentials wiring in RefreshableBotoSession.refreshable_session.
"""

from unittest.mock import MagicMock, patch

import pytest
from botocore.client import BaseClient
from botocore.credentials import RefreshableCredentials
from pydantic import SecretStr

from ogx.providers.utils.bedrock.client import create_bedrock_client
from ogx.providers.utils.bedrock.config import BedrockBaseConfig
from ogx.providers.utils.bedrock.refreshable_boto_session import RefreshableBotoSession


def _static_key_config() -> BedrockBaseConfig:
    return BedrockBaseConfig(
        aws_access_key_id=SecretStr("test-access-key"),
        aws_secret_access_key=SecretStr("test-secret-key"),
        region_name="us-east-2",
    )


def test_create_bedrock_client_with_static_credentials_uses_default_service():
    client = create_bedrock_client(_static_key_config())

    assert isinstance(client, BaseClient)


def test_create_bedrock_client_with_static_credentials_accepts_bedrock_service():
    client = create_bedrock_client(_static_key_config(), "bedrock")

    assert isinstance(client, BaseClient)


def test_refreshable_session_wraps_refreshable_credentials(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test-access-key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-secret-key")

    session = RefreshableBotoSession(region_name="us-east-2", session_ttl=3600).refreshable_session()
    credentials = session.get_credentials()

    assert isinstance(credentials, RefreshableCredentials)


def test_create_bedrock_client_with_role_arn_uses_refreshable_session():
    """The role-assumption path delegates to RefreshableBotoSession and passes source creds through."""
    config = BedrockBaseConfig(
        aws_access_key_id=SecretStr("source-access-key"),
        aws_secret_access_key=SecretStr("source-secret-key"),
        aws_role_arn="arn:aws:iam::123456789012:role/test-role",
        region_name="us-east-2",
    )
    fake_session = MagicMock()

    with patch("ogx.providers.utils.bedrock.client.RefreshableBotoSession") as mock_session_cls:
        mock_session_cls.return_value.refreshable_session.return_value = fake_session
        client = create_bedrock_client(config)

    assert client is fake_session.client.return_value
    kwargs = mock_session_cls.call_args.kwargs
    assert kwargs["sts_arn"] == "arn:aws:iam::123456789012:role/test-role"
    assert kwargs["aws_access_key_id"] == "source-access-key"
    assert kwargs["aws_secret_access_key"] == "source-secret-key"
