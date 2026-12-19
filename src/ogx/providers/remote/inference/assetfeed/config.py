# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

import os
from typing import Any

from pydantic import BaseModel, Field, HttpUrl, SecretStr

from ogx.providers.utils.inference.model_registry import RemoteInferenceProviderConfig
from ogx_api import json_schema_type

DEFAULT_BASE_URL = "https://api.assetfeed.com/api/v1/models"


class AssetFeedProviderDataValidator(BaseModel):
    """Validates provider-specific request data for AssetFeed inference."""

    assetfeed_api_key: SecretStr | None = Field(
        default=None,
        description="API key for AssetFeed models",
    )


@json_schema_type
class AssetFeedImplConfig(RemoteInferenceProviderConfig):
    """Configuration for the AssetFeed inference provider.

    Embeddings (`assetfeed/assetfeed-embed-v1`) and OCR (`assetfeed/assetfeed-ocr-v1`).
    The chat completions endpoint is OCR only: send images and get the recognized text
    back. The text prompt is ignored and streaming is not supported. There is no general
    chat model, and the legacy completions endpoint is not available.
    """

    base_url: HttpUrl | None = Field(
        default=HttpUrl(os.environ.get("ASSETFEED_BASE_URL", DEFAULT_BASE_URL)),
        description="Base URL for the AssetFeed models API",
    )

    @classmethod
    def sample_run_config(cls, api_key: str = "${env.ASSETFEED_API_KEY:=}", **kwargs) -> dict[str, Any]:
        return {
            "base_url": DEFAULT_BASE_URL,
            "api_key": api_key,
        }
