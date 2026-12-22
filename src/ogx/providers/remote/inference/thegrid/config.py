# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

from typing import Any

from pydantic import BaseModel, Field, HttpUrl, SecretStr

from ogx.providers.utils.inference.model_registry import RemoteInferenceProviderConfig
from ogx_api import json_schema_type


class TheGridProviderDataValidator(BaseModel):
    """Validates provider-specific request data for The Grid AI inference."""

    thegrid_api_key: SecretStr | None = Field(
        default=None,
        description="API key for The Grid AI instruments",
    )


@json_schema_type
class TheGridImplConfig(RemoteInferenceProviderConfig):
    """Configuration for The Grid AI inference provider."""

    base_url: HttpUrl | None = Field(
        default=HttpUrl("https://api.thegrid.ai/v1"),
        description="Base URL for The Grid AI API",
    )

    @classmethod
    def sample_run_config(
        cls,
        api_key: str = "${env.THEGRID_API_KEY:=}",
        base_url: str = "${env.THEGRID_BASE_URL:=https://api.thegrid.ai/v1}",
        **kwargs,
    ) -> dict[str, Any]:
        return {
            "base_url": base_url,
            "api_key": api_key,
        }
