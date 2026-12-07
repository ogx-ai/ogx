# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

from pydantic import Field, HttpUrl, SecretStr

from ogx.providers.utils.inference.model_registry import (
    RemoteInferenceProviderConfig,
)
from ogx_api import json_schema_type


@json_schema_type
class VLLMInferenceAdapterConfig(RemoteInferenceProviderConfig):
    """Configuration for the remote vLLM inference provider."""

    base_url: HttpUrl | None = Field(
        default=None,
        description="The URL for the vLLM model serving endpoint",
    )
    max_tokens: int = Field(
        default=4096,
        description="Maximum number of tokens to generate.",
    )
    auth_credential: SecretStr | None = Field(
        default=None,
        alias="api_token",
        description="The API token",
    )
    fairness_header_attribute: str | None = Field(
        default=None,
        description=(
            "User attribute category whose value is injected as the "
            "x-gateway-inference-fairness-id header on outgoing requests. "
            "Used by llm-d EPP Flow Control for per-tenant fair scheduling."
        ),
    )
    supports_structured_output: bool = Field(
        default=True,
        description=(
            "Whether this vLLM backend enforces structured outputs "
            "(response_format json_schema). Set false for backends started with "
            "--reasoning-parser: vLLM does not enforce the grammar while a "
            "reasoning parser is configured (vllm-project/vllm#57726), so such "
            "requests are rejected with 400 instead of reaching a backend that "
            "would ignore the constraint or 500."
        ),
    )

    @classmethod
    def sample_run_config(
        cls,
        base_url: str = "${env.VLLM_URL:=}",
        **kwargs,
    ):
        return {
            "base_url": base_url,
            "max_tokens": "${env.VLLM_MAX_TOKENS:=4096}",
            "api_token": "${env.VLLM_API_TOKEN:=fake}",
            # vLLM does not enforce structured outputs while a --reasoning-parser
            # is configured (vllm-project/vllm#57726); CI sets this to false for
            # its vLLM server, which is started with one.
            "supports_structured_output": "${env.VLLM_SUPPORTS_STRUCTURED_OUTPUT:=true}",
            "network": {
                "tls": {
                    "verify": "${env.VLLM_TLS_VERIFY:=true}",
                },
                # Local vLLM engines (e.g. CPU inference in CI) can take well over
                # the TypeSafe SDK's 5s default to answer; allow a generous timeout.
                "timeout": "${env.VLLM_TIMEOUT:=300}",
            },
        }
