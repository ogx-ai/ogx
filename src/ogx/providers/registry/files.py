# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

from ogx.core.storage.sqlstore.sqlstore import sql_store_pip_packages
from ogx_api import Api, InlineProviderSpec, ProviderSpec, RemoteProviderSpec


def available_providers() -> list[ProviderSpec]:
    """Return the list of available files provider specifications.

    Returns:
        List of ProviderSpec objects describing available providers
    """
    return [
        InlineProviderSpec(
            api=Api.files,
            provider_type="inline::localfs",
            # TODO: make this dynamic according to the sql store type
            pip_packages=sql_store_pip_packages,
            module="ogx.providers.inline.files.localfs",
            config_class="ogx.providers.inline.files.localfs.config.LocalfsFilesImplConfig",
            description="Local filesystem-based file storage provider for managing files and documents locally.",
        ),
        RemoteProviderSpec(
            api=Api.files,
            provider_type="remote::s3",
            adapter_type="s3",
            # Temporary workaround (2026-11 index poisoning): pin dateutil to the
            # 2.x line. An intermittent PyPI index state makes the resolver flip
            # python-dateutil to 4.0.0 and cascade boto3/botocore down to 2015
            # releases (boto3 0.0.3); botocore requires <3.0.0 anyway, so this
            # only makes the clean outcome explicit. Remove once the index state
            # settles.
            pip_packages=["boto3", "python-dateutil>=2.8.1,<3.0.0"] + sql_store_pip_packages,
            module="ogx.providers.remote.files.s3",
            config_class="ogx.providers.remote.files.s3.config.S3FilesImplConfig",
            description="AWS S3-based file storage provider for scalable cloud file management with metadata persistence.",
        ),
        RemoteProviderSpec(
            api=Api.files,
            provider_type="remote::openai",
            adapter_type="openai",
            pip_packages=["openai"] + sql_store_pip_packages,
            module="ogx.providers.remote.files.openai",
            config_class="ogx.providers.remote.files.openai.config.OpenAIFilesImplConfig",
            description="OpenAI Files API provider for managing files through OpenAI's native file storage service.",
        ),
    ]
