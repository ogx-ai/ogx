# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

from typing import Any

from ogx.core.access_control.datatypes import AccessRule
from ogx_api import Api

from .config import ElasticsearchVectorIOConfig


async def get_adapter_impl(
    config: ElasticsearchVectorIOConfig, deps: dict[Api, Any], policy: list[AccessRule] | None = None
):
    from .elasticsearch import ElasticsearchVectorIOAdapter

    impl = ElasticsearchVectorIOAdapter(
        config, deps[Api.inference], deps.get(Api.files), deps.get(Api.file_processors), policy=policy or []
    )
    await impl.initialize()
    return impl
