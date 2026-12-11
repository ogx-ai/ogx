# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

from .config import AssetFeedImplConfig


async def get_adapter_impl(config: AssetFeedImplConfig, _deps):
    from .assetfeed import AssetFeedInferenceAdapter

    assert isinstance(config, AssetFeedImplConfig), f"Unexpected config type: {type(config)}"

    impl = AssetFeedInferenceAdapter(config=config)

    await impl.initialize()

    return impl
