# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

from typing import Any

from ogx.core.datatypes import (
    AccessRule,
    RoutedProtocol,
    StackConfig,
)
from ogx.core.routing_tables.models import ModelsRoutingTable
from ogx.core.routing_tables.vector_stores import VectorStoresRoutingTable
from ogx.core.routing_tables.web_search import WebSearchRoutingTable
from ogx.core.store import DistributionRegistry
from ogx.providers.utils.inference.inference_store import InferenceStore
from ogx_api import Api


async def get_routing_table_impl(
    api: Api,
    impls_by_provider_id: dict[str, RoutedProtocol],
    _deps,
    dist_registry: DistributionRegistry,
    policy: list[AccessRule],
) -> ModelsRoutingTable | VectorStoresRoutingTable | WebSearchRoutingTable:
    api_to_tables: dict[str, type[ModelsRoutingTable | VectorStoresRoutingTable | WebSearchRoutingTable]] = {
        "models": ModelsRoutingTable,
        "vector_stores": VectorStoresRoutingTable,
        "web_search_providers": WebSearchRoutingTable,
    }

    if api.value not in api_to_tables:
        raise ValueError(f"API {api.value} not found in router map")

    impl = api_to_tables[api.value](impls_by_provider_id, dist_registry, policy)

    await impl.initialize()
    return impl


async def get_auto_router_impl(
    api: Api,
    routing_table: ModelsRoutingTable | VectorStoresRoutingTable | WebSearchRoutingTable,
    deps: dict[Api, Any],
    run_config: StackConfig,
    policy: list[AccessRule],
) -> RoutedProtocol:
    from .inference import InferenceRouter
    from .vector_io import VectorIORouter
    from .web_search import WebSearchRouter

    api_to_dep_impl: dict[str, Any] = {}
    # TODO: move pass configs to routers instead
    if api == Api.inference:
        if not isinstance(routing_table, ModelsRoutingTable):
            raise ValueError(f"Failed to create router: API {api.value} got an unexpected routing table type")
        inference_ref = run_config.storage.stores.inference
        if inference_ref is None:
            raise ValueError("storage.stores.inference must be configured in run config")
        if inference_ref.enabled:
            inference_store = InferenceStore(
                reference=inference_ref,
                policy=policy,
            )
            await inference_store.initialize()
            api_to_dep_impl["store"] = inference_store
        impl: InferenceRouter | VectorIORouter | WebSearchRouter = InferenceRouter(routing_table, **api_to_dep_impl)
    elif api == Api.vector_io:
        if not isinstance(routing_table, VectorStoresRoutingTable):
            raise ValueError(f"Failed to create router: API {api.value} got an unexpected routing table type")
        api_to_dep_impl["vector_stores_config"] = run_config.vector_stores
        api_to_dep_impl["inference_api"] = deps.get(Api.inference)
        impl = VectorIORouter(routing_table, **api_to_dep_impl)
    elif api == Api.web_search:
        if not isinstance(routing_table, WebSearchRoutingTable):
            raise ValueError(f"Failed to create router: API {api.value} got an unexpected routing table type")
        impl = WebSearchRouter(routing_table)
    else:
        raise ValueError(f"API {api.value} not found in router map")

    await impl.initialize()
    return impl
