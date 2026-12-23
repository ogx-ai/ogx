# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

import graphlib
import importlib
import importlib.metadata
import inspect
from typing import Any

from pydantic import BaseModel

from ogx.core.datatypes import (
    AccessRule,
    AutoRoutedProviderSpec,
    Provider,
    RoutingTableProviderSpec,
    StackConfig,
)
from ogx.core.distribution import builtin_automatically_routed_apis
from ogx.core.external import load_external_apis
from ogx.core.jobs.models import ProviderDescriptor
from ogx.core.jobs.proxy import WORKER_PROXY_FACTORIES
from ogx.core.jobs.runtime import get_job_runtime
from ogx.core.jobs.worker import WorkerPool
from ogx.core.store import DistributionRegistry
from ogx.core.utils.dynamic import instantiate_class_type
from ogx.log import get_logger
from ogx.web_search import WebSearch
from ogx_api import (
    OGX_API_V1ALPHA,
    Admin,
    Api,
    Batches,
    Connectors,
    Conversations,
    ExternalApiSpec,
    FileProcessors,
    Files,
    Inference,
    InferenceProvider,
    InlineProviderSpec,
    Inspect,
    Interactions,
    Messages,
    Models,
    ModelsProtocolPrivate,
    Prompts,
    ProviderSpec,
    RemoteProviderSpec,
    Responses,
    Skills,
    VectorIO,
    VectorStore,
)
from ogx_api import (
    Providers as ProvidersAPI,
)

logger = get_logger(name=__name__, category="core")


class InvalidProviderError(Exception):
    """Raised when a provider is invalid or has been deprecated with an error."""

    pass


def api_protocol_map(external_apis: dict[Api, ExternalApiSpec] | None = None) -> dict[Api, type]:
    """Get a mapping of API types to their protocol classes.

    Args:
        external_apis: Optional dictionary of external API specifications

    Returns:
        Dictionary mapping API types to their protocol classes
    """
    protocols: dict[Api, type] = {
        Api.admin: Admin,
        Api.providers: ProvidersAPI,
        Api.responses: Responses,
        Api.inference: Inference,
        Api.inspect: Inspect,
        Api.batches: Batches,
        Api.vector_io: VectorIO,
        Api.vector_stores: VectorStore,
        Api.models: Models,
        Api.files: Files,
        Api.prompts: Prompts,
        Api.conversations: Conversations,
        Api.file_processors: FileProcessors,
        Api.connectors: Connectors,
        Api.messages: Messages,
        Api.interactions: Interactions,
        Api.skills: Skills,
        Api.web_search: WebSearch,
        Api.web_search_providers: WebSearch,
    }

    if external_apis:
        for api, api_spec in external_apis.items():
            try:
                module = importlib.import_module(api_spec.module)
                api_class = getattr(module, api_spec.protocol)

                protocols[api] = api_class
            except (ImportError, AttributeError):
                logger.exception("Failed to load external API", api_name=api_spec.name)

    return protocols


def api_protocol_map_for_compliance_check(config: StackConfig | None) -> dict[Api, type]:
    """Get the API-to-protocol mapping used for provider compliance checks.

    Args:
        config: Stack configuration for loading external APIs.

    Returns:
        Dictionary mapping APIs to their protocol classes, with InferenceProvider replacing Inference.
    """
    external_apis = load_external_apis(config)
    protocols: dict[Api, type] = dict(api_protocol_map(external_apis))
    protocols[Api.inference] = InferenceProvider
    return protocols


def additional_protocols_map() -> dict[Api, tuple[type, type, Api]]:
    """Get the mapping of APIs to their additional private protocol classes for routing table support.

    Returns:
        Dictionary mapping router APIs to tuples of (private_protocol, public_protocol, routing_table_api).
    """
    return {
        Api.inference: (ModelsProtocolPrivate, Models, Api.models),
    }


class ProviderWithSpec(Provider):
    """A Provider paired with its resolved ProviderSpec for instantiation."""

    spec: ProviderSpec


ProviderRegistry = dict[Api, dict[str, ProviderSpec]]


async def resolve_impls(
    run_config: StackConfig,
    provider_registry: ProviderRegistry,
    dist_registry: DistributionRegistry,
    policy: list[AccessRule],
    internal_impls: dict[Api, Any] | None = None,
) -> dict[Api, Any]:
    """
    Resolves provider implementations by:
    1. Validating and organizing providers.
    2. Sorting them in dependency order.
    3. Instantiating them with required dependencies.
    """
    routing_table_apis = {x.routing_table_api for x in builtin_automatically_routed_apis()}
    router_apis = {x.router_api for x in builtin_automatically_routed_apis()}

    providers_with_specs = validate_and_prepare_providers(
        run_config, provider_registry, routing_table_apis, router_apis
    )

    # `apis:` gates the HTTP surface (see ogx.core.server.server.apis_to_serve), not what
    # gets wired in-process: providers depend on each other's impls regardless of which
    # ones are reachable over HTTP. An empty list therefore resolves everything, the same
    # as an absent one. Router APIs a configured provider hard-depends on are wired even
    # when an explicit `apis:` list omits them.
    apis_to_serve = set(
        run_config.apis
        or set(
            list(providers_with_specs.keys()) + [x.value for x in routing_table_apis] + [x.value for x in router_apis]
        )
    )
    apis_to_serve |= {
        dep.value
        for providers in providers_with_specs.values()
        for provider in providers.values()
        for dep in provider.spec.api_dependencies
        if dep in router_apis
    }

    providers_with_specs.update(specs_for_autorouted_apis(apis_to_serve))

    sorted_providers = sort_providers_by_deps(providers_with_specs, run_config)

    return await instantiate_providers(sorted_providers, router_apis, dist_registry, run_config, policy, internal_impls)


def specs_for_autorouted_apis(apis_to_serve: list[str] | set[str]) -> dict[str, dict[str, ProviderWithSpec]]:
    """Generates specifications for automatically routed APIs."""
    specs = {}
    for info in builtin_automatically_routed_apis():
        if info.router_api.value not in apis_to_serve:
            continue

        specs[info.routing_table_api.value] = {
            "__builtin__": ProviderWithSpec(
                provider_id="__routing_table__",
                provider_type="__routing_table__",
                config={},
                spec=RoutingTableProviderSpec(
                    api=info.routing_table_api,
                    router_api=info.router_api,
                    module="ogx.core.routers",
                    api_dependencies=[],
                    deps__=[f"inner-{info.router_api.value}"],
                ),
            )
        }

        # Add inference as an optional dependency for vector_io to enable query rewriting
        optional_deps = []
        deps_list = [info.routing_table_api.value]
        if info.router_api == Api.vector_io:
            optional_deps = [Api.inference]
            deps_list.append(Api.inference.value)

        specs[info.router_api.value] = {
            "__builtin__": ProviderWithSpec(
                provider_id="__autorouted__",
                provider_type="__autorouted__",
                config={},
                spec=AutoRoutedProviderSpec(
                    api=info.router_api,
                    module="ogx.core.routers",
                    routing_table_api=info.routing_table_api,
                    api_dependencies=[info.routing_table_api],
                    optional_api_dependencies=optional_deps,
                    deps__=deps_list,
                ),
            )
        }
    return specs


def validate_and_prepare_providers(
    run_config: StackConfig, provider_registry: ProviderRegistry, routing_table_apis: set[Api], router_apis: set[Api]
) -> dict[str, dict[str, ProviderWithSpec]]:
    """Validates providers, handles deprecations, and organizes them into a spec dictionary."""
    providers_with_specs: dict[str, dict[str, ProviderWithSpec]] = {}

    for api_str, providers in run_config.providers.items():
        api = Api(api_str)
        if api in routing_table_apis:
            raise ValueError(f"Provider for `{api_str}` is automatically provided and cannot be overridden")

        specs = {}
        for provider in providers:
            if not provider.provider_id or provider.provider_id == "__disabled__":
                logger.debug("Provider is disabled", provider_type=provider.provider_type, api=str(api))
                continue

            validate_provider(provider, api, provider_registry)
            p = provider_registry[api][provider.provider_type]
            p.deps__ = [a.value for a in p.api_dependencies] + [a.value for a in p.optional_api_dependencies]
            spec = ProviderWithSpec(spec=p, **provider.model_dump())
            specs[provider.provider_id] = spec

        key = api_str if api not in router_apis else f"inner-{api_str}"
        providers_with_specs[key] = specs

    return providers_with_specs


def validate_provider(provider: Provider, api: Api, provider_registry: ProviderRegistry):
    """Validates if the provider is allowed and handles deprecations."""
    if provider.provider_type not in provider_registry[api]:
        raise ValueError(f"Provider `{provider.provider_type}` is not available for API `{api}`")

    p = provider_registry[api][provider.provider_type]
    if p.deprecation_error:
        logger.error(p.deprecation_error)
        raise InvalidProviderError(p.deprecation_error)
    elif p.deprecation_warning:
        logger.warning(
            "Provider is deprecated and will be removed in a future release",
            provider_type=provider.provider_type,
            api=str(api),
            deprecation=p.deprecation_warning,
        )


def sort_providers_by_deps(
    providers_with_specs: dict[str, dict[str, ProviderWithSpec]], run_config: StackConfig
) -> list[tuple[str, ProviderWithSpec]]:
    """Sorts providers based on their dependencies."""
    sorted_providers: list[tuple[str, ProviderWithSpec]] = topological_sort(
        {k: list(v.values()) for k, v in providers_with_specs.items()}
    )

    logger.debug("Resolved providers", count=len(sorted_providers))
    for api_str, provider in sorted_providers:
        logger.debug("Provider mapping", api=api_str, provider_id=provider.provider_id)
    return sorted_providers


def _wire_file_deletion_into_vector_stores(
    impls: dict[Api, Any], sibling_impls_by_api: dict[str, dict[str, Any]]
) -> None:
    """Let files providers remove a deleted file from every vector store, as OpenAI's DELETE /v1/files does.

    Files providers cannot depend on vector_io directly, since vector_io providers already depend
    on files, so the vector_io router's cleanup is handed to them after both are instantiated.
    """
    remove_from_vector_stores = getattr(impls.get(Api.vector_io), "remove_file_from_all_vector_stores", None)
    if remove_from_vector_stores is None:
        return
    for files_impl in sibling_impls_by_api.get(Api.files.value, {}).values():
        if hasattr(files_impl, "remove_file_from_vector_stores"):
            files_impl.remove_file_from_vector_stores = remove_from_vector_stores


async def instantiate_providers(
    sorted_providers: list[tuple[str, ProviderWithSpec]],
    router_apis: set[Api],
    dist_registry: DistributionRegistry,
    run_config: StackConfig,
    policy: list[AccessRule],
    internal_impls: dict[Api, Any] | None = None,
) -> dict[Api, Any]:
    """Instantiates providers asynchronously while managing dependencies."""
    impls: dict[Api, Any] = internal_impls.copy() if internal_impls else {}
    inner_impls_by_provider_id: dict[str, dict[str, Any]] = {f"inner-{x.value}": {} for x in router_apis}
    sibling_impls_by_api: dict[str, dict[str, Any]] = {}
    for api_str, provider in sorted_providers:
        # Skip providers that are not enabled
        if provider.provider_id is None:
            continue

        try:
            deps = {a: impls[a] for a in provider.spec.api_dependencies}
        except KeyError as e:
            missing_api = e.args[0]
            raise RuntimeError(
                f"Failed to resolve '{provider.spec.api.value}' provider '{provider.provider_id}' of type '{provider.spec.provider_type}': "
                f"required dependency '{missing_api.value}' is not available. "
                f"Please add a '{missing_api.value}' provider to your configuration or check if the provider is properly configured."
            ) from e
        for a in provider.spec.optional_api_dependencies:
            if a in impls:
                deps[a] = impls[a]

        inner_impls = {}
        if isinstance(provider.spec, RoutingTableProviderSpec):
            inner_impls = inner_impls_by_provider_id[f"inner-{provider.spec.router_api.value}"]

        impl = await instantiate_provider(provider, deps, inner_impls, dist_registry, run_config, policy)

        if api_str.startswith("inner-"):
            inner_impls_by_provider_id[api_str][provider.provider_id] = impl
        else:
            api = Api(api_str)
            impls[api] = impl
            sibling_impls_by_api.setdefault(api_str, {})[provider.provider_id] = impl

    # Post-instantiation: Inject VectorIORouter into VectorStoresRoutingTable
    if Api.vector_io in impls and Api.vector_stores in impls:
        vector_io_router = impls[Api.vector_io]
        vector_stores_routing_table = impls[Api.vector_stores]
        if hasattr(vector_stores_routing_table, "vector_io_router"):
            vector_stores_routing_table.vector_io_router = vector_io_router

    _wire_file_deletion_into_vector_stores(impls, sibling_impls_by_api)

    # Post-instantiation: Inject complete sibling sets
    for _api_str, siblings in sibling_impls_by_api.items():
        for provider_id, impl in siblings.items():
            if hasattr(impl, "set_sibling_providers"):
                others = {k: v for k, v in siblings.items() if k != provider_id}
                impl.set_sibling_providers(others)

    runtime = get_job_runtime()
    if runtime is not None:
        _register_worker_sibling_descriptors(sibling_impls_by_api, runtime.pool, policy)

    return impls


def topological_sort(
    providers_with_specs: dict[str, list[ProviderWithSpec]],
) -> list[tuple[str, ProviderWithSpec]]:
    """Sort providers in dependency order using topological sort.

    Args:
        providers_with_specs: Dictionary mapping API names to their providers with specs.

    Returns:
        A flattened list of (api_name, provider) tuples in dependency order.

    Raises:
        RuntimeError: If there is a circular dependency between providers.
    """
    ts: graphlib.TopologicalSorter[str] = graphlib.TopologicalSorter()

    for api_str, providers in providers_with_specs.items():
        deps = set()
        for provider in providers:
            for dep in provider.spec.deps__:
                if dep in providers_with_specs:
                    deps.add(dep)
        ts.add(api_str, *deps)

    try:
        flattened = []
        for api_str in ts.static_order():
            for provider in providers_with_specs[api_str]:
                flattened.append((api_str, provider))

        return flattened
    except graphlib.CycleError as e:
        cycle: list[str] = e.args[1] if len(e.args) > 1 else []
        raise RuntimeError(f"Failed to sort providers: circular dependency detected involving APIs {cycle}") from e


async def instantiate_provider(
    provider: ProviderWithSpec,
    deps: dict[Api, Any],
    inner_impls: dict[str, Any],
    dist_registry: DistributionRegistry,
    run_config: StackConfig,
    policy: list[AccessRule],
):
    """Instantiate a single provider, loading its module and verifying protocol compliance.

    Args:
        provider: The provider with its resolved spec.
        deps: Resolved API dependencies for this provider.
        inner_impls: Inner implementations for routing table providers.
        dist_registry: The distribution registry for resource management.
        run_config: The stack run configuration.
        policy: Access control policy rules.

    Returns:
        The instantiated provider implementation.
    """
    provider_spec = provider.spec
    if not hasattr(provider_spec, "module") or provider_spec.module is None:
        raise AttributeError(f"ProviderSpec of type {type(provider_spec)} does not have a 'module' attribute")

    logger.debug("Instantiating provider", provider_id=provider.provider_id, module=provider_spec.module)
    module = importlib.import_module(provider_spec.module)

    def _inject_config_defaults(config_type: type, provider_config: dict[str, Any]) -> dict[str, Any]:
        fields = getattr(config_type, "__fields__", None)
        if fields is None:
            return provider_config

        # Inject vector_stores_config for providers that need it (introspection-based).
        # Only inject if vector_stores is provided, otherwise let default_factory handle it.
        if "vector_stores_config" in fields and run_config.vector_stores is not None:
            provider_config["vector_stores_config"] = run_config.vector_stores

        # Inject metadata_store from server stores config when not explicitly configured.
        if "metadata_store" in fields:
            if provider_config.get("metadata_store") is None and run_config.storage.stores.vector_stores is not None:
                provider_config["metadata_store"] = run_config.storage.stores.vector_stores.model_dump()

        return provider_config

    config: Any
    args = []
    if isinstance(provider_spec, RemoteProviderSpec):
        config_type = instantiate_class_type(provider_spec.config_class)
        provider_config = _inject_config_defaults(config_type, provider.config.copy())
        config = config_type(**provider_config)

        method = "get_adapter_impl"
        args = [config, deps]

        if "policy" in inspect.signature(getattr(module, method)).parameters:
            args.append(policy)

    elif isinstance(provider_spec, AutoRoutedProviderSpec):
        method = "get_auto_router_impl"

        config = None
        args = [provider_spec.api, deps[provider_spec.routing_table_api], deps, run_config, policy]
    elif isinstance(provider_spec, RoutingTableProviderSpec):
        method = "get_routing_table_impl"

        config = None
        args = [provider_spec.api, inner_impls, deps, dist_registry, policy]
    else:
        method = "get_provider_impl"
        config_type = instantiate_class_type(provider_spec.config_class)
        provider_config = _inject_config_defaults(config_type, provider.config.copy())
        config = config_type(**provider_config)
        args = [config, deps]
        if "policy" in inspect.signature(getattr(module, method)).parameters:
            args.append(policy)
        if "route_policy" in inspect.signature(getattr(module, method)).parameters:
            route_policy = run_config.server.auth.route_policy if run_config.server.auth else []
            args.append(route_policy)
    if isinstance(provider_spec, InlineProviderSpec) and getattr(provider_spec, "execution_mode", "inline") == "worker":
        impl = _instantiate_worker_proxy(provider, provider_spec, config, deps, policy)
    else:
        fn = getattr(module, method)
        impl = await fn(*args)
    impl.__provider_id__ = provider.provider_id
    impl.__provider_spec__ = provider_spec
    impl.__provider_config__ = config
    impl.__provider_deps__ = deps

    protocols = api_protocol_map_for_compliance_check(run_config)
    additional_protocols = additional_protocols_map()
    check_protocol_compliance(impl, protocols[provider_spec.api])
    if not isinstance(provider_spec, AutoRoutedProviderSpec) and provider_spec.api in additional_protocols:
        additional_api, _, _ = additional_protocols[provider_spec.api]
        check_protocol_compliance(impl, additional_api)

    return impl


def _descriptor_for_impl(
    api: str,
    provider_id: str,
    spec: ProviderSpec,
    config: BaseModel,
    policy: list[AccessRule],
) -> ProviderDescriptor:
    """Build a worker-side descriptor from a provider spec and its resolved config."""
    if spec.module is None or spec.config_class is None:
        raise ValueError(
            f"Failed to build worker descriptor for provider '{provider_id}': spec is missing module/config_class."
        )
    method = "get_adapter_impl" if isinstance(spec, RemoteProviderSpec) else "get_provider_impl"
    module = importlib.import_module(spec.module)
    pass_policy = "policy" in inspect.signature(getattr(module, method)).parameters
    config_dict = config.model_dump(mode="python")
    return ProviderDescriptor(
        api=api,
        provider_id=provider_id,
        provider_type=spec.provider_type,
        module=spec.module,
        config_class=spec.config_class,
        config=config_dict,
        method=method,
        pass_policy=pass_policy,
        policy=policy,
    )


def _add_dependency_descriptors(
    descriptor: ProviderDescriptor,
    spec: ProviderSpec,
    deps: dict[Api, Any],
    policy: list[AccessRule],
) -> None:
    """Attach the dependencies that can be rebuilt in a spawned worker."""
    optional_dependencies = set(spec.optional_api_dependencies)
    for dep_api, dep_impl in deps.items():
        dep_spec = getattr(dep_impl, "__provider_spec__", None)
        dep_config: Any = getattr(dep_impl, "__provider_config__", None)
        dep_provider_id = getattr(dep_impl, "__provider_id__", None)
        reconstructable = (
            dep_spec is not None
            and dep_provider_id is not None
            and not isinstance(dep_spec, AutoRoutedProviderSpec | RoutingTableProviderSpec)
            and dep_spec.module is not None
            and dep_spec.config_class is not None
        )
        if not reconstructable:
            configured_vlm_requires_inference = dep_api == Api.inference and descriptor.config.get("vlm_model")
            if dep_api in optional_dependencies and not configured_vlm_requires_inference:
                logger.warning(
                    "Skipping optional dependency that cannot be reconstructed in a worker",
                    api=spec.api.value,
                    dependency_api=dep_api.value,
                    provider_id=dep_provider_id,
                )
                continue
            raise ValueError(
                f"Failed to build worker descriptor for '{descriptor.provider_id}': required dependency "
                f"'{dep_api.value}' cannot be reconstructed in a worker."
            )

        assert dep_spec is not None
        assert dep_provider_id is not None
        dep_descriptor = _descriptor_for_impl(dep_api.value, dep_provider_id, dep_spec, dep_config, policy)
        _add_dependency_descriptors(
            dep_descriptor,
            dep_spec,
            getattr(dep_impl, "__provider_deps__", {}),
            policy,
        )
        descriptor.dependencies[dep_api.value] = dep_descriptor

    if descriptor.config.get("vlm_model") and Api.inference.value not in descriptor.dependencies:
        raise ValueError(
            f"Failed to build worker descriptor for '{descriptor.provider_id}': configured VLM processing requires "
            "an inference dependency that can be reconstructed in a worker."
        )


def _register_worker_sibling_descriptors(
    sibling_impls_by_api: dict[str, dict[str, Any]],
    pool: WorkerPool,
    policy: list[AccessRule],
) -> None:
    """Make all siblings of worker-backed APIs available to worker-side routers."""
    registered = pool.registered_providers
    worker_apis = {api for api, _provider_id in registered}
    for api, siblings in sibling_impls_by_api.items():
        if api not in worker_apis:
            continue
        for provider_id, impl in siblings.items():
            if (api, provider_id) in registered:
                continue
            spec = getattr(impl, "__provider_spec__", None)
            config: Any = getattr(impl, "__provider_config__", None)
            if spec is None:
                raise ValueError(
                    f"Failed to build worker descriptor for sibling provider '{provider_id}': provider spec is missing."
                )
            descriptor = _descriptor_for_impl(api, provider_id, spec, config, policy)
            _add_dependency_descriptors(descriptor, spec, getattr(impl, "__provider_deps__", {}), policy)
            pool.register(descriptor)
            registered.add((api, provider_id))


def _instantiate_worker_proxy(
    provider: ProviderWithSpec,
    provider_spec: ProviderSpec,
    config: BaseModel,
    deps: dict[Api, Any],
    policy: list[AccessRule],
) -> Any:
    """Register a worker-mode provider with the pool and return its server-side proxy.

    The real impl is rebuilt and run inside worker processes; the server only holds
    a proxy (looked up by API) which enqueues work. Direct API dependencies (e.g.
    files) are captured as descriptors so the worker can rebuild them too.
    """
    runtime = get_job_runtime()
    if runtime is None:
        raise RuntimeError(
            f"Failed to start provider '{provider.provider_id}': execution_mode 'worker' requires the job "
            "runtime, which is not initialized."
        )
    factory = WORKER_PROXY_FACTORIES.get(provider_spec.api)
    if factory is None:
        raise NotImplementedError(
            f"Failed to start provider '{provider.provider_id}': execution_mode 'worker' has no proxy registered "
            f"for the '{provider_spec.api.value}' API."
        )
    if provider.provider_id is None:
        raise ValueError("Failed to start worker-mode provider: provider_id is not set.")

    descriptor = _descriptor_for_impl(provider_spec.api.value, provider.provider_id, provider_spec, config, policy)
    _add_dependency_descriptors(descriptor, provider_spec, deps, policy)

    runtime.pool.register(descriptor)
    return factory(provider.provider_id, runtime.queue, deps)


def check_protocol_compliance(obj: Any, protocol: type) -> None:
    """Verify that a provider implementation correctly implements all required protocol methods.

    Args:
        obj: The provider implementation to check.
        protocol: The protocol class defining required methods.

    Raises:
        ValueError: If the provider is missing required methods or has signature mismatches.
    """
    missing_methods = []

    mro = type(obj).__mro__
    for name, value in inspect.getmembers(protocol):
        if inspect.isfunction(value) and hasattr(value, "__webmethods__"):
            has_alpha_api = False
            for webmethod in value.__webmethods__:
                if webmethod.level == OGX_API_V1ALPHA:
                    has_alpha_api = True
                    break
            # if this API has multiple webmethods, and one of them is an alpha API, this API should be skipped when checking for missing or not callable routes
            if has_alpha_api:
                continue
            if not hasattr(obj, name):
                missing_methods.append((name, "missing"))
            elif not callable(getattr(obj, name)):
                missing_methods.append((name, "not_callable"))
            else:
                # Check if the method signatures are compatible
                obj_method = getattr(obj, name)
                proto_sig = inspect.signature(value)
                obj_sig = inspect.signature(obj_method)

                proto_params = set(proto_sig.parameters)
                proto_params.discard("self")
                obj_params = set(obj_sig.parameters)
                obj_params.discard("self")
                if not (proto_params <= obj_params):
                    logger.error(
                        "Method signature incompatible", method=name, proto_params=proto_params, obj_params=obj_params
                    )
                    missing_methods.append((name, "signature_mismatch"))
                else:
                    # Check if the method has a concrete implementation (not just a protocol stub)
                    # Find all classes in MRO that define this method
                    method_owners = [cls for cls in mro if name in cls.__dict__]

                    # Allow methods from mixins/parents, only reject if ONLY the protocol defines it
                    if len(method_owners) == 1 and method_owners[0].__name__ == protocol.__name__:
                        # Only reject if the method is ONLY defined in the protocol itself (abstract stub)
                        missing_methods.append((name, "not_actually_implemented"))

    if missing_methods:
        raise ValueError(
            f"Provider `{obj.__provider_id__} ({obj.__provider_spec__.api})` does not implement the following methods:\n{missing_methods}"
        )
