# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

from typing import TypeIs

from ogx.core.access_control.access_control import AccessDeniedError, is_action_allowed
from ogx.core.access_control.datatypes import Action
from ogx.core.datatypes import (
    AccessRule,
    ModelWithOwner,
    RoutableObject,
    RoutableObjectWithProvider,
    RoutedProtocol,
)
from ogx.core.request_headers import get_authenticated_user
from ogx.core.store import DistributionRegistry
from ogx.log import get_logger
from ogx_api import Api, Inference, Model, ModelNotFoundError, ResourceType, RoutingTable, VectorIO, VectorStore

logger = get_logger(name=__name__, category="core::routing_tables")


def get_impl_api(p: RoutedProtocol) -> Api:
    """Get the API type from a provider implementation's spec.

    Args:
        p: A provider implementation with a __provider_spec__ attribute.

    Returns:
        The Api enum value for this provider.
    """
    return p.__provider_spec__.api


def _is_inference_impl(p: RoutedProtocol) -> TypeIs[Inference]:
    """Narrow a routed protocol to an Inference impl based on its provider spec's API."""
    return get_impl_api(p) == Api.inference


def _is_vector_io_impl(p: RoutedProtocol) -> TypeIs[VectorIO]:
    """Narrow a routed protocol to a VectorIO impl based on its provider spec's API."""
    return get_impl_api(p) == Api.vector_io


async def register_object_with_provider(obj: RoutableObject, p: RoutedProtocol) -> RoutableObject:
    """Register a routable object with the appropriate provider based on its API type.

    Args:
        obj: The routable object to register.
        p: The provider implementation to register with.

    Returns:
        The registered object (may be modified by the provider).

    Raises:
        ValueError: If the provider's API type is unknown.
    """
    assert obj.provider_id != "remote", "Remote provider should not be registered"

    if _is_inference_impl(p):
        if not isinstance(obj, Model):
            raise ValueError("Failed to register object: inference providers only accept model objects")
        return await p.register_model(obj)
    elif _is_vector_io_impl(p):
        if not isinstance(obj, VectorStore):
            raise ValueError("Failed to register object: vector_io providers only accept vector store objects")
        await p.register_vector_store(obj)
        return obj
    else:
        raise ValueError(f"Unknown API {get_impl_api(p)} for registering object with provider")


async def unregister_object_from_provider(obj: RoutableObject, p: RoutedProtocol) -> None:
    """Unregister a routable object from the appropriate provider based on its API type.

    Args:
        obj: The routable object to unregister.
        p: The provider implementation to unregister from.

    Raises:
        ValueError: If the provider's API type does not support unregistration.
    """
    if _is_vector_io_impl(p):
        return await p.unregister_vector_store(obj.identifier)
    elif _is_inference_impl(p):
        return await p.unregister_model(obj.identifier)
    else:
        raise ValueError(f"Unregister not supported for {get_impl_api(p)}")


Registry = dict[str, list[RoutableObjectWithProvider]]


class CommonRoutingTableImpl(RoutingTable):
    """Base implementation for routing tables that manage object registration and provider dispatch."""

    def __init__(
        self,
        impls_by_provider_id: dict[str, RoutedProtocol],
        dist_registry: DistributionRegistry,
        policy: list[AccessRule],
    ) -> None:
        self.impls_by_provider_id = impls_by_provider_id
        self.dist_registry = dist_registry
        self.policy = policy

    async def initialize(self) -> None:
        pass

    async def shutdown(self) -> None:
        for p in self.impls_by_provider_id.values():
            await p.shutdown()

    async def refresh(self) -> None:
        pass

    async def get_provider_impl(self, routing_key: str, provider_id: str | None = None) -> RoutedProtocol:
        from .models import ModelsRoutingTable
        from .vector_stores import VectorStoresRoutingTable

        def apiname_object():
            if isinstance(self, ModelsRoutingTable):
                return ("Inference", "model")
            elif isinstance(self, VectorStoresRoutingTable):
                return ("VectorIO", "vector_store")
            else:
                raise ValueError("Unknown routing table type")

        apiname, objtype = apiname_object()

        # Get objects from disk registry (via cache with DB fallback for
        # multi-worker scenarios). Using get() rather than a cache-only
        # accessor ensures we see objects created by other workers even
        # before the TTL refresh fires.
        obj = await self.dist_registry.get(objtype, routing_key)
        if not obj or obj.provider_id not in self.impls_by_provider_id:
            provider_ids = list(self.impls_by_provider_id.keys())
            if len(provider_ids) > 1:
                provider_ids_str = f"any of the providers: {', '.join(provider_ids)}"
            elif len(provider_ids) == 1:
                provider_ids_str = f"provider: `{provider_ids[0]}`"
            else:
                provider_ids_str = "any active provider"
            raise ValueError(
                f"{objtype.capitalize()} `{routing_key}` not served by {provider_ids_str}. Make sure there is an {apiname} provider serving this {objtype}."
            )

        if not provider_id or provider_id == obj.provider_id:
            return self.impls_by_provider_id[obj.provider_id]

        raise ValueError(f"Provider not found for `{routing_key}`")

    async def get_object_by_identifier(self, type: str, identifier: str) -> RoutableObjectWithProvider | None:
        # Get from disk registry
        obj = await self.dist_registry.get(type, identifier)
        if not obj:
            return None

        # Check if user has permission to access this object
        if not is_action_allowed(self.policy, Action.READ, obj, get_authenticated_user()):
            logger.debug("Access denied", resource_type=type, identifier=identifier)
            return None

        return obj

    async def unregister_object(self, obj: RoutableObjectWithProvider) -> None:
        user = get_authenticated_user()
        if not is_action_allowed(self.policy, Action.DELETE, obj, user):
            raise AccessDeniedError("delete", obj, user)
        await self.dist_registry.delete(obj.type, obj.identifier)
        if obj.provider_id in self.impls_by_provider_id:
            await unregister_object_from_provider(obj, self.impls_by_provider_id[obj.provider_id])

    async def register_object(self, obj: RoutableObjectWithProvider) -> RoutableObjectWithProvider:
        # if provider_id is not specified, pick an arbitrary one from existing entries
        if not obj.provider_id and len(self.impls_by_provider_id) > 0:
            obj.provider_id = list(self.impls_by_provider_id.keys())[0]

        if obj.provider_id not in self.impls_by_provider_id:
            raise ValueError(f"Provider `{obj.provider_id}` not found")

        p = self.impls_by_provider_id[obj.provider_id]

        # If object supports access control but no attributes set, use creator's attributes
        creator = get_authenticated_user()
        # Evaluate create against the object as it will be stored, owned by its creator,
        # so that owner-based conditions such as 'user is owner' can permit creation.
        candidate = obj.model_copy(update={"owner": creator}) if creator else obj
        if not is_action_allowed(self.policy, Action.CREATE, candidate, creator):
            raise AccessDeniedError("create", obj, creator)
        if creator:
            obj.owner = creator
            logger.info("Setting owner", resource_type=obj.type, identifier=obj.identifier, owner=obj.owner.principal)

        registered_obj = await register_object_with_provider(obj, p)

        # Ensure OpenAI metadata exists for vector stores
        if obj.type == ResourceType.vector_store.value:
            if hasattr(p, "_ensure_openai_metadata_exists"):
                await p._ensure_openai_metadata_exists(obj)
            else:
                logger.warning(
                    "Provider does not support OpenAI metadata creation. Vector store may not work with OpenAI-compatible APIs.",
                    provider_id=obj.provider_id,
                    identifier=obj.identifier,
                )

        # TODO: This needs to be fixed for all APIs once they return the registered object
        if obj.type == ResourceType.model.value:
            # Providers take the object and return it (possibly modified); the registry
            # needs the ownership-typed variant, so verify the provider returned one.
            if not isinstance(registered_obj, ModelWithOwner):
                raise ValueError("Failed to register object: provider did not return a model object")
            await self.dist_registry.register(registered_obj)
            return registered_obj
        else:
            await self.dist_registry.register(obj)
            return obj

    async def assert_action_allowed(
        self,
        action: Action,
        type: str,
        identifier: str,
    ) -> None:
        """Fetch a registered object by type/identifier and enforce the given action permission."""
        obj = await self.get_object_by_identifier(type, identifier)
        if obj is None:
            raise ValueError(f"{type.capitalize()} '{identifier}' not found")
        user = get_authenticated_user()
        if not is_action_allowed(self.policy, action, obj, user):
            raise AccessDeniedError(action, obj, user)

    async def get_all_with_type(self, type: str) -> list[RoutableObjectWithProvider]:
        objs = await self.dist_registry.get_all()
        filtered_objs = [obj for obj in objs if obj.type == type]

        # Apply attribute-based access control filtering
        if filtered_objs:
            filtered_objs = [
                obj
                for obj in filtered_objs
                if is_action_allowed(self.policy, Action.READ, obj, get_authenticated_user())
            ]

        return filtered_objs


async def lookup_model(routing_table: CommonRoutingTableImpl, model_id: str) -> ModelWithOwner:
    """Look up a model by identifier from the routing table.

    Args:
        routing_table: The routing table to search.
        model_id: The model identifier to look up.

    Returns:
        The found Model object.

    Raises:
        ModelNotFoundError: If no model with the given identifier exists.
    """
    model = await routing_table.get_object_by_identifier("model", model_id)
    if not model:
        raise ModelNotFoundError(model_id)
    if not isinstance(model, ModelWithOwner):
        # The registry stores model entries as ModelWithOwner; anything else is a corrupt entry.
        raise ModelNotFoundError(model_id)
    return model
