# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

import time
from datetime import UTC, datetime
from typing import Any

from ogx.core.access_control.access_control import is_action_allowed
from ogx.core.access_control.datatypes import Action
from ogx.core.datatypes import (
    AccessRule,
    ModelWithOwner,
    RegistryEntrySource,
    RoutedProtocol,
)
from ogx.core.request_headers import PROVIDER_DATA_VAR, NeedsRequestProviderData, get_authenticated_user
from ogx.core.store import DistributionRegistry
from ogx.core.utils.dynamic import instantiate_class_type
from ogx.log import get_logger
from ogx.web_search import WebSearch
from ogx_api import (
    AnthropicListModelsResponse,
    AnthropicModelInfo,
    GetModelRequest,
    GoogleListModelsResponse,
    GoogleModelInfo,
    Inference,
    ListModelsResponse,
    Model,
    ModelNotFoundError,
    Models,
    ModelType,
    OpenAIListModelsResponse,
    OpenAIModel,
    RegisterModelRequest,
    TypeSafeListModelsResponse,
    TypeSafeModelInfo,
    UnregisterModelRequest,
    VectorIO,
)

from .common import CommonRoutingTableImpl, _is_inference_impl, lookup_model

logger = get_logger(name=__name__, category="core::routing_tables")


class ModelsRoutingTable(CommonRoutingTableImpl, Models):
    """Routing table for managing model registrations, provider lookups, and dynamic model discovery."""

    def __init__(
        self,
        impls_by_provider_id: dict[str, RoutedProtocol],
        dist_registry: DistributionRegistry,
        policy: list[AccessRule],
    ) -> None:
        super().__init__(impls_by_provider_id, dist_registry, policy)
        self.listed_providers: set[str] = set()

    async def initialize(self) -> None:
        # Inject the routing table into the inference providers so they can look up
        # registered models (the ModelStore interface).
        for p in self.impls_by_provider_id.values():
            if not _is_inference_impl(p):
                continue
            p.model_store = self

    async def _resolve_auto_model(self, provider_id: str, model_type: ModelType) -> str:
        """Resolve provider_model_id="auto" to an actual model from the provider.

        Queries the provider's list_models() to get truly available models,
        filters by model_type, and returns the first matching model.

        Args:
            provider_id: The provider to query for models
            model_type: The type of model to filter for (llm, embedding, rerank)

        Returns:
            The provider_model_id of a model that matches the criteria

        Raises:
            ValueError: If no suitable model is found for the provider
        """
        if provider_id not in self.impls_by_provider_id:
            raise ValueError(f"Provider '{provider_id}' not found in routing table")

        provider = self.impls_by_provider_id[provider_id]
        if not _is_inference_impl(provider):
            raise ValueError(f"Provider '{provider_id}' is not an inference provider")

        try:
            models = await provider.list_models()
        except Exception as e:
            raise ValueError(
                f"Failed to list models from provider '{provider_id}' for auto model resolution: {e}"
            ) from e

        if not models:
            raise ValueError(f"Provider '{provider_id}' returned no models for auto resolution")

        # Filter by model_type
        matching_models = [m for m in models if m.model_type == model_type]

        if not matching_models:
            raise ValueError(f"No {model_type} models found in provider '{provider_id}' for auto model resolution")

        # Use the first matching model
        # In the future, we could enhance this to:
        # - Prefer recently-used models (likely cached/warm)
        # - Validate availability with a lightweight health check
        selected_model = matching_models[0]
        if not selected_model.provider_resource_id:
            raise ValueError(f"Provider '{provider_id}' model {selected_model.identifier} has no provider resource id")
        return selected_model.provider_resource_id

    async def refresh(self) -> None:
        # Delete listed_from_provider entries for inactive/disabled providers
        existing_models = await self.get_all_with_type("model")
        for model in existing_models:
            if (
                model.source == RegistryEntrySource.listed_from_provider
                and model.provider_id not in self.impls_by_provider_id
            ):
                logger.debug(
                    "Pruning model from disabled provider",
                    model=model.identifier,
                    provider_id=model.provider_id,
                )
                await self.unregister_object(model)
                self.listed_providers.discard(model.provider_id)

        for provider_id, provider in self.impls_by_provider_id.items():
            if not _is_inference_impl(provider):
                continue
            refresh = await provider.should_refresh_models()
            refresh = refresh or provider_id not in self.listed_providers
            if not refresh:
                continue

            try:
                models = await provider.list_models()
            except Exception as e:
                if provider_id not in self.listed_providers:
                    self.listed_providers.add(provider_id)
                    logger.warning("Model refresh skipped", provider_id=provider_id)
                else:
                    logger.warning("Model refresh failed", provider_id=provider_id, error=str(e))
                continue

            self.listed_providers.add(provider_id)
            if models is None:
                continue

            await self.update_registered_models(provider_id, models)

    async def _get_dynamic_models_from_provider_data(self) -> list[Model]:
        """
        Fetch models from providers that have credentials in the current request's provider_data.

        This allows users to see models available to them from providers that require
        per-request API keys (via X-OGX-Provider-Data header).

        Returns models with fully qualified identifiers (provider_id/model_id) but does NOT
        cache them in the registry since they are user-specific.
        """
        provider_data = PROVIDER_DATA_VAR.get()
        if not provider_data:
            return []

        dynamic_models = []
        user = get_authenticated_user()

        for provider_id, provider in self.impls_by_provider_id.items():
            # Check if this provider supports provider_data
            if not isinstance(provider, NeedsRequestProviderData):
                continue

            if not _is_inference_impl(provider):
                continue

            # Check if provider has a validator (some providers like ollama don't need per-request credentials)
            spec = getattr(provider, "__provider_spec__", None)
            if not spec or not getattr(spec, "provider_data_validator", None):
                continue

            # Validate provider_data silently - we're speculatively checking all providers
            # so validation failures are expected when user didn't provide keys for this provider
            try:
                validator = instantiate_class_type(spec.provider_data_validator)
                validator(**provider_data)
            except Exception:
                # User didn't provide credentials for this provider - skip silently
                continue

            # Validation succeeded! User has credentials for this provider
            # Now try to list models
            try:
                models = await provider.list_models()
                if not models:
                    continue

                # Ensure models have fully qualified identifiers and apply RBAC filtering
                for model in models:
                    # Only add prefix if model identifier doesn't already have it
                    if not model.identifier.startswith(f"{provider_id}/"):
                        model.identifier = f"{provider_id}/{model.provider_resource_id}"

                    # Convert to ModelWithOwner for RBAC check
                    temp_model = ModelWithOwner(
                        identifier=model.identifier,
                        provider_id=provider_id,
                        provider_resource_id=model.provider_resource_id,
                        model_type=model.model_type,
                        metadata=model.metadata,
                    )

                    # Apply RBAC check - only include models user has read permission for
                    if is_action_allowed(self.policy, Action.READ, temp_model, user):
                        dynamic_models.append(model)
                    else:
                        logger.debug(
                            "Access denied to dynamic model",
                            model=model.identifier,
                            user=user.principal if user else "anonymous",
                        )

                logger.debug(
                    "Fetched accessible models from provider using provider_data",
                    count=len(dynamic_models),
                    provider_id=provider_id,
                )

            except Exception as e:
                logger.debug(
                    "Failed to list models from provider with provider_data", provider_id=provider_id, error=str(e)
                )
                continue

        return dynamic_models

    async def _get_all_models(self) -> list[Model]:
        """Fetch all models from registry and provider_data, deduplicating by identifier."""
        registry_models = [m for m in await self.get_all_with_type("model") if isinstance(m, ModelWithOwner)]
        dynamic_models = await self._get_dynamic_models_from_provider_data()
        registry_identifiers = {m.identifier for m in registry_models}
        unique_dynamic_models = [m for m in dynamic_models if m.identifier not in registry_identifiers]
        return registry_models + unique_dynamic_models

    async def list_models(self) -> ListModelsResponse:
        return ListModelsResponse(data=await self._get_all_models())

    async def openai_list_models(self) -> OpenAIListModelsResponse:
        all_models = await self._get_all_models()
        openai_models = [
            OpenAIModel(
                id=model.identifier,
                object="model",
                created=int(time.time()),
                owned_by="ogx",
                custom_metadata={
                    "model_type": model.model_type,
                    "provider_id": model.provider_id,
                    "provider_resource_id": model.provider_resource_id,
                    **model.metadata,
                },
            )
            for model in all_models
        ]
        return OpenAIListModelsResponse(data=openai_models)

    async def anthropic_list_models(
        self,
        *,
        before_id: str | None = None,
        after_id: str | None = None,
        limit: int | None = None,
    ) -> AnthropicListModelsResponse:
        if before_id and after_id:
            raise ValueError("Failed to list models: before_id and after_id are mutually exclusive.")

        all_models = sorted(await self._get_all_models(), key=lambda model: model.identifier)
        all_ids = [model.identifier for model in all_models]

        page_limit = limit if limit is not None else 20
        if page_limit < 1:
            raise ValueError("Failed to list models: limit must be at least 1.")

        if after_id is not None:
            if after_id not in all_ids:
                raise ValueError("Failed to list models: after_id was not found.")
            start_index = all_ids.index(after_id) + 1
            end_index = start_index + page_limit
            page_models = all_models[start_index:end_index]
            has_more = end_index < len(all_models)
        elif before_id is not None:
            if before_id not in all_ids:
                raise ValueError("Failed to list models: before_id was not found.")
            end_index = all_ids.index(before_id)
            start_index = max(0, end_index - page_limit)
            page_models = all_models[start_index:end_index]
            has_more = start_index > 0
        else:
            page_models = all_models[:page_limit]
            has_more = len(all_models) > page_limit

        anthropic_models = [
            AnthropicModelInfo(
                id=model.identifier,
                display_name=model.identifier,
                created_at=datetime.fromtimestamp(model.created, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            )
            for model in page_models
        ]
        return AnthropicListModelsResponse(
            data=anthropic_models,
            has_more=has_more,
            first_id=anthropic_models[0].id if anthropic_models else None,
            last_id=anthropic_models[-1].id if anthropic_models else None,
        )

    async def google_list_models(self) -> GoogleListModelsResponse:
        # Always return OGX identifiers under the Gemini-style "models/{id}" prefix
        # so list -> retrieve round-trips for all providers (Gemini, Vertex, etc.).
        all_models = await self._get_all_models()
        google_models = [
            GoogleModelInfo(
                name=f"models/{model.identifier}",
                display_name=model.identifier,
            )
            for model in all_models
        ]
        return GoogleListModelsResponse(models=google_models)

    async def typesafe_list_models(self) -> TypeSafeListModelsResponse:
        # Serve the TypeSafe SDK (detected via the X-TypeSafe-SDK header) the subset of
        # models it can actually use: SystemOne judgment models. `name` is the OGX
        # identifier, which is what POST /v1/systemone accepts in its model field.
        all_models = await self._get_all_models()
        typesafe_models = [
            TypeSafeModelInfo(
                name=model.identifier,
                description=model.metadata.get("description", ""),
                release_date=model.metadata.get("release_date", ""),
            )
            for model in all_models
            if model.model_type == ModelType.systemone
        ]
        return TypeSafeListModelsResponse(models=typesafe_models)

    async def get_model(self, request_or_model_id: GetModelRequest | str) -> ModelWithOwner:
        # Support both the public Models API (GetModelRequest) and internal ModelStore interface (string)
        if isinstance(request_or_model_id, GetModelRequest):
            model_id = request_or_model_id.model_id
        else:
            model_id = request_or_model_id
        return await lookup_model(self, model_id)

    async def get_provider_impl(
        self, model_id: str, provider_id: str | None = None
    ) -> Inference | VectorIO | WebSearch:
        # provider_id is accepted for signature compatibility with the base table; the models
        # table always resolves the serving provider through the model registry.
        model = await lookup_model(self, model_id)
        if model.provider_id not in self.impls_by_provider_id:
            raise ValueError(f"Provider {model.provider_id} not found in the routing table")
        return self.impls_by_provider_id[model.provider_id]

    async def has_model(self, model_id: str) -> bool:
        """
        Check if a model exists in the routing table.

        :param model_id: The model identifier to check
        :return: True if the model exists, False otherwise
        """
        try:
            await lookup_model(self, model_id)
            return True
        except ModelNotFoundError:
            return False

    async def register_model(
        self,
        request: RegisterModelRequest | None = None,
        *,
        model_id: str | None = None,
        provider_model_id: str | None = None,
        provider_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        model_type: ModelType | None = None,
        model_validation: bool | None = None,
    ) -> Model:
        # Support both the public Models API (RegisterModelRequest) and the parameter-based interface
        if isinstance(request, RegisterModelRequest):
            model_id = request.model_id
            provider_model_id = request.provider_model_id
            provider_id = request.provider_id
            metadata = request.metadata or {}
            model_type = request.model_type
            model_validation = request.model_validation

        if model_id is None:
            raise ValueError("Either request or model_id must be provided")

        if provider_id is None:
            # If provider_id not specified, use the only provider if it supports this model
            if len(self.impls_by_provider_id) == 1:
                provider_id = list(self.impls_by_provider_id.keys())[0]
            else:
                raise ValueError(
                    f"Please specify a provider_id for model {model_id} since multiple providers are available: {self.impls_by_provider_id.keys()}.\n\n"
                    "Use the provider_id as a prefix to disambiguate, e.g. 'provider_id/model_id'."
                )

        provider_model_id = provider_model_id or model_id
        metadata = metadata or {}
        model_type = model_type or ModelType.llm
        if "embedding_dimension" not in metadata and model_type == ModelType.embedding:
            raise ValueError("Embedding model must have an embedding dimension in its metadata")

        # Resolve provider_model_id="auto" to an actual model from the provider
        if provider_model_id == "auto":
            provider_model_id = await self._resolve_auto_model(provider_id, model_type)
            logger.info(
                "Resolved auto model alias",
                model_id=model_id,
                provider_id=provider_id,
                resolved_provider_model_id=provider_model_id,
            )

        # Check if this is an unprefixed alias (from provider_id="all" expansion)
        # If so, use model_id directly as identifier without provider prefix
        is_unprefixed = metadata and metadata.get("_unprefixed_alias", False)
        if is_unprefixed:
            identifier = model_id
            # Remove the internal marker from metadata before storing
            metadata = {k: v for k, v in metadata.items() if k != "_unprefixed_alias"}
        else:
            # Avoid double-prefixing if model_id already contains the provider prefix
            if model_id.startswith(f"{provider_id}/"):
                identifier = model_id
            else:
                identifier = f"{provider_id}/{model_id}"

        model = ModelWithOwner(
            identifier=identifier,
            provider_resource_id=provider_model_id,
            provider_id=provider_id,
            metadata=metadata,
            model_type=model_type,
            model_validation=model_validation,
            source=RegistryEntrySource.via_register_api,
        )
        registered_model = await self.register_object(model)
        if not isinstance(registered_model, ModelWithOwner):
            raise ValueError("Failed to register model: provider did not return a model object")
        return registered_model

    async def unregister_model(
        self,
        request: UnregisterModelRequest | None = None,
        *,
        model_id: str | None = None,
    ) -> None:
        # Support both the public Models API (UnregisterModelRequest) and the parameter-based interface
        if isinstance(request, UnregisterModelRequest):
            model_id = request.model_id

        if model_id is None:
            raise ValueError("Either request or model_id must be provided")

        existing_model = await self.get_model(model_id)
        if existing_model is None:
            raise ModelNotFoundError(model_id)
        await self.unregister_object(existing_model)

    async def update_registered_models(
        self,
        provider_id: str,
        models: list[Model],
    ) -> None:
        existing_models = [m for m in await self.get_all_with_type("model") if isinstance(m, ModelWithOwner)]

        # we may have an alias for the model registered by the user (or during initialization
        # from config.yaml) that we need to keep track of
        model_ids = {}
        for existing_model in existing_models:
            if existing_model.provider_id != provider_id:
                continue
            if existing_model.source == RegistryEntrySource.via_register_api:
                model_ids[existing_model.provider_resource_id] = existing_model.identifier
                continue

            logger.debug("Unregistering model", model=existing_model.identifier)
            await self.unregister_object(existing_model)

        for model in models:
            # Determine what the identifier will be for this provider-listed model
            if model.identifier == model.provider_resource_id:
                model.identifier = f"{provider_id}/{model.provider_resource_id}"

            # Only skip if a user-registered model already has this exact identifier
            # (Different identifiers with the same provider_resource_id can coexist,
            # e.g., "claude-haiku-..." and "vllm/Qwen3-0.6B" both pointing to the same underlying model)
            if model.provider_resource_id in model_ids and model.identifier == model_ids[model.provider_resource_id]:
                logger.debug(
                    "Skipping provider-listed model (user-registered alias exists)",
                    model=model.identifier,
                    provider_resource_id=model.provider_resource_id,
                )
                continue

            logger.debug("Registering model", model=model.identifier, provider_resource_id=model.provider_resource_id)
            await self.register_object(
                ModelWithOwner(
                    identifier=model.identifier,
                    provider_resource_id=model.provider_resource_id,
                    provider_id=provider_id,
                    metadata=model.metadata,
                    model_type=model.model_type,
                    source=RegistryEntrySource.listed_from_provider,
                )
            )
