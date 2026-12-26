# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.


from ogx.core.datatypes import Provider
from ogx.distributions.template import BuildProvider, DistributionTemplate
from ogx.providers.inline.web_search.placeholder.config import PlaceholderWebSearchConfig
from ogx.providers.remote.inference.deepseek.config import DEFAULT_ANTHROPIC_BASE_URL as DEEPSEEK_ANTHROPIC_BASE_URL
from ogx.providers.remote.inference.deepseek.config import DEFAULT_BASE_URL as DEEPSEEK_BASE_URL
from ogx.providers.remote.inference.llama_cpp_server.config import LlamaCppServerConfig
from ogx.providers.remote.inference.text_embeddings_inference.config import TextEmbeddingsInferenceConfig
from ogx.providers.remote.inference.thegrid.config import TheGridImplConfig
from ogx.providers.remote.inference.typesafe.config import TypeSafeConfig
from ogx.providers.remote.inference.watsonx.config import WatsonXConfig
from ogx.providers.remote.web_search.bing_search.config import BingSearchConfig
from ogx.providers.remote.web_search.brave_search.config import BraveSearchConfig
from ogx.providers.remote.web_search.exa_search.config import ExaSearchConfig
from ogx.providers.remote.web_search.nimble_search.config import NimbleSearchConfig
from ogx.providers.remote.web_search.searchapi_search.config import SearchApiSearchConfig
from ogx.providers.remote.web_search.serply_search.config import SerplySearchConfig
from ogx.providers.remote.web_search.tavily_search.config import TavilySearchConfig
from ogx_api import ConnectorInput, ModelInput, ModelType

from ..starter.starter import get_distribution_template as get_starter_distribution_template


def get_distribution_template() -> DistributionTemplate:
    """Build the CI tests distribution template with test-specific overrides.

    Returns:
        A DistributionTemplate based on the starter template with CI-specific connectors and auth config.
    """
    template = get_starter_distribution_template(name="ci-tests")
    template.description = "CI tests for OGX"

    # The TypeSafe provider serves SystemOne (judgment) models. The config spells it as a
    # `systemone` provider section; the StackConfig normalizer reads that spelling as
    # `inference` at load time (see StackConfig.normalize_systemone_to_inference).
    template.providers["systemone"] = []

    # The base config keeps only the placeholder web_search provider so the general
    # integration suites never depend on a live search key; the web_search integration
    # suite runs the web-search.yaml config, where each backend is enabled individually
    # via an env-gated provider_id.
    template.providers["web_search"] = [BuildProvider(provider_type="inline::placeholder")]

    # Pre-register a test MCP connector used by test_response_connector_resolution_mcp_tool.
    # The test starts an MCP server on port 5199 and references it by connector_id.
    test_mcp_connector = ConnectorInput(
        connector_id="test-mcp-connector",
        url="http://localhost:5199/sse",
    )

    # Azure model must be pre-registered because the recording system cannot
    # replay model-list discovery calls against the Azure endpoint in CI.
    azure_model = ModelInput(
        model_id="azure/gpt-4o",
        provider_id="${env.AZURE_API_KEY:+azure}",
        provider_model_id="gpt-4o",
        model_type=ModelType.llm,
    )

    # WatsonX model must be pre-registered because the recording system cannot
    # replay model-list discovery calls against the WatsonX endpoint in CI.
    watsonx_model = ModelInput(
        model_id="watsonx/meta-llama/llama-3-3-70b-instruct",
        provider_id="${env.WATSONX_API_KEY:+watsonx}",
        provider_model_id="meta-llama/llama-3-3-70b-instruct",
        model_type=ModelType.llm,
    )

    # The Grid AI model must be pre-registered. Its ids name market instruments
    # rather than fixed models, and the catalog is discovered from /v1/models,
    # so pinning one keeps the recorded suite deterministic.
    thegrid_model = ModelInput(
        model_id="thegrid/text-standard",
        provider_id="${env.THEGRID_API_KEY:+thegrid}",
        provider_model_id="text-standard",
        model_type=ModelType.llm,
    )

    # Vertex AI model must be pre-registered because the recording system cannot
    # replay model-list discovery calls against the Vertex AI endpoint in CI.
    vertexai_model = ModelInput(
        model_id="vertexai/publishers/google/models/gemini-2.0-flash",
        provider_id="${env.VERTEX_AI_PROJECT:+vertexai}",
        provider_model_id="publishers/google/models/gemini-2.0-flash",
        model_type=ModelType.llm,
    )

    # Bedrock model must be pre-registered because the recording system cannot
    # replay model-list discovery calls against the Bedrock endpoint in CI.
    # Gate on AWS_DEFAULT_REGION (required for both bearer-token and SigV4 modes)
    # rather than AWS_BEARER_TOKEN_BEDROCK so the model registers in OIDC/IRSA CI too.
    bedrock_model = ModelInput(
        model_id="bedrock/openai.gpt-oss-20b-1:0",
        provider_id="${env.AWS_DEFAULT_REGION:+bedrock}",
        provider_model_id="openai.gpt-oss-20b-1:0",
        model_type=ModelType.llm,
    )

    # Anthropic model must be pre-registered because the provider's model-list
    # call goes through an ad-hoc SDK client that the recorder does not
    # instrument, so the model list is never recorded and cannot be served in
    # replay (a dummy key yields zero live models instead).
    anthropic_model = ModelInput(
        model_id="anthropic/claude-haiku-5-5",
        provider_id="${env.ANTHROPIC_API_KEY:+anthropic}",
        provider_model_id="claude-haiku-5-5",
        model_type=ModelType.llm,
    )

    # Add conditional authentication config (disabled by default for CI tests)
    # This tests the conditional auth provider feature and provides a template for users
    # To enable: export AUTH_PROVIDER=enabled and configure the auth env vars
    auth_config = {
        # Authentication is disabled by default (AUTH_PROVIDER not set)
        # To enable: export AUTH_PROVIDER=enabled
        # Then configure the required auth provider settings below
        "provider_config": {
            "type": "${env.AUTH_PROVIDER:+oauth2_token}",
            "audience": "${env.AUTH_AUDIENCE:=ogx}",
            "issuer": "${env.AUTH_ISSUER:=}",
            "jwks": {
                "uri": "${env.AUTH_JWKS_URI:=}",
                "key_recheck_period": "${env.AUTH_JWKS_RECHECK_PERIOD:=3600}",
            },
            "verify_tls": "${env.AUTH_VERIFY_TLS:=true}",
        }
    }

    # Env-gated tenancy config. Defaults to DISABLED (no tenant_id column), matching
    # the stock behaviour; the Praxis migration e2e workflow flips OGX_TENANCY_MODE=single
    # + OGX_DEFAULT_TENANT_ID=<tenant> for the single-tenant leg so OGX stamps a
    # populated tenant_id column. default_tenant_id is only validated when mode=single,
    # so the empty default is safe when tenancy is disabled.
    tenancy_config = {
        "mode": "${env.OGX_TENANCY_MODE:=disabled}",
        "default_tenant_id": "${env.OGX_DEFAULT_TENANT_ID:=}",
    }

    watsonx_provider = Provider(
        provider_id="${env.WATSONX_API_KEY:+watsonx}",
        provider_type="remote::watsonx",
        config=WatsonXConfig.sample_run_config(),
    )

    # llama-cpp-server is a CI-only inference backend (see the llama-cpp-server test
    # suite). It is env-gated so it only activates when LLAMA_CPP_SERVER_URL is set,
    # which the setup-llamacpp action does by pointing at the local router.
    llama_cpp_server_provider = Provider(
        provider_id="${env.LLAMA_CPP_SERVER_URL:+llama-cpp-server}",
        provider_type="remote::llama-cpp-server",
        config=LlamaCppServerConfig.sample_run_config(),
    )
    thegrid_provider = Provider(
        provider_id="${env.THEGRID_API_KEY:+thegrid}",
        provider_type="remote::thegrid",
        config=TheGridImplConfig.sample_run_config(),
    )

    # text-embeddings-inference is a CI-only inference backend (see the
    # text-embeddings-inference test suite). It is env-gated so it only activates
    # when TEI_URL is set, which the setup-tei action does by pointing at the local server.
    text_embeddings_inference_provider = Provider(
        provider_id="${env.TEI_URL:+text-embeddings-inference}",
        provider_type="remote::text-embeddings-inference",
        config=TextEmbeddingsInferenceConfig.sample_run_config(),
    )

    # DeepSeek is not in the starter distribution; it is added here, env-gated on
    # DEEPSEEK_API_KEY, so the messages suite can run against its native /v1/messages
    # endpoint, which lives at anthropic_base_url rather than under base_url.
    deepseek_provider = Provider(
        provider_id="${env.DEEPSEEK_API_KEY:+deepseek}",
        provider_type="remote::deepseek",
        config={
            "base_url": f"${{env.DEEPSEEK_BASE_URL:={DEEPSEEK_BASE_URL}}}",
            "anthropic_base_url": f"${{env.DEEPSEEK_ANTHROPIC_BASE_URL:={DEEPSEEK_ANTHROPIC_BASE_URL}}}",
            "api_key": "${env.DEEPSEEK_API_KEY:=}",
        },
    )

    # TypeSafe serves SystemOne (judgment) models, registered under the `systemone` provider
    # section (added to the template above), which the StackConfig normalizer reads as
    # `inference`. Always present; the api_key is read from TYPESAFE_API_KEY (empty by default),
    # matching the other remote providers. Replay supplies a dummy value (see
    # integration-tests.yml) so the recorder can serve the recorded responses; record supplies a
    # real key.
    typesafe_provider = Provider(
        provider_id="typesafe",
        provider_type="remote::typesafe",
        config=TypeSafeConfig.sample_run_config(),
    )

    # The web-search.yaml run config for the web_search integration suite. Each backend
    # is env-gated on its own API key, so a run targets exactly the backends whose keys
    # are set; the placeholder is always present and listed last, so a keyless run (the
    # web-search-placeholder setup) resolves to it.
    _distro_dir = "~/.ogx/distributions/ci-tests"
    web_search_providers = [
        Provider(
            provider_id="${env.BRAVE_SEARCH_API_KEY:+brave-search}",
            provider_type="remote::brave-search",
            config=BraveSearchConfig.sample_run_config(__distro_dir__=_distro_dir),
        ),
        Provider(
            provider_id="${env.BING_API_KEY:+bing-search}",
            provider_type="remote::bing-search",
            config=BingSearchConfig.sample_run_config(__distro_dir__=_distro_dir),
        ),
        Provider(
            provider_id="${env.EXA_API_KEY:+exa-search}",
            provider_type="remote::exa-search",
            config=ExaSearchConfig.sample_run_config(__distro_dir__=_distro_dir),
        ),
        Provider(
            provider_id="${env.NIMBLE_API_KEY:+nimble-search}",
            provider_type="remote::nimble-search",
            config=NimbleSearchConfig.sample_run_config(__distro_dir__=_distro_dir),
        ),
        Provider(
            provider_id="${env.SERPLY_API_KEY:+serply-search}",
            provider_type="remote::serply-search",
            config=SerplySearchConfig.sample_run_config(__distro_dir__=_distro_dir),
        ),
        Provider(
            provider_id="${env.SEARCHAPI_API_KEY:+searchapi-search}",
            provider_type="remote::searchapi-search",
            config=SearchApiSearchConfig.sample_run_config(__distro_dir__=_distro_dir),
        ),
        Provider(
            provider_id="${env.TAVILY_SEARCH_API_KEY:+tavily-search}",
            provider_type="remote::tavily-search",
            config=TavilySearchConfig.sample_run_config(__distro_dir__=_distro_dir),
        ),
        Provider(
            provider_id="placeholder",
            provider_type="inline::placeholder",
            config=PlaceholderWebSearchConfig.sample_run_config(__distro_dir__=_distro_dir),
        ),
    ]

    web_search_run_settings = template.run_configs["config.yaml"].model_copy(deep=True)
    web_search_run_settings.provider_overrides["web_search"] = web_search_providers
    template.run_configs["web-search.yaml"] = web_search_run_settings

    for run_config in template.run_configs.values():
        # The starter's provider overrides carry the web search backends in the
        # web_search section (overrides win over the BuildProvider list above when
        # rendering); drop them from every config except web-search.yaml, where the
        # section is replaced by the env-gated providers set above.
        if run_config is not web_search_run_settings and "web_search" in run_config.provider_overrides:
            del run_config.provider_overrides["web_search"]

        if run_config.default_connectors is None:
            run_config.default_connectors = []
        run_config.default_connectors.append(test_mcp_connector)

        if run_config.default_models is None:
            run_config.default_models = []
        run_config.default_models.append(azure_model)
        run_config.default_models.append(watsonx_model)
        run_config.default_models.append(vertexai_model)
        run_config.default_models.append(bedrock_model)
        run_config.default_models.append(thegrid_model)
        run_config.default_models.append(anthropic_model)

        # Add WatsonX inference provider (vertexai is already in starter distribution)
        run_config.provider_overrides["inference"].append(watsonx_provider)
        run_config.provider_overrides["inference"].append(thegrid_provider)

        # Add the CI-only llama-cpp-server inference provider
        run_config.provider_overrides["inference"].append(llama_cpp_server_provider)

        # Add the CI-only text-embeddings-inference inference provider
        run_config.provider_overrides["inference"].append(text_embeddings_inference_provider)

        # Add the env-gated DeepSeek inference provider
        run_config.provider_overrides["inference"].append(deepseek_provider)

        # Responses guardrails need an OpenAI-compatible /v1/moderations endpoint. Only setups
        # that provide one set OGX_TEST_MODERATION_ENDPOINT (the ollama setup, through
        # scripts/moderation_shim.py); empty leaves guardrails unconfigured, which the
        # guardrail integration tests skip on.
        for responses_provider in run_config.provider_overrides.get("responses", []):
            responses_provider.config["moderation_endpoint"] = "${env.OGX_TEST_MODERATION_ENDPOINT:=}"

        # Register the TypeSafe (SystemOne judgment) provider under the `systemone` section
        run_config.provider_overrides["systemone"] = [typesafe_provider]

        # Add conditional auth config
        run_config.auth_config = auth_config

        # Add env-gated tenancy config (disabled by default)
        run_config.tenancy_config = tenancy_config

    return template
