# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.


from ogx_api import (
    Api,
    InlineProviderSpec,
    ProviderSpec,
    RemoteProviderSpec,
)


def available_providers() -> list[ProviderSpec]:
    """Return the list of available inference provider specifications.

    Returns:
        List of ProviderSpec objects describing available providers
    """
    return [
        InlineProviderSpec(
            api=Api.inference,
            provider_type="inline::sentence-transformers",
            # CrossEncoder depends on torchao.quantization
            pip_packages=[
                "torch torchvision torchao>=0.12.0 --extra-index-url https://download.pytorch.org/whl/cpu",
                # Floor must match the `starter` extra in pyproject.toml -- update both
                "sentence-transformers>=6.3.0",  # Floor must match the starter extra in pyproject.toml -- update both; CPU torch so sentence-transformers doesn't pull in cuda deps
                # required by some SentenceTransformers architectures for tensor rearrange/merge ops
                "einops",
                # fast HF tokenization backend used by SentenceTransformers models
                "tokenizers",
                # safe and fast file format for storing and loading tensors
                "safetensors",
            ],
            module="ogx.providers.inline.inference.sentence_transformers",
            config_class="ogx.providers.inline.inference.sentence_transformers.config.SentenceTransformersInferenceConfig",
            description="Sentence Transformers inference provider for text embeddings and similarity search.",
        ),
        RemoteProviderSpec(
            api=Api.inference,
            adapter_type="cerebras",
            provider_type="remote::cerebras",
            pip_packages=[],
            module="ogx.providers.remote.inference.cerebras",
            config_class="ogx.providers.remote.inference.cerebras.CerebrasImplConfig",
            provider_data_validator="ogx.providers.remote.inference.cerebras.config.CerebrasProviderDataValidator",
            description="Cerebras inference provider for running models on Cerebras Cloud platform.",
        ),
        RemoteProviderSpec(
            api=Api.inference,
            adapter_type="assetfeed",
            provider_type="remote::assetfeed",
            pip_packages=[],
            module="ogx.providers.remote.inference.assetfeed",
            config_class="ogx.providers.remote.inference.assetfeed.AssetFeedImplConfig",
            provider_data_validator="ogx.providers.remote.inference.assetfeed.config.AssetFeedProviderDataValidator",
            description="AssetFeed inference provider for embeddings and OCR. The chat completions endpoint only reads text from images.",
        ),
        RemoteProviderSpec(
            api=Api.inference,
            adapter_type="mistral",
            provider_type="remote::mistral",
            pip_packages=[],
            module="ogx.providers.remote.inference.mistral",
            config_class="ogx.providers.remote.inference.mistral.MistralImplConfig",
            provider_data_validator="ogx.providers.remote.inference.mistral.config.MistralProviderDataValidator",
            description="Mistral AI inference provider for accessing Mistral models via the Mistral API.",
        ),
        RemoteProviderSpec(
            api=Api.inference,
            adapter_type="deepseek",
            provider_type="remote::deepseek",
            pip_packages=[],
            module="ogx.providers.remote.inference.deepseek",
            config_class="ogx.providers.remote.inference.deepseek.DeepSeekImplConfig",
            provider_data_validator="ogx.providers.remote.inference.deepseek.config.DeepSeekProviderDataValidator",
            description="DeepSeek inference provider for accessing DeepSeek models via the DeepSeek API.",
        ),
        RemoteProviderSpec(
            api=Api.inference,
            adapter_type="thegrid",
            provider_type="remote::thegrid",
            pip_packages=[],
            module="ogx.providers.remote.inference.thegrid",
            config_class="ogx.providers.remote.inference.thegrid.TheGridImplConfig",
            provider_data_validator="ogx.providers.remote.inference.thegrid.config.TheGridProviderDataValidator",
            description="The Grid AI inference provider for accessing market-priced inference instruments via The Grid AI API.",
        ),
        RemoteProviderSpec(
            api=Api.inference,
            adapter_type="ollama",
            provider_type="remote::ollama",
            # pip deps (typesafe-sdk, ollama) live in the base install (pyproject.toml) for user convenience.
            pip_packages=[],
            config_class="ogx.providers.remote.inference.ollama.OllamaImplConfig",
            module="ogx.providers.remote.inference.ollama",
            description="Ollama inference provider for running local models through the Ollama runtime.",
        ),
        RemoteProviderSpec(
            api=Api.inference,
            adapter_type="vllm",
            provider_type="remote::vllm",
            # pip deps (typesafe-sdk) live in the base install (pyproject.toml) for user convenience.
            pip_packages=[],
            module="ogx.providers.remote.inference.vllm",
            config_class="ogx.providers.remote.inference.vllm.VLLMInferenceAdapterConfig",
            provider_data_validator="ogx.providers.remote.inference.vllm.VLLMProviderDataValidator",
            description="Remote vLLM inference provider for connecting to vLLM servers.",
        ),
        RemoteProviderSpec(
            api=Api.inference,
            adapter_type="sglang",
            provider_type="remote::sglang",
            # pip deps (typesafe-sdk) live in the base install (pyproject.toml) for user convenience.
            pip_packages=[],
            module="ogx.providers.remote.inference.sglang",
            config_class="ogx.providers.remote.inference.sglang.SGLangInferenceAdapterConfig",
            provider_data_validator="ogx.providers.remote.inference.sglang.SGLangProviderDataValidator",
            description="Remote SGLang inference provider for connecting to SGLang servers.",
        ),
        RemoteProviderSpec(
            api=Api.inference,
            adapter_type="fireworks",
            provider_type="remote::fireworks",
            pip_packages=[],
            module="ogx.providers.remote.inference.fireworks",
            config_class="ogx.providers.remote.inference.fireworks.FireworksImplConfig",
            provider_data_validator="ogx.providers.remote.inference.fireworks.FireworksProviderDataValidator",
            description="Fireworks AI inference provider for Llama models and other AI models on the Fireworks platform.",
        ),
        RemoteProviderSpec(
            api=Api.inference,
            adapter_type="together",
            provider_type="remote::together",
            pip_packages=[
                "together>=2.36.0",
            ],
            module="ogx.providers.remote.inference.together",
            config_class="ogx.providers.remote.inference.together.TogetherImplConfig",
            provider_data_validator="ogx.providers.remote.inference.together.TogetherProviderDataValidator",
            description="Together AI inference provider for open-source models and collaborative AI development.",
        ),
        RemoteProviderSpec(
            api=Api.inference,
            adapter_type="bedrock",
            provider_type="remote::bedrock",
            pip_packages=["boto3"],
            module="ogx.providers.remote.inference.bedrock",
            config_class="ogx.providers.remote.inference.bedrock.BedrockConfig",
            provider_data_validator="ogx.providers.remote.inference.bedrock.config.BedrockProviderDataValidator",
            description=(
                "AWS Bedrock inference provider for the OpenAI-compatible runtime, "
                "with AWS credential-chain auth by default and an optional bearer-token override."
            ),
        ),
        RemoteProviderSpec(
            api=Api.inference,
            adapter_type="databricks",
            provider_type="remote::databricks",
            pip_packages=["databricks-sdk"],
            module="ogx.providers.remote.inference.databricks",
            config_class="ogx.providers.remote.inference.databricks.DatabricksImplConfig",
            provider_data_validator="ogx.providers.remote.inference.databricks.config.DatabricksProviderDataValidator",
            description="Databricks inference provider for running models on Databricks' unified analytics platform.",
        ),
        RemoteProviderSpec(
            api=Api.inference,
            adapter_type="nvidia",
            provider_type="remote::nvidia",
            # aiohttp is imported directly by the NVIDIA adapter (rerank); it is not a base dep.
            pip_packages=["aiohttp"],
            module="ogx.providers.remote.inference.nvidia",
            config_class="ogx.providers.remote.inference.nvidia.NVIDIAConfig",
            provider_data_validator="ogx.providers.remote.inference.nvidia.config.NVIDIAProviderDataValidator",
            description="NVIDIA inference provider for accessing NVIDIA NIM models and AI services.",
        ),
        RemoteProviderSpec(
            api=Api.inference,
            adapter_type="runpod",
            provider_type="remote::runpod",
            pip_packages=[],
            module="ogx.providers.remote.inference.runpod",
            config_class="ogx.providers.remote.inference.runpod.RunpodImplConfig",
            provider_data_validator="ogx.providers.remote.inference.runpod.config.RunpodProviderDataValidator",
            description="RunPod inference provider for running models on RunPod's cloud GPU platform.",
        ),
        RemoteProviderSpec(
            api=Api.inference,
            adapter_type="openai",
            provider_type="remote::openai",
            pip_packages=[],
            module="ogx.providers.remote.inference.openai",
            config_class="ogx.providers.remote.inference.openai.OpenAIConfig",
            provider_data_validator="ogx.providers.remote.inference.openai.config.OpenAIProviderDataValidator",
            description="OpenAI inference provider for accessing GPT models and other OpenAI services.",
        ),
        RemoteProviderSpec(
            api=Api.inference,
            adapter_type="anthropic",
            provider_type="remote::anthropic",
            pip_packages=[],
            module="ogx.providers.remote.inference.anthropic",
            config_class="ogx.providers.remote.inference.anthropic.AnthropicConfig",
            provider_data_validator="ogx.providers.remote.inference.anthropic.config.AnthropicProviderDataValidator",
            description="Anthropic inference provider for accessing Claude models and Anthropic's AI services.",
        ),
        RemoteProviderSpec(
            api=Api.inference,
            adapter_type="gemini",
            provider_type="remote::gemini",
            pip_packages=[],
            module="ogx.providers.remote.inference.gemini",
            config_class="ogx.providers.remote.inference.gemini.GeminiConfig",
            provider_data_validator="ogx.providers.remote.inference.gemini.config.GeminiProviderDataValidator",
            description="Google Gemini inference provider for accessing Gemini models and Google's AI services.",
        ),
        RemoteProviderSpec(
            api=Api.inference,
            adapter_type="vertexai",
            provider_type="remote::vertexai",
            pip_packages=[
                "google-genai>=1.69.0,<2",
            ],
            module="ogx.providers.remote.inference.vertexai",
            config_class="ogx.providers.remote.inference.vertexai.VertexAIConfig",
            provider_data_validator="ogx.providers.remote.inference.vertexai.config.VertexAIProviderDataValidator",
            description="""Google Vertex AI inference provider enables you to use Google's Gemini models through Google Cloud's Vertex AI platform, providing several advantages:

• Enterprise-grade security: Uses Google Cloud's security controls and IAM
• Better integration: Seamless integration with other Google Cloud services
• Advanced features: Access to additional Vertex AI features like model tuning and monitoring
• Authentication: Uses Google Cloud Application Default Credentials (ADC) instead of API keys

Configuration:
- Set VERTEX_AI_PROJECT environment variable (required)
- Set VERTEX_AI_LOCATION environment variable (optional, defaults to global)
- Use Google Cloud Application Default Credentials or service account key
- For Gemini 3 tool loops, set thought_signature_store to a shared KV backend

Authentication Setup:
Option 1 (Recommended): gcloud auth application-default login
Option 2: Set GOOGLE_APPLICATION_CREDENTIALS to service account key path

Models are automatically discovered from your Vertex AI project at startup.
Model identifiers use the full publisher path (e.g. vertexai/publishers/google/models/gemini-2.5-flash).
Short names like vertexai/gemini-2.5-flash also work in API requests.""",
        ),
        RemoteProviderSpec(
            api=Api.inference,
            adapter_type="groq",
            provider_type="remote::groq",
            pip_packages=[],
            module="ogx.providers.remote.inference.groq",
            config_class="ogx.providers.remote.inference.groq.GroqConfig",
            provider_data_validator="ogx.providers.remote.inference.groq.config.GroqProviderDataValidator",
            description="Groq inference provider for ultra-fast inference using Groq's LPU technology.",
        ),
        RemoteProviderSpec(
            api=Api.inference,
            adapter_type="llama-openai-compat",
            provider_type="remote::llama-openai-compat",
            pip_packages=[],
            module="ogx.providers.remote.inference.llama_openai_compat",
            config_class="ogx.providers.remote.inference.llama_openai_compat.config.LlamaCompatConfig",
            provider_data_validator="ogx.providers.remote.inference.llama_openai_compat.config.LlamaProviderDataValidator",
            description="Llama OpenAI-compatible provider for using Llama models with OpenAI API format.",
        ),
        RemoteProviderSpec(
            api=Api.inference,
            adapter_type="meta",
            provider_type="remote::meta",
            pip_packages=[],
            module="ogx.providers.remote.inference.meta",
            config_class="ogx.providers.remote.inference.meta.MetaConfig",
            provider_data_validator="ogx.providers.remote.inference.meta.config.MetaProviderDataValidator",
            description="Meta AI inference provider for the OpenAI-compatible api.meta.ai endpoint, with native Chat Completions, Responses, and Messages API support.",
        ),
        RemoteProviderSpec(
            api=Api.inference,
            adapter_type="sambanova",
            provider_type="remote::sambanova",
            pip_packages=[],
            module="ogx.providers.remote.inference.sambanova",
            config_class="ogx.providers.remote.inference.sambanova.SambaNovaImplConfig",
            provider_data_validator="ogx.providers.remote.inference.sambanova.config.SambaNovaProviderDataValidator",
            description="SambaNova inference provider for running models on SambaNova's dataflow architecture.",
        ),
        RemoteProviderSpec(
            api=Api.inference,
            adapter_type="watsonx",
            provider_type="remote::watsonx",
            pip_packages=[],
            module="ogx.providers.remote.inference.watsonx",
            config_class="ogx.providers.remote.inference.watsonx.WatsonXConfig",
            provider_data_validator="ogx.providers.remote.inference.watsonx.config.WatsonXProviderDataValidator",
            description="IBM WatsonX inference provider for accessing AI models on IBM's WatsonX platform.",
        ),
        RemoteProviderSpec(
            api=Api.inference,
            provider_type="remote::azure",
            adapter_type="azure",
            pip_packages=[],
            module="ogx.providers.remote.inference.azure",
            config_class="ogx.providers.remote.inference.azure.AzureConfig",
            provider_data_validator="ogx.providers.remote.inference.azure.config.AzureProviderDataValidator",
            description="""
Azure OpenAI inference provider for accessing GPT models and other Azure services.
Provider documentation
https://learn.microsoft.com/en-us/azure/ai-foundry/openai/overview
""",
        ),
        RemoteProviderSpec(
            api=Api.inference,
            provider_type="remote::oci",
            adapter_type="oci",
            pip_packages=["oci"],
            module="ogx.providers.remote.inference.oci",
            config_class="ogx.providers.remote.inference.oci.config.OCIConfig",
            provider_data_validator="ogx.providers.remote.inference.oci.config.OCIProviderDataValidator",
            description="""
Oracle Cloud Infrastructure (OCI) Generative AI inference provider for accessing OCI's Generative AI Platform-as-a-Service models.
Provider documentation
https://docs.oracle.com/en-us/iaas/Content/generative-ai/home.htm
""",
        ),
        RemoteProviderSpec(
            api=Api.inference,
            adapter_type="text-embeddings-inference",
            provider_type="remote::text-embeddings-inference",
            # pip deps live in the base install (pyproject.toml) for user convenience.
            pip_packages=[],
            module="ogx.providers.remote.inference.text_embeddings_inference",
            config_class="ogx.providers.remote.inference.text_embeddings_inference.config.TextEmbeddingsInferenceConfig",
            description="HuggingFace Text-Embeddings-Inference provider for embedding models served by a TEI server via its OpenAI-compatible /v1 endpoint.",
        ),
        RemoteProviderSpec(
            api=Api.inference,
            adapter_type="llama-cpp-server",
            provider_type="remote::llama-cpp-server",
            # pip deps (typesafe-sdk) live in the base install (pyproject.toml) for user convenience.
            pip_packages=[],
            module="ogx.providers.remote.inference.llama_cpp_server",
            config_class="ogx.providers.remote.inference.llama_cpp_server.config.LlamaCppServerConfig",
            description="llama.cpp inference provider for connecting to llama.cpp servers with OpenAI-compatible API.",
        ),
        RemoteProviderSpec(
            api=Api.inference,
            adapter_type="typesafe",
            provider_type="remote::typesafe",
            pip_packages=[],
            module="ogx.providers.remote.inference.typesafe",
            config_class="ogx.providers.remote.inference.typesafe.config.TypeSafeConfig",
            provider_data_validator="ogx.providers.remote.inference.typesafe.config.TypeSafeProviderDataValidator",
            description=(
                "TypeSafe inference provider for SystemOne (judgment/decision) models. "
                "Serves POST /v1/systemone and registers ModelType.systemone models via the official typesafe SDK."
            ),
        ),
    ]
