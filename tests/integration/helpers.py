# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

import unicodedata

import pytest
from ogx_client import OgxClient, ProviderInfo

from ogx.providers.utils.inference.models_dev_registry import supports_reasoning


def normalize_text(text: str) -> str:
    """Normalize Unicode text for comparison by stripping diacritical marks and non-ASCII characters.

    Models often return typographically correct but comparison-hostile text:
    narrow no-break spaces between numbers and units (``100\\u202f°C``),
    macrons on Latin words (``sōl``), etc.  NFD-decomposing then encoding
    to ASCII strips all such variation so that simple ``in`` checks work.
    """
    return unicodedata.normalize("NFD", text).encode("ascii", "ignore").decode("ascii").lower()


def assert_text_contains(text: str, expected: str | tuple[str, ...], msg: str | None = None):
    """Assert that *expected* (a string, or any of several alternatives) appears in *text*.

    Alternatives pass when any one of them is found, after Unicode
    normalisation.
    """
    normalized = normalize_text(text)
    alternatives = (expected,) if isinstance(expected, str) else tuple(expected)
    found = any(normalize_text(candidate) in normalized for candidate in alternatives)
    expected_names = " or ".join(f"'{candidate}'" for candidate in alternatives)
    assert found, msg or f"Expected {expected_names} in text: {text}"


# Cheap/weak models (e.g. Fireworks' nemotron-lightning and the local-engine
# Qwen3-0.6B deployments) are used to exercise a provider's API surface, not to
# verify answer quality. For such a model tests still assert the shape of the
# response (the service did the work: calls happened, results came back, the
# message completed), but skip the exact-content check, since a weak model is
# not expected to produce correct answers.
_WEAK_MODEL_MARKERS = (
    "nemotron",
    "Qwen3-0.6B",
    # 0.8B class model: occasionally hallucinates trivial facts and needs
    # tool calls pinned to tool_choice="required" to call tools at all on the
    # local engine lanes. Matched by full ID so the ollama recording of the
    # same model keeps its content check.
    "llama-cpp-server/qwen3.5-0.8b",
    "vllm/Qwen/Qwen3.5-0.8B",
    "sglang/Qwen/Qwen3.5-0.8B",
)


def is_weak_model(model_id: str) -> bool:
    """Return True for models too small to be trusted with exact answers."""
    return any(marker in model_id for marker in _WEAK_MODEL_MARKERS)


def provider_from_model(client_with_models: OgxClient, model_id: str) -> ProviderInfo:
    """Resolve the provider serving *model_id*.

    A model is matched by its registered ID or by its ``provider_resource_id``
    alias; the alias wins when the two disagree.
    """
    listed_models = client_with_models.models.list().data
    models = {m.id: m for m in listed_models}
    models.update(
        {
            m.custom_metadata["provider_resource_id"]: m
            for m in listed_models
            if m.custom_metadata and "provider_resource_id" in m.custom_metadata
        }
    )

    model = models.get(model_id)
    if model is None:
        pytest.fail(
            f"Failed to resolve provider for model '{model_id}' — not found among {len(listed_models)} listed models"
        )

    provider_id = (model.custom_metadata or {}).get("provider_id")
    if provider_id is None:
        pytest.fail(f"Failed to resolve provider for model '{model_id}' — no 'provider_id' in its custom_metadata")

    providers = {p.provider_id: p for p in client_with_models.providers.list()}
    if provider_id not in providers:
        pytest.fail(f"Failed to resolve provider for model '{model_id}' — provider '{provider_id}' is not registered")
    return providers[provider_id]


def is_ollama_reasoning_model(client: OgxClient, model_id: str) -> bool:
    """Whether *model_id* is served by Ollama and reasons by default (e.g. qwen3.5:0.8b).

    The legacy /v1/completions endpoint has no reasoning control at all, and
    Ollama thinking models answer it with reasoning that exhausts the budget
    and empty content. The completion tests raise the token budget for these
    models (ollama_reasoning_completion_max_tokens); this check keeps them
    running unchanged against non-reasoning Ollama models.
    """
    provider_type = provider_from_model(client, model_id).provider_type
    return provider_type == "remote::ollama" and supports_reasoning(model_id)


def blanket_reasoning_effort(model_id: str | None) -> str | None:
    """The suite blanket's default reasoning effort for a model.

    Returns the effort value to send, or None to send no reasoning
    parameter at all.

    The gpt-5 family gets None: both of its wires reject "none" (500),
    and "minimal" -- while accepted -- measurably suppresses tool calls
    on gpt-5-nano (a forced re-record failed ~20 tool tests, with the
    model answering in plain text instead of calling; it also emitted
    0 reasoning tokens, so the parameter bought nothing). Sending
    nothing is the pre-blanket wire, which the existing gpt-5-nano
    recordings were made on and which records cleanly.
    The gpt-4o family also gets None: it is not a reasoning model, the
    azure wire rejects the argument on it outright (a measured 500
    "Unrecognized request argument supplied: reasoning_effort"), and
    the pre-blanket gpt-4o recordings were made with no reasoning
    field, which is the wire the reverted azure lane replays.
    Every other model (ollama included) keeps "none", the only value
    the local engines map to thinking off. Ollama's small Qwen models
    skip tool calls at "none" (they answer from memory in ~9/10 runs),
    so the one suite that depends on them calling -- web search -- opts
    into "low" explicitly (WEB_SEARCH_REASONING in
    tests/integration/web_search/test_web_search.py); the blanket keeps
    thinking off everywhere else, where the low effort's reasoning
    output items would break strict output-shape assertions.
    """
    if model_id:
        family = model_id.rsplit("/", 1)[-1]
        if family.startswith("gpt-5") or family.startswith("gpt-4o"):
            return None
    return "none"


def reasoning_effort_steering(model_id: str) -> dict:
    """Explicit reasoning-effort steering for chat-completion tests.

    The suite's default for non-reasoning tests is thinking off: models that
    reason by default apply their own medium reasoning effort when the
    caller sends none, which on the CPU record runners rambles past the
    client timeout even for trivial prompts. Tests that exercise reasoning
    set the effort themselves (or send none, for the passthrough test, to
    keep the server default).
    """
    if not supports_reasoning(model_id):
        return {}
    if model_id.startswith("ollama/"):
        # Workaround: Ollama does not implement tool_choice (listed as
        # unsupported in https://github.com/ollama/ollama/blob/main/docs/api/openai-compatibility.mdx;
        # see ollama/ollama#17921 and ollama/ollama#11171), so whether a tool
        # gets called is the model's own choice. With thinking off,
        # Qwen3.5-0.8B answers from memory instead of calling in ~9/10 runs
        # (the persona system prompt in the tool tests makes it worse); with
        # low effort it calls in 10/10 runs (measured on the record runner).
        # To remove: once Ollama enforces tool_choice, drop this branch so
        # ollama joins the blanket "none" below, then re-record the ollama
        # tool-test recordings (test_openai_chat_completion_with_tools,
        # streamed and unstreamed) via the record workflow.
        return {"reasoning_effort": "low"}
    # llama.cpp maps reasoning_effort "none" to enable_thinking=false;
    # any other value is a no-op template kwarg for the Qwen models and
    # leaves thinking on. SGLang (with a --reasoning-parser configured)
    # behaves the same way: "none" turns thinking off, while any other
    # value the model ignores and thinks through the whole output budget,
    # leaving the visible content empty. vLLM's request-aware qwen3
    # reasoning parser does the same: "none" keeps the model out of
    # thinking mode, while any other value leaves the server's default
    # thinking on (the legacy deepseek_r1 parser the lane used until
    # recently ignored the kwarg; see the setup-vllm action). With
    # thinking off these content tests can't overrun the output budget
    # and finish much faster on the CPU runners.
    effort = blanket_reasoning_effort(model_id)
    if effort is None:
        # The model's wires reject every blanket value (gpt-5 family):
        # send nothing rather than an invalid effort.
        return {}
    return {"reasoning_effort": effort}
