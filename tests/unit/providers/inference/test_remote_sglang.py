# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

import pytest
from openai.types.chat import ChatCompletion
from pydantic import SecretStr

from ogx.providers.inline.responses.builtin.responses.types import AssistantMessageWithReasoning
from ogx.providers.remote.inference.sglang.config import SGLangInferenceAdapterConfig
from ogx.providers.remote.inference.sglang.sglang import SGLangInferenceAdapter
from ogx.providers.utils.inference.systemone import LOCAL_ENGINE_API_KEY
from ogx_api import (
    HealthStatus,
    ModelType,
    OpenAIChatCompletion,
    OpenAIChatCompletionChunk,
    OpenAIChatCompletionRequestWithExtraBody,
    OpenAIChatCompletionResponseMessage,
    OpenAIChoice,
    OpenAIUserMessageParam,
    SystemOneRequest,
    SystemOneResponse,
)
from ogx_api.inference import RerankRequest

# Unit tests for the remote SGLang provider. They cover what is specific to
# SGLang's HTTP surface (health probe, rerank wire format, reasoning history);
# API-level behaviour is covered by tests/integration/inference/.
#
# pytest tests/unit/providers/inference/test_remote_sglang.py -v


def _adapter(**config) -> SGLangInferenceAdapter:
    config.setdefault("base_url", "http://mocked.localhost:30000/v1")
    adapter = SGLangInferenceAdapter(config=SGLangInferenceAdapterConfig(**config))
    adapter.__provider_id__ = "sglang"
    return adapter


def _mock_client(mock_client_class, response):
    client = MagicMock()
    client.get = AsyncMock(return_value=response)
    client.post = AsyncMock(return_value=response)
    mock_client_class.return_value.__aenter__.return_value = client
    return client


async def test_initialize_requires_base_url():
    adapter = SGLangInferenceAdapter(config=SGLangInferenceAdapterConfig())
    with pytest.raises(ValueError, match="SGLANG_URL"):
        await adapter.initialize()


@pytest.mark.parametrize(
    "base_url, expected",
    [
        ("http://localhost:30000/v1", "http://localhost:30000"),
        ("http://localhost:30000/v1/", "http://localhost:30000"),
        ("http://localhost:30000", "http://localhost:30000"),
        ("http://localhost:30000/", "http://localhost:30000"),
    ],
)
def test_server_root_strips_version(base_url, expected):
    assert _adapter(base_url=base_url)._get_base_url_without_version() == expected


async def test_health_probes_server_root():
    adapter = _adapter(base_url="http://localhost:30000/v1/")
    with patch("httpx2.AsyncClient") as mock_client_class:
        response = MagicMock()
        response.raise_for_status.return_value = None
        client = _mock_client(mock_client_class, response)

        health = await adapter.health()

    assert health["status"] == HealthStatus.OK
    client.get.assert_called_once_with("http://localhost:30000/health")


async def test_health_reports_connection_errors():
    adapter = _adapter()
    with patch("httpx2.AsyncClient") as mock_client_class:
        client = MagicMock()
        client.get.side_effect = Exception("Connection failed")
        mock_client_class.return_value.__aenter__.return_value = client

        health = await adapter.health()

    assert health["status"] == HealthStatus.ERROR
    assert "Health check failed: Connection failed" in health["message"]


def test_models_are_classified_with_models_dev():
    adapter = _adapter()
    assert adapter.construct_model_from_identifier("text-embedding-3-large").model_type == ModelType.embedding
    assert adapter.construct_model_from_identifier("text-embedding-3-large").provider_id == "sglang"
    assert adapter.construct_model_from_identifier("zai-org/GLM-5.3-Flash").model_type == ModelType.llm


async def test_chat_completion_applies_configured_max_tokens():
    adapter = _adapter(max_tokens=512)
    captured = {}

    async def fake_super(params):
        captured["params"] = params
        return MagicMock()

    with patch.object(
        SGLangInferenceAdapter.__mro__[2], "openai_chat_completion", new=AsyncMock(side_effect=fake_super)
    ):
        await adapter.openai_chat_completion(
            OpenAIChatCompletionRequestWithExtraBody(
                model="m", messages=[OpenAIUserMessageParam(role="user", content="hi")]
            )
        )

    assert captured["params"].max_tokens == 512


def _tool_call(index: int, name: str) -> dict:
    return {"index": index, "id": f"call_{name}", "function": {"name": name, "arguments": "{}"}}


def _two_call_message() -> dict:
    return {"role": "assistant", "tool_calls": [_tool_call(0, "get_weather"), _tool_call(1, "get_time")]}


def _params_with(ptc) -> OpenAIChatCompletionRequestWithExtraBody:
    return OpenAIChatCompletionRequestWithExtraBody(
        model="m", messages=[OpenAIUserMessageParam(role="user", content="hi")], parallel_tool_calls=ptc
    )


async def test_parallel_tool_calls_false_truncates_non_streaming():
    """The server ignores the flag, so the adapter truncates to the first call."""
    adapter = _adapter()
    completion = OpenAIChatCompletion.model_validate(
        {
            "id": "c",
            "object": "chat.completion",
            "created": 0,
            "model": "m",
            "choices": [{"index": 0, "finish_reason": "tool_calls", "message": _two_call_message()}],
        }
    )

    async def fake_super(params):
        return completion

    with patch.object(
        SGLangInferenceAdapter.__mro__[2], "openai_chat_completion", new=AsyncMock(side_effect=fake_super)
    ):
        result = await adapter.openai_chat_completion(_params_with(False))

    tool_calls = result.choices[0].message.tool_calls
    assert len(tool_calls) == 1
    assert tool_calls[0].function.name == "get_weather"


async def test_parallel_tool_calls_false_truncates_streaming():
    adapter = _adapter()

    async def source():
        yield OpenAIChatCompletionChunk.model_validate(
            {
                "id": "c",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": "m",
                "choices": [{"index": 0, "delta": {"role": "assistant", "tool_calls": [_tool_call(0, "get_weather")]}}],
            }
        )
        yield OpenAIChatCompletionChunk.model_validate(
            {
                "id": "c",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": "m",
                "choices": [{"index": 0, "delta": {"tool_calls": [_tool_call(1, "get_time")]}}],
            }
        )

    async def fake_super(params):
        return source()

    with patch.object(
        SGLangInferenceAdapter.__mro__[2], "openai_chat_completion", new=AsyncMock(side_effect=fake_super)
    ):
        stream = await adapter.openai_chat_completion(_params_with(False))
        chunks = [chunk async for chunk in stream]

    assert len(chunks) == 2
    assert chunks[0].choices[0].delta.tool_calls[0].index == 0
    assert chunks[1].choices[0].delta.tool_calls == []


@pytest.mark.parametrize("ptc", [None, True])
async def test_parallel_tool_calls_unset_or_true_leaves_calls_alone(ptc):
    adapter = _adapter()
    completion = OpenAIChatCompletion.model_validate(
        {
            "id": "c",
            "object": "chat.completion",
            "created": 0,
            "model": "m",
            "choices": [{"index": 0, "finish_reason": "tool_calls", "message": _two_call_message()}],
        }
    )

    async def fake_super(params):
        return completion

    with patch.object(
        SGLangInferenceAdapter.__mro__[2], "openai_chat_completion", new=AsyncMock(side_effect=fake_super)
    ):
        result = await adapter.openai_chat_completion(_params_with(ptc))

    assert len(result.choices[0].message.tool_calls) == 2


async def test_single_tool_call_is_left_alone_when_parallel_disabled():
    adapter = _adapter()
    completion = OpenAIChatCompletion.model_validate(
        {
            "id": "c",
            "object": "chat.completion",
            "created": 0,
            "model": "m",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {"role": "assistant", "tool_calls": [_tool_call(0, "get_weather")]},
                }
            ],
        }
    )

    async def fake_super(params):
        return completion

    with patch.object(
        SGLangInferenceAdapter.__mro__[2], "openai_chat_completion", new=AsyncMock(side_effect=fake_super)
    ):
        result = await adapter.openai_chat_completion(_params_with(False))

    assert [tc.function.name for tc in result.choices[0].message.tool_calls] == ["get_weather"]


# ---------------------------------------------------------------------------
# Thinking-off answer recovery (reasoning_effort="none")
# ---------------------------------------------------------------------------


def _none_effort_params(stream: bool = False) -> OpenAIChatCompletionRequestWithExtraBody:
    return OpenAIChatCompletionRequestWithExtraBody(
        model="m",
        messages=[OpenAIUserMessageParam(role="user", content="hi")],
        reasoning_effort="none",
        stream=stream,
    )


def _misfiled_completion() -> ChatCompletion:
    """The shape the qwen3 parser bug produces: answer in reasoning_content, content empty."""
    return ChatCompletion.model_validate(
        {
            "id": "c",
            "object": "chat.completion",
            "created": 0,
            "model": "m",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "reasoning_content": "The capital of France is **Paris**.",
                    },
                }
            ],
        }
    )


def _fake_super(response):
    async def fake_super(params):
        return response

    return patch.object(
        SGLangInferenceAdapter.__mro__[2], "openai_chat_completion", new=AsyncMock(side_effect=fake_super)
    )


async def test_reasoning_effort_none_recovers_misfiled_answer_non_streaming():
    adapter = _adapter()
    with _fake_super(_misfiled_completion()):
        result = await adapter.openai_chat_completion(_none_effort_params())

    message = result.choices[0].message
    assert message.content == "The capital of France is **Paris**."
    assert "reasoning_content" not in (message.model_extra or {})


async def test_reasoning_effort_none_leaves_answer_with_content_alone():
    completion = ChatCompletion.model_validate(
        {
            "id": "c",
            "object": "chat.completion",
            "created": 0,
            "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Paris"}}],
        }
    )
    adapter = _adapter()
    with _fake_super(completion):
        result = await adapter.openai_chat_completion(_none_effort_params())

    assert result.choices[0].message.content == "Paris"


async def test_reasoning_effort_none_recovers_misfiled_answer_streaming():
    adapter = _adapter()

    async def source():
        for text in ("The capital of ", "France is **Paris**.", " (recovered)"):
            yield OpenAIChatCompletionChunk.model_validate(
                {
                    "id": "c",
                    "object": "chat.completion.chunk",
                    "created": 0,
                    "model": "m",
                    "choices": [{"index": 0, "delta": {"role": "assistant", "reasoning_content": text}}],
                }
            )

    with _fake_super(source()):
        stream = await adapter.openai_chat_completion(_none_effort_params(stream=True))
        chunks = [chunk async for chunk in stream]

    # The held reasoning chunks are suppressed; the recovered answer is emitted once, in content.
    assert len(chunks) == 1
    assert chunks[0].choices[0].delta.content == "The capital of France is **Paris**. (recovered)"
    assert chunks[0].choices[0].finish_reason == "stop"


async def test_reasoning_effort_none_flushes_held_reasoning_when_content_arrives():
    adapter = _adapter()

    async def source():
        yield OpenAIChatCompletionChunk.model_validate(
            {
                "id": "c",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": "m",
                "choices": [{"index": 0, "delta": {"role": "assistant", "reasoning_content": "thinking..."}}],
            }
        )
        yield OpenAIChatCompletionChunk.model_validate(
            {
                "id": "c",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": "m",
                "choices": [{"index": 0, "delta": {"content": "Paris"}}],
            }
        )

    with _fake_super(source()):
        stream = await adapter.openai_chat_completion(_none_effort_params(stream=True))
        chunks = [chunk async for chunk in stream]

    assert len(chunks) == 2
    assert chunks[0].choices[0].delta.reasoning_content == "thinking..."
    assert chunks[1].choices[0].delta.content == "Paris"


async def test_without_pinned_effort_the_reasoning_field_stays_passthrough_non_streaming():
    adapter = _adapter()
    with _fake_super(_misfiled_completion()):
        result = await adapter.openai_chat_completion(
            OpenAIChatCompletionRequestWithExtraBody(
                model="m", messages=[OpenAIUserMessageParam(role="user", content="hi")]
            )
        )

    message = result.choices[0].message
    assert message.content == ""
    assert message.model_extra["reasoning_content"] == "The capital of France is **Paris**."


async def test_without_pinned_effort_the_reasoning_stream_stays_passthrough():
    adapter = _adapter()

    async def source():
        yield OpenAIChatCompletionChunk.model_validate(
            {
                "id": "c",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": "m",
                "choices": [{"index": 0, "delta": {"role": "assistant", "reasoning_content": "thinking..."}}],
            }
        )

    with _fake_super(source()):
        stream = await adapter.openai_chat_completion(
            OpenAIChatCompletionRequestWithExtraBody(
                model="m", stream=True, messages=[OpenAIUserMessageParam(role="user", content="hi")]
            )
        )
        chunks = [chunk async for chunk in stream]

    assert len(chunks) == 1
    assert chunks[0].choices[0].delta.reasoning_content == "thinking..."
    assert chunks[0].choices[0].delta.content is None


async def test_reasoning_history_is_sent_as_reasoning_content():
    """SGLang reads prior-turn thinking from ``reasoning_content``, so the key must survive."""
    adapter = _adapter()
    captured = {}

    async def fake_chat_completion(params):
        captured["messages"] = params.messages

        async def chunks():
            if False:
                yield None

        return chunks()

    adapter.openai_chat_completion = fake_chat_completion
    params = OpenAIChatCompletionRequestWithExtraBody(
        model="m",
        stream=True,
        messages=[
            OpenAIUserMessageParam(role="user", content="hi"),
            AssistantMessageWithReasoning(role="assistant", content="ok", reasoning_content="thinking"),
        ],
    )
    stream = await adapter.openai_chat_completions_with_reasoning(params)
    assert [chunk async for chunk in stream] == []

    assistant = captured["messages"][1]
    assert assistant["reasoning_content"] == "thinking"
    assert "reasoning" not in assistant


async def test_non_streaming_reasoning_is_not_supported():
    adapter = _adapter()
    params = OpenAIChatCompletionRequestWithExtraBody(
        model="m", messages=[OpenAIUserMessageParam(role="user", content="hi")]
    )
    with pytest.raises(NotImplementedError):
        await adapter.openai_chat_completions_with_reasoning(params)


async def test_rerank_uses_sglang_wire_format():
    adapter = _adapter(base_url="https://sglang.example.com/v1", api_token="my-secret-token")
    adapter.get_request_provider_data = MagicMock(return_value=None)

    with patch("httpx2.AsyncClient") as mock_client_class:
        response = MagicMock()
        response.status_code = 200
        response.json.return_value = [
            {"score": 0.1, "index": 0, "meta_info": {}},
            {"score": 0.9, "index": 1, "document": "doc2"},
        ]
        client = _mock_client(mock_client_class, response)

        result = await adapter.rerank(
            RerankRequest(model="rerank-model", query="test", items=["doc1", "doc2"], max_num_results=2)
        )

    call = client.post.call_args
    assert call.args[0] == "https://sglang.example.com/v1/rerank"
    assert call.kwargs["json"] == {
        "query": "test",
        "documents": ["doc1", "doc2"],
        "top_n": 2,
    }
    assert call.kwargs["headers"]["Authorization"] == "Bearer my-secret-token"
    assert [(d.index, d.relevance_score) for d in result.data] == [(1, 0.9), (0, 0.1)]


async def test_rerank_without_token_sends_no_auth_header():
    adapter = _adapter()
    adapter.get_request_provider_data = MagicMock(return_value=None)

    with patch("httpx2.AsyncClient") as mock_client_class:
        response = MagicMock()
        response.status_code = 200
        response.json.return_value = [{"score": 0.5, "index": 0}]
        client = _mock_client(mock_client_class, response)

        await adapter.rerank(RerankRequest(model="rerank-model", query="test", items=["doc1"]))

    assert "Authorization" not in client.post.call_args.kwargs["headers"]


@pytest.mark.parametrize("body", [{"results": []}, [{"index": 0}]])
async def test_rerank_rejects_unexpected_responses(body):
    adapter = _adapter()
    adapter.get_request_provider_data = MagicMock(return_value=None)

    with patch("httpx2.AsyncClient") as mock_client_class:
        response = MagicMock()
        response.status_code = 200
        response.json.return_value = body
        _mock_client(mock_client_class, response)

        with pytest.raises(RuntimeError):
            await adapter.rerank(RerankRequest(model="rerank-model", query="test", items=["doc1"]))


async def test_rerank_passes_tls_config():
    adapter = _adapter(base_url="https://sglang.example.com/v1", network={"tls": {"verify": False}})
    adapter.get_request_provider_data = MagicMock(return_value=None)

    with patch("httpx2.AsyncClient") as mock_client_class:
        response = MagicMock()
        response.status_code = 200
        response.json.return_value = [{"score": 0.5, "index": 0}]
        _mock_client(mock_client_class, response)

        await adapter.rerank(RerankRequest(model="rerank-model", query="test", items=["doc1"]))

    assert mock_client_class.call_args.kwargs.get("verify") is False


# ---------------------------------------------------------------------------
# SystemOne (judgment)
# ---------------------------------------------------------------------------


def _judge_request() -> SystemOneRequest:
    return SystemOneRequest(
        model="Cloudflare/clef-flash",
        state="I was charged twice. Please help.",
        questions={"billing": {"type": "noul", "instructions": "Is this about billing?"}},
    )


def _judge_response() -> SystemOneResponse:
    return SystemOneResponse(
        model="Cloudflare/clef-flash",
        answers={"billing": {"type": "noul", "noul": 0.9}},
        usage={"input_tokens": 1, "output_tokens": 0},
    )


async def test_judge_forwards_to_systemone_util():
    """judge() must hit the server root (no /v1) with the local placeholder key and no network config."""
    adapter = _adapter(base_url="http://mocked.localhost:30000/v1/")
    with patch("ogx.providers.remote.inference.sglang.sglang.systemone_judge") as mock_judge:
        mock_judge.return_value = _judge_response()
        await adapter.judge(_judge_request())

    mock_judge.assert_awaited_once()
    args, kwargs = mock_judge.call_args
    assert args[0] == "http://mocked.localhost:30000"
    assert args[1] == LOCAL_ENGINE_API_KEY
    assert kwargs["network"] is None
    # SGLang's x_label_mass extension must be dropped before the strict wire validation.
    assert kwargs["extension_fields"] == frozenset({"x_label_mass"})


async def test_judge_passes_auth_credential_to_systemone_util():
    adapter = _adapter(api_token=SecretStr("top-secret"))
    with patch("ogx.providers.remote.inference.sglang.sglang.systemone_judge") as mock_judge:
        mock_judge.return_value = _judge_response()
        await adapter.judge(_judge_request())

    assert mock_judge.call_args.args[1] == "top-secret"


async def test_judge_passes_network_config_to_systemone_util():
    adapter = _adapter(network={"tls": {"verify": False}})
    with patch("ogx.providers.remote.inference.sglang.sglang.systemone_judge") as mock_judge:
        mock_judge.return_value = _judge_response()
        await adapter.judge(_judge_request())

    assert mock_judge.call_args.kwargs["network"] == adapter.config.network


@pytest.mark.parametrize(
    "identifier",
    [
        "Cloudflare/clef",
        "Cloudflare/clef-flash",
        "Cloudflare/clef-omni",
        "clef-flash",
        "perplexity-ai/pplx-decider-v1-27b",
        "perplexity-ai/pplx-decider-v1.1-27b",
        "/models/Clef-Flash",
        "togethercomputer/Tev1-0.8B-experimental",
        "Tev1-0.8B-experimental",
        "tev1-0.8b",
        "/models/TEV1-0.8B-EXPERIMENTAL",
        "togethercomputer/Tev1-7B-experimental",
        "Tev1",
        "tev1-0.8b-experimental-chat",
    ],
)
def test_construct_model_from_identifier_marks_decision_models(identifier):
    model = _adapter().construct_model_from_identifier(identifier)

    assert model.model_type == ModelType.systemone


@pytest.mark.parametrize(
    "identifier",
    [
        "Qwen/Qwen3-0.6B",
        "zai-org/GLM-5.3-Flash",
        "Cloudflare/clef-2",
        "text-embedding-3-large",
        "tev10-0.8b",
        "my-tev1-0.8b",
    ],
)
def test_construct_model_from_identifier_leaves_other_models_alone(identifier):
    model = _adapter().construct_model_from_identifier(identifier)

    assert model.model_type != ModelType.systemone


async def test_openai_chat_completion_does_not_inject_default_max_tokens_when_max_completion_tokens_set():
    """The configured default max_tokens must not be injected when the request already
    carries max_completion_tokens: strict OpenAI-compatible backends reject requests
    that set both parameters at the same time."""
    adapter = _adapter(max_tokens=8192)
    adapter.model_store = AsyncMock()
    await adapter.initialize()

    mock_client = MagicMock()
    mock_client.chat.completions.create = AsyncMock(
        return_value=OpenAIChatCompletion(
            id="chatcmpl-test",
            created=1,
            model="mock-model",
            choices=[
                OpenAIChoice(
                    message=OpenAIChatCompletionResponseMessage(content="ok"),
                    finish_reason="stop",
                    index=0,
                )
            ],
        )
    )

    params = OpenAIChatCompletionRequestWithExtraBody(
        model="mock-model",
        messages=[{"role": "user", "content": "What is the capital of France?"}],
        max_completion_tokens=512,
        stream=False,
    )

    with patch.object(SGLangInferenceAdapter, "client", new_callable=PropertyMock) as mock_client_property:
        mock_client_property.return_value = mock_client
        await adapter.openai_chat_completion(params)

    call_kwargs = mock_client.chat.completions.create.call_args.kwargs
    assert "max_tokens" not in call_kwargs
    assert call_kwargs["max_completion_tokens"] == 512
