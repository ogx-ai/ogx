# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""Unit tests for previous_interaction_id conversation chaining."""

import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from ogx.core.access_control.access_control import default_policy
from ogx.core.storage.datatypes import SqliteSqlStoreConfig, SqlStoreReference
from ogx.core.storage.sqlstore.sqlstore import register_sqlstore_backends
from ogx.providers.inline.interactions.config import InteractionsConfig
from ogx.providers.inline.interactions.impl import BuiltinInteractionsImpl
from ogx.providers.utils.interactions.interactions_store import InteractionsStore
from ogx_api import (
    OpenAIChatCompletion,
    OpenAIChatCompletionChunk,
    OpenAIChatCompletionResponseMessage,
    OpenAIChatCompletionToolCall,
    OpenAIChatCompletionToolCallFunction,
    OpenAIChoice,
    OpenAIChoiceDelta,
    OpenAIChunkChoice,
)
from ogx_api.interactions.models import (
    GoogleCreateInteractionRequest,
    GoogleFunctionCallContent,
    GoogleFunctionDeclaration,
    GoogleFunctionResponseContent,
    GoogleInputTurn,
    GoogleTool,
)


@pytest.fixture
def impl():
    mock_inference = AsyncMock()
    instance = BuiltinInteractionsImpl(config=InteractionsConfig(), inference_api=mock_inference, policy=[])
    instance.store = AsyncMock()
    instance.store.get_interaction = AsyncMock(return_value=None)
    instance.store.store_interaction = AsyncMock()
    return instance


class TestPreviousInteractionId:
    async def test_chaining_reconstructs_conversation(self, impl):
        """Chaining via previous_interaction_id prepends prior context."""
        stored_data = {
            "messages": [
                {"role": "system", "content": "You are a pirate."},
                {"role": "user", "content": "What is your name?"},
            ],
            "output_text": "Arrr, I be Captain Blackbeard!",
        }
        impl.store.get_interaction = AsyncMock(return_value=stored_data)

        request = GoogleCreateInteractionRequest(
            model="m",
            input="Tell me more about yourself.",
            previous_interaction_id="interaction-first",
        )
        messages = await impl._build_messages(request)

        assert len(messages) == 4
        assert messages[0] == {"role": "system", "content": "You are a pirate."}
        assert messages[1] == {"role": "user", "content": "What is your name?"}
        assert messages[2] == {"role": "assistant", "content": "Arrr, I be Captain Blackbeard!"}
        assert messages[3] == {"role": "user", "content": "Tell me more about yourself."}

        impl.store.get_interaction.assert_called_once_with("interaction-first")

    async def test_chaining_with_nonexistent_id_raises(self, impl):
        """Referencing a non-existent interaction raises ValueError."""
        impl.store.get_interaction = AsyncMock(return_value=None)

        request = GoogleCreateInteractionRequest(
            model="m",
            input="Hello",
            previous_interaction_id="interaction-does-not-exist",
        )
        with pytest.raises(ValueError, match="not found"):
            await impl._build_messages(request)

    async def test_interaction_stored_after_non_streaming(self, impl):
        """Non-streaming responses are persisted via the store."""
        openai_resp = MagicMock()
        openai_resp.choices = [MagicMock()]
        openai_resp.choices[0].message = MagicMock()
        openai_resp.choices[0].message.content = "Hello!"
        openai_resp.choices[0].message.tool_calls = None
        openai_resp.choices[0].finish_reason = "stop"
        openai_resp.usage = MagicMock()
        openai_resp.usage.prompt_tokens = 10
        openai_resp.usage.completion_tokens = 5

        messages = [{"role": "user", "content": "Hi"}]
        result = await impl._openai_to_google(openai_resp, "m", messages)

        impl.store.store_interaction.assert_called_once()
        call_kwargs = impl.store.store_interaction.call_args.kwargs
        assert call_kwargs["interaction_id"] == result.id
        assert call_kwargs["model"] == "m"
        assert call_kwargs["messages"] == messages
        assert call_kwargs["output_text"] == "Hello!"

    async def test_interaction_stored_after_streaming(self, impl):
        """Streaming responses are persisted after the stream completes."""
        chunks = []
        for text in ["Hello", " world"]:
            chunk = MagicMock()
            chunk.choices = [MagicMock()]
            chunk.choices[0].delta = MagicMock()
            chunk.choices[0].delta.content = text
            chunk.choices[0].delta.tool_calls = None
            chunk.choices[0].finish_reason = None
            chunk.usage = None
            chunks.append(chunk)

        async def mock_stream():
            for c in chunks:
                yield c

        messages = [{"role": "user", "content": "Hi"}]
        events = []
        async for event in impl._stream_openai_to_google(mock_stream(), "m", messages):
            events.append(event)

        impl.store.store_interaction.assert_called_once()
        call_kwargs = impl.store.store_interaction.call_args.kwargs
        assert call_kwargs["messages"] == messages
        assert call_kwargs["output_text"] == "Hello world"

    async def test_multi_hop_chaining(self, impl):
        """Chain through multiple interactions preserving full history."""
        first_stored = {
            "messages": [{"role": "user", "content": "Hi"}],
            "output_text": "Hello!",
        }

        impl.store.get_interaction = AsyncMock(return_value=first_stored)

        request2 = GoogleCreateInteractionRequest(
            model="m",
            input="How are you?",
            previous_interaction_id="interaction-1",
        )
        messages2 = await impl._build_messages(request2)

        assert len(messages2) == 3
        assert messages2[0] == {"role": "user", "content": "Hi"}
        assert messages2[1] == {"role": "assistant", "content": "Hello!"}
        assert messages2[2] == {"role": "user", "content": "How are you?"}

        second_stored = {
            "messages": messages2,
            "output_text": "I'm doing well!",
        }
        impl.store.get_interaction = AsyncMock(return_value=second_stored)

        request3 = GoogleCreateInteractionRequest(
            model="m",
            input="Great to hear.",
            previous_interaction_id="interaction-2",
        )
        messages3 = await impl._build_messages(request3)

        assert len(messages3) == 5
        assert messages3[0] == {"role": "user", "content": "Hi"}
        assert messages3[1] == {"role": "assistant", "content": "Hello!"}
        assert messages3[2] == {"role": "user", "content": "How are you?"}
        assert messages3[3] == {"role": "assistant", "content": "I'm doing well!"}
        assert messages3[4] == {"role": "user", "content": "Great to hear."}


def _chat_completion_with_tool_call(content: str | None) -> OpenAIChatCompletion:
    return OpenAIChatCompletion(
        id="chatcmpl-1",
        created=0,
        model="m",
        choices=[
            OpenAIChoice(
                index=0,
                finish_reason="tool_calls",
                message=OpenAIChatCompletionResponseMessage(
                    content=content,
                    tool_calls=[
                        OpenAIChatCompletionToolCall(
                            id="call_weather_1",
                            function=OpenAIChatCompletionToolCallFunction(
                                name="get_weather", arguments='{"location": "Paris"}'
                            ),
                        )
                    ],
                ),
            )
        ],
    )


def _streamed_tool_call_chunks() -> list[OpenAIChatCompletionChunk]:
    def chunk(tool_call: OpenAIChatCompletionToolCall, finish_reason: str | None = None) -> OpenAIChatCompletionChunk:
        return OpenAIChatCompletionChunk(
            id="chatcmpl-1",
            created=0,
            model="m",
            choices=[
                OpenAIChunkChoice(
                    index=0,
                    finish_reason=finish_reason,
                    delta=OpenAIChoiceDelta(tool_calls=[tool_call]),
                )
            ],
        )

    return [
        chunk(
            OpenAIChatCompletionToolCall(
                index=0,
                id="call_weather_1",
                function=OpenAIChatCompletionToolCallFunction(name="get_weather", arguments=""),
            )
        ),
        chunk(
            OpenAIChatCompletionToolCall(
                index=0, function=OpenAIChatCompletionToolCallFunction(name="", arguments='{"location":')
            )
        ),
        chunk(
            OpenAIChatCompletionToolCall(
                index=0, function=OpenAIChatCompletionToolCallFunction(name="", arguments=' "Paris"}')
            ),
            finish_reason="tool_calls",
        ),
    ]


@pytest.fixture
async def impl_with_real_store():
    with tempfile.TemporaryDirectory() as tmpdir:
        backend_name = "sql_interactions_chaining_test"
        register_sqlstore_backends({backend_name: SqliteSqlStoreConfig(db_path=str(Path(tmpdir) / "interactions.db"))})
        inference = AsyncMock()
        inference.routing_table = None
        instance = BuiltinInteractionsImpl(config=InteractionsConfig(), inference_api=inference, policy=[])
        instance.store = InteractionsStore(
            SqlStoreReference(backend=backend_name, table_name="interactions"), default_policy()
        )
        await instance.store.initialize()
        yield instance


def _function_result_turn() -> list[GoogleInputTurn]:
    return [
        GoogleInputTurn(
            role="user",
            content=[
                GoogleFunctionResponseContent(
                    type="function_result",
                    call_id="call_weather_1",
                    name="get_weather",
                    result={"temperature_c": 18},
                )
            ],
        )
    ]


def _assert_tool_result_follows_its_tool_call(messages: list) -> None:
    assistant, tool = messages[-2], messages[-1]
    assert tool["role"] == "tool"
    assert tool["tool_call_id"] == "call_weather_1"
    assert assistant["role"] == "assistant"
    assert assistant.get("tool_calls") == [
        {
            "id": "call_weather_1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"location": "Paris"}'},
        }
    ]


class TestChainingAfterFunctionCall:
    """A function result sent with previous_interaction_id must follow the call it answers."""

    @pytest.mark.parametrize("content", [None, "Let me check."])
    async def test_non_streaming_function_call_is_replayed(self, impl_with_real_store, content):
        impl = impl_with_real_store
        impl.inference_api.openai_chat_completion = AsyncMock(return_value=_chat_completion_with_tool_call(content))
        first = await impl.create_interaction(
            GoogleCreateInteractionRequest(model="m", input="Weather in Paris?", tools=[_WEATHER_TOOL])
        )

        messages = await impl._build_messages(
            GoogleCreateInteractionRequest(
                model="m", input=_function_result_turn(), previous_interaction_id=first.id, tools=[_WEATHER_TOOL]
            )
        )

        assert messages[0] == {"role": "user", "content": "Weather in Paris?"}
        _assert_tool_result_follows_its_tool_call(messages)
        assert messages[-2].get("content") == content

    async def test_streaming_function_call_is_replayed(self, impl_with_real_store):
        impl = impl_with_real_store

        async def stream():
            for c in _streamed_tool_call_chunks():
                yield c

        impl.inference_api.openai_chat_completion = AsyncMock(return_value=stream())
        events = await impl.create_interaction(
            GoogleCreateInteractionRequest(model="m", input="Weather in Paris?", tools=[_WEATHER_TOOL], stream=True)
        )
        interaction_id = [e async for e in events][-1].interaction.id

        messages = await impl._build_messages(
            GoogleCreateInteractionRequest(
                model="m", input=_function_result_turn(), previous_interaction_id=interaction_id, tools=[_WEATHER_TOOL]
            )
        )

        _assert_tool_result_follows_its_tool_call(messages)

    async def test_text_only_interaction_still_replays_text(self, impl_with_real_store):
        impl = impl_with_real_store
        completion = _chat_completion_with_tool_call("Hello!")
        completion.choices[0].message.tool_calls = None
        impl.inference_api.openai_chat_completion = AsyncMock(return_value=completion)
        first = await impl.create_interaction(GoogleCreateInteractionRequest(model="m", input="Hi"))

        messages = await impl._build_messages(
            GoogleCreateInteractionRequest(model="m", input="How are you?", previous_interaction_id=first.id)
        )

        assert messages == [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
            {"role": "user", "content": "How are you?"},
        ]

    @pytest.mark.parametrize("content", [None, "Let me check."])
    async def test_text_reply_to_function_call_drops_unanswered_call(self, impl_with_real_store, content):
        # A client may answer a function call turn with text instead of a function
        # result. The replayed assistant message must then not carry the call, since
        # OpenAI-compatible backends require a tool message after each tool call.
        impl = impl_with_real_store
        impl.inference_api.openai_chat_completion = AsyncMock(return_value=_chat_completion_with_tool_call(content))
        first = await impl.create_interaction(
            GoogleCreateInteractionRequest(model="m", input="Weather in Paris?", tools=[_WEATHER_TOOL])
        )

        messages = await impl._build_messages(
            GoogleCreateInteractionRequest(
                model="m", input="Never mind, what about Rome?", previous_interaction_id=first.id, tools=[_WEATHER_TOOL]
            )
        )

        assert messages == [
            {"role": "user", "content": "Weather in Paris?"},
            {"role": "assistant", "content": content or ""},
            {"role": "user", "content": "Never mind, what about Rome?"},
        ]

    async def test_function_call_resent_in_input_is_not_replayed_twice(self, impl_with_real_store):
        # A client may chain and also resend the model's function call turn with the same
        # id. The call must then appear once, directly followed by its tool message.
        impl = impl_with_real_store
        impl.inference_api.openai_chat_completion = AsyncMock(return_value=_chat_completion_with_tool_call(None))
        first = await impl.create_interaction(
            GoogleCreateInteractionRequest(model="m", input="Weather in Paris?", tools=[_WEATHER_TOOL])
        )
        resent_call = GoogleInputTurn(
            role="model",
            content=[
                GoogleFunctionCallContent(
                    type="function_call", id="call_weather_1", name="get_weather", args={"location": "Paris"}
                )
            ],
        )

        messages = await impl._build_messages(
            GoogleCreateInteractionRequest(
                model="m",
                input=[resent_call, *_function_result_turn()],
                previous_interaction_id=first.id,
                tools=[_WEATHER_TOOL],
            )
        )

        _assert_tool_result_follows_its_tool_call(messages)
        assert [m.get("tool_calls") is not None for m in messages].count(True) == 1


_WEATHER_TOOL = GoogleTool(
    function_declarations=[
        GoogleFunctionDeclaration(
            name="get_weather",
            parameters={"type": "object", "properties": {"location": {"type": "string"}}},
        )
    ]
)
