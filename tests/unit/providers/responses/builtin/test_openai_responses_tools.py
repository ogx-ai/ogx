# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

import json
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from openai import OpenAI
from openai.types.chat.chat_completion_chunk import (
    ChatCompletionChunk,
    Choice,
    ChoiceDelta,
    ChoiceDeltaToolCall,
    ChoiceDeltaToolCallFunction,
)

from ogx.core.datatypes import VectorStoresConfig
from ogx.providers.inline.responses.builtin.responses.tool_executor import ToolExecutor
from ogx.providers.utils.responses.responses_store import (
    _OpenAIResponseObjectWithInputAndMessages,
)
from ogx.web_search import WebSearchResult
from ogx_api import (
    URL,
    GetConnectorRequest,
    ImageContentItem,
    OpenAIChatCompletionChunkWithReasoning,
    TextContentItem,
    ToolInvocationResult,
    _URLOrData,
)
from ogx_api.openai_responses import (
    OpenAIResponseInputToolFileSearch,
    OpenAIResponseInputToolFunction,
    OpenAIResponseInputToolMCP,
    OpenAIResponseInputToolNamespace,
    OpenAIResponseInputToolWebSearch,
    OpenAIResponseMCPApprovalRequest,
    OpenAIResponseMCPApprovalResponse,
    OpenAIResponseMessage,
    OpenAIResponseObjectStreamResponseContentPartDone,
    OpenAIResponseObjectStreamResponseOutputItemDone,
    OpenAIResponseObjectStreamResponseOutputTextDelta,
    OpenAIResponseReasoning,
    WebSearchToolTypes,
)
from ogx_api.responses.models import CreateResponseRequest
from ogx_api.tools import ListToolDefsResponse, ToolDef
from ogx_api.utils import create_sse_event
from ogx_api.vector_io import (
    VectorStoreContent,
    VectorStoreSearchResponse,
    VectorStoreSearchResponsePage,
)
from tests.unit.providers.responses.builtin.test_openai_responses_helpers import fake_stream


async def test_namespace_tool_flattened_to_function_tools_for_backend(openai_responses_impl, mock_inference_api):
    """Namespaced tools are accepted and flattened to function tools for the backend."""
    input_text = "Create a worktree"
    model = "meta-llama/Llama-3.1-8B-Instruct"

    mock_inference_api.openai_chat_completion.return_value = fake_stream()

    await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input=input_text,
            model=model,
            stream=False,
            tools=[
                OpenAIResponseInputToolFunction(
                    name="get_weather",
                    description="Get current temperature for a given location.",
                    parameters={"type": "object", "properties": {"location": {"type": "string"}}},
                ),
                OpenAIResponseInputToolNamespace(
                    name="codex_worktrees",
                    description="Tools in the codex_worktrees namespace.",
                    tools=[
                        OpenAIResponseInputToolFunction(
                            name="create_worktree",
                            description="Create a managed Git worktree.",
                            parameters={"type": "object", "properties": {"ref": {"type": "string"}}},
                        ),
                        OpenAIResponseInputToolFunction(
                            name="list_worktrees",
                            parameters={"type": "object", "properties": {}},
                        ),
                    ],
                ),
            ],
        )
    )

    assert mock_inference_api.openai_chat_completion.call_count == 1
    params = mock_inference_api.openai_chat_completion.call_args[0][0]
    assert params.tools is not None
    names = [tool["function"]["name"] for tool in params.tools]
    # Namespaced functions are qualified at the chat layer so same-named
    # tools from different namespaces stay distinguishable.
    assert names == ["get_weather", "codex_worktrees__create_worktree", "codex_worktrees__list_worktrees"]
    assert all(tool["type"] == "function" for tool in params.tools)


def test_function_tool_model_dump_leaks_type_discriminator():
    """Positive side of https://github.com/ogx-ai/ogx/issues/5678: the leak mechanism.

    OpenAIResponseInputToolFunction carries a `type: "function"` discriminator
    at the tool level, and model_dump() emits it. Used as-is as the inner
    FunctionDefinition, it would place `type` where the Chat Completions
    schema forbids it, so the Responses-to-Chat conversion must map fields
    explicitly instead of dumping.
    """
    input_tool = OpenAIResponseInputToolFunction(
        name="get_weather",
        description="Get current temperature for a given location.",
        parameters={"type": "object", "properties": {"location": {"type": "string"}}},
    )
    dumped = input_tool.model_dump(exclude_none=True)
    assert dumped["type"] == "function"
    assert "type" in dumped  # not a valid FunctionDefinition as-is


async def test_function_tool_backend_request_omits_type_discriminator(openai_responses_impl, mock_inference_api):
    """Negative side of https://github.com/ogx-ai/ogx/issues/5678.

    Despite the model_dump leak above, the tools sent to the backend must carry
    the `type` discriminator on the wrapper only, never inside the function
    dict, for both top-level and namespaced function tools.
    """
    mock_inference_api.openai_chat_completion.return_value = fake_stream()

    await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input="What is the weather in Paris?",
            model="meta-llama/Llama-3.1-8B-Instruct",
            stream=False,
            tools=[
                OpenAIResponseInputToolFunction(
                    name="get_weather",
                    description="Get current temperature for a given location.",
                    parameters={"type": "object", "properties": {"location": {"type": "string"}}},
                ),
                OpenAIResponseInputToolNamespace(
                    name="codex_worktrees",
                    description="Tools in the codex_worktrees namespace.",
                    tools=[
                        OpenAIResponseInputToolFunction(
                            name="create_worktree",
                            description="Create a managed Git worktree.",
                            parameters={"type": "object", "properties": {"ref": {"type": "string"}}},
                        ),
                    ],
                ),
            ],
        )
    )

    params = mock_inference_api.openai_chat_completion.call_args[0][0]
    assert params.tools is not None
    assert [tool["function"]["name"] for tool in params.tools] == [
        "get_weather",
        "codex_worktrees__create_worktree",
    ]
    for tool in params.tools:
        assert tool["type"] == "function"
        assert "type" not in tool["function"], "type discriminator leaked into function dict"


async def test_namespace_tool_call_surfaces_as_function_call(openai_responses_impl, mock_inference_api):
    """A model call to a namespaced function is matched by bare name and surfaced to the client."""
    input_text = "Create a worktree"
    model = "meta-llama/Llama-3.1-8B-Instruct"

    async def fake_stream_toolcall():
        yield ChatCompletionChunk(
            id="123",
            choices=[
                Choice(
                    index=0,
                    delta=ChoiceDelta(
                        tool_calls=[
                            ChoiceDeltaToolCall(
                                index=0,
                                id="tc_123",
                                # The chat layer sees the qualified name.
                                function=ChoiceDeltaToolCallFunction(
                                    name="codex_worktrees__create_worktree", arguments="{}"
                                ),
                                type=None,
                            )
                        ]
                    ),
                ),
            ],
            created=1,
            model=model,
            object="chat.completion.chunk",
        )

    mock_inference_api.openai_chat_completion.return_value = fake_stream_toolcall()

    result = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input=input_text,
            model=model,
            stream=True,
            tools=[
                OpenAIResponseInputToolNamespace(
                    name="codex_worktrees",
                    description="Worktree tools.",
                    tools=[
                        OpenAIResponseInputToolFunction(
                            name="create_worktree",
                            parameters={"type": "object", "properties": {}},
                        ),
                    ],
                ),
            ],
        )
    )

    chunks = [chunk async for chunk in result]
    completed_chunk = chunks[-1]
    assert completed_chunk.type == "response.completed"
    assert len(completed_chunk.response.output) == 1
    call = completed_chunk.response.output[0]
    assert call.type == "function_call"
    assert call.name == "create_worktree"
    # The namespace is echoed so clients (codex) can route the call to the handler that owns the group.
    assert call.namespace == "codex_worktrees"


def test_merge_namespace_tool_description():
    from ogx.providers.inline.responses.builtin.responses.utils import merge_namespace_tool_description

    # Both present: namespace context first, member description intact.
    assert merge_namespace_tool_description("Worktree tools.", "Create a worktree.") == (
        "Worktree tools. Create a worktree."
    )
    # Member without a description: just the namespace context.
    assert merge_namespace_tool_description("Worktree tools.", None) == "Worktree tools."
    assert merge_namespace_tool_description("Worktree tools.", "") == "Worktree tools."
    # No length limit: chat function descriptions are unbounded, so the merge
    # preserves both parts in full.
    long_ns = "x" * 5000
    assert merge_namespace_tool_description(long_ns, "Do it.") == f"{long_ns} Do it."
    assert merge_namespace_tool_description(long_ns, None) == long_ns


def test_split_qualified_tool_name():
    from ogx.providers.inline.responses.builtin.responses.utils import split_qualified_tool_name

    ns = lambda n, members: OpenAIResponseInputToolNamespace(  # noqa: E731
        name=n,
        description="d",
        tools=[OpenAIResponseInputToolFunction(name=m, parameters={"type": "object"}) for m in members],
    )

    # Qualified match returns the exact member, even when the namespace name
    # itself contains the delimiter.
    tools = [ns("a__b", ["x"])]
    assert split_qualified_tool_name("a__b__x", tools) == ("x", "a__b")
    # Two namespaces whose qualified forms collide are still exact per member.
    tools = [ns("a", ["b__x"]), ns("a__b", ["x"])]
    assert split_qualified_tool_name("a__b__x", tools) == ("b__x", "a")
    # Bare-name fallback: labeled when unambiguous.
    tools = [ns("solo", ["x"])]
    assert split_qualified_tool_name("x", tools) == ("x", "solo")
    # Bare name shared with a top-level function: no label.
    tools = [OpenAIResponseInputToolFunction(name="x", parameters={"type": "object"}), ns("solo", ["x"])]
    assert split_qualified_tool_name("x", tools) == ("x", None)
    # Bare name in two namespaces: no label.
    tools = [ns("one", ["x"]), ns("two", ["x"])]
    assert split_qualified_tool_name("x", tools) == ("x", None)
    # Unknown names pass through unchanged.
    assert split_qualified_tool_name("bogus", tools) == ("bogus", None)
    assert split_qualified_tool_name("one__bogus", tools) == ("one__bogus", None)


async def test_hallucinated_call_with_only_namespaced_tools_surfaces_to_client(
    openai_responses_impl, mock_inference_api
):
    """Namespaced tools count as client-side, so unrecognized names are surfaced, not looped."""
    input_text = "Do a thing that does not exist"
    model = "meta-llama/Llama-3.1-8B-Instruct"

    async def fake_stream_bogus():
        yield ChatCompletionChunk(
            id="123",
            choices=[
                Choice(
                    index=0,
                    delta=ChoiceDelta(
                        tool_calls=[
                            ChoiceDeltaToolCall(
                                index=0,
                                id="tc_123",
                                function=ChoiceDeltaToolCallFunction(name="totally_bogus", arguments="{}"),
                                type=None,
                            )
                        ]
                    ),
                ),
            ],
            created=1,
            model=model,
            object="chat.completion.chunk",
        )

    mock_inference_api.openai_chat_completion.return_value = fake_stream_bogus()

    result = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input=input_text,
            model=model,
            stream=True,
            tools=[
                OpenAIResponseInputToolNamespace(
                    name="solo",
                    description="Only group.",
                    tools=[
                        OpenAIResponseInputToolFunction(
                            name="real_tool",
                            parameters={"type": "object", "properties": {}},
                        ),
                    ],
                ),
            ],
        )
    )

    chunks = [chunk async for chunk in result]
    completed_chunk = chunks[-1]
    assert completed_chunk.type == "response.completed"
    assert completed_chunk.response.status == "completed"
    call = completed_chunk.response.output[0]
    assert call.type == "function_call"
    assert call.name == "totally_bogus"
    assert call.namespace is None
    # No retry loop: a single inference call.
    assert mock_inference_api.openai_chat_completion.call_count == 1


async def test_tool_choice_prefers_top_level_function_over_namespaced(openai_responses_impl, mock_inference_api):
    input_text = "Pick one"
    model = "meta-llama/Llama-3.1-8B-Instruct"

    mock_inference_api.openai_chat_completion.return_value = fake_stream()

    await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input=input_text,
            model=model,
            stream=False,
            tools=[
                OpenAIResponseInputToolFunction(name="x", parameters={"type": "object", "properties": {}}),
                OpenAIResponseInputToolNamespace(
                    name="ns",
                    description="Group.",
                    tools=[
                        OpenAIResponseInputToolFunction(name="x", parameters={"type": "object", "properties": {}}),
                    ],
                ),
            ],
            tool_choice={"type": "function", "name": "x"},
        )
    )

    params = mock_inference_api.openai_chat_completion.call_args[0][0]
    assert params.tool_choice == {"type": "function", "function": {"name": "x"}}


async def test_qualified_name_collision_rejected(openai_responses_impl, mock_inference_api):
    """A top-level function named like a qualified namespaced tool is a 400."""
    from ogx_api import InvalidParameterError

    with pytest.raises(InvalidParameterError):
        await openai_responses_impl.create_openai_response(
            CreateResponseRequest(
                input="x",
                model="meta-llama/Llama-3.1-8B-Instruct",
                stream=False,
                tools=[
                    OpenAIResponseInputToolFunction(name="ns__x", parameters={"type": "object", "properties": {}}),
                    OpenAIResponseInputToolNamespace(
                        name="ns",
                        description="Group.",
                        tools=[
                            OpenAIResponseInputToolFunction(name="x", parameters={"type": "object", "properties": {}}),
                        ],
                    ),
                ],
            )
        )


async def test_duplicate_member_names_in_one_namespace_allowed(openai_responses_impl, mock_inference_api):
    """Same member name twice in a namespace is allowed (OpenAI overload pattern)."""
    input_text = "Call the amount variant"
    model = "meta-llama/Llama-3.1-8B-Instruct"

    async def fake_stream_toolcall():
        yield ChatCompletionChunk(
            id="123",
            choices=[
                Choice(
                    index=0,
                    delta=ChoiceDelta(
                        tool_calls=[
                            ChoiceDeltaToolCall(
                                index=0,
                                id="tc_123",
                                function=ChoiceDeltaToolCallFunction(
                                    name="alpha__dup_overload", arguments='{"amount":5}'
                                ),
                                type=None,
                            )
                        ]
                    ),
                ),
            ],
            created=1,
            model=model,
            object="chat.completion.chunk",
        )

    mock_inference_api.openai_chat_completion.return_value = fake_stream_toolcall()

    result = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input=input_text,
            model=model,
            stream=True,
            reasoning=OpenAIResponseReasoning(effort="none"),
            tools=[
                OpenAIResponseInputToolNamespace(
                    name="alpha",
                    description="Probe namespace",
                    tools=[
                        OpenAIResponseInputToolFunction(
                            name="dup_overload",
                            description="No-arg variant",
                            parameters={"type": "object", "properties": {}},
                        ),
                        OpenAIResponseInputToolFunction(
                            name="dup_overload",
                            description="Amount variant",
                            parameters={
                                "type": "object",
                                "properties": {"amount": {"type": "integer"}},
                                "required": ["amount"],
                            },
                        ),
                    ],
                ),
            ],
        )
    )

    chunks = [chunk async for chunk in result]

    # Both overloads reach the chat layer under the same qualified name,
    # distinguished by their schemas.
    params = mock_inference_api.openai_chat_completion.call_args[0][0]
    qualified = [t for t in params.tools if t["function"]["name"] == "alpha__dup_overload"]
    assert len(qualified) == 2

    call = chunks[-1].response.output[0]
    assert call.type == "function_call"
    assert call.name == "dup_overload"
    assert call.namespace == "alpha"
    assert call.arguments == '{"amount":5}'


async def test_namespace_description_merged_into_chat_tools(openai_responses_impl, mock_inference_api):
    input_text = "Create a worktree"
    model = "meta-llama/Llama-3.1-8B-Instruct"

    mock_inference_api.openai_chat_completion.return_value = fake_stream()

    await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input=input_text,
            model=model,
            stream=False,
            tools=[
                OpenAIResponseInputToolNamespace(
                    name="codex_worktrees",
                    description="Worktree tools.",
                    tools=[
                        OpenAIResponseInputToolFunction(
                            name="create_worktree",
                            description="Create a managed worktree.",
                            parameters={"type": "object", "properties": {}},
                        ),
                        OpenAIResponseInputToolFunction(
                            name="list_worktrees",
                            parameters={"type": "object", "properties": {}},
                        ),
                    ],
                ),
            ],
        )
    )

    params = mock_inference_api.openai_chat_completion.call_args[0][0]
    by_name = {tool["function"]["name"]: tool["function"] for tool in params.tools}
    assert by_name["codex_worktrees__create_worktree"]["description"] == ("Worktree tools. Create a managed worktree.")
    assert by_name["codex_worktrees__list_worktrees"]["description"] == "Worktree tools."


async def test_namespaced_tool_call_identity_survives_name_collisions(openai_responses_impl, mock_inference_api):
    """Qualified chat-layer names let the exact tool be identified on collisions."""
    input_text = "Do the thing"
    model = "meta-llama/Llama-3.1-8B-Instruct"

    def dup_namespace(name: str, description: str) -> OpenAIResponseInputToolNamespace:
        return OpenAIResponseInputToolNamespace(
            name=name,
            description=description,
            tools=[
                OpenAIResponseInputToolFunction(
                    name="dup_func",
                    parameters={"type": "object", "properties": {}},
                ),
            ],
        )

    # Same bare name in two namespaces, plus a top-level function with the
    # same bare name: the qualified chat-layer name identifies the exact tool.
    tools = [
        OpenAIResponseInputToolFunction(
            name="dup_func",
            description="Top-level variant.",
            parameters={"type": "object", "properties": {}},
        ),
        dup_namespace("alpha", "First group."),
        dup_namespace("beta", "Second group."),
    ]

    cases = [
        # (chat-layer name the model calls, expected (name, namespace))
        ("dup_func", ("dup_func", None)),
        ("alpha__dup_func", ("dup_func", "alpha")),
        ("beta__dup_func", ("dup_func", "beta")),
    ]

    for called_name, (expected_name, expected_namespace) in cases:

        async def fake_stream_toolcall(called_name=called_name):
            yield ChatCompletionChunk(
                id="123",
                choices=[
                    Choice(
                        index=0,
                        delta=ChoiceDelta(
                            tool_calls=[
                                ChoiceDeltaToolCall(
                                    index=0,
                                    id="tc_123",
                                    function=ChoiceDeltaToolCallFunction(name=called_name, arguments="{}"),
                                    type=None,
                                )
                            ]
                        ),
                    ),
                ],
                created=1,
                model=model,
                object="chat.completion.chunk",
            )

        mock_inference_api.openai_chat_completion.return_value = fake_stream_toolcall()

        result = await openai_responses_impl.create_openai_response(
            CreateResponseRequest(
                input=input_text,
                model=model,
                stream=True,
                tools=tools,
            )
        )

        chunks = [chunk async for chunk in result]
        completed_chunk = chunks[-1]
        assert completed_chunk.type == "response.completed"
        call = completed_chunk.response.output[0]
        assert call.type == "function_call"
        assert call.name == expected_name
        assert call.namespace == expected_namespace


async def test_create_openai_response_with_string_input_with_tools(openai_responses_impl, mock_inference_api):
    """Test creating an OpenAI response with a simple string input and tools."""
    # Setup
    input_text = "What is the capital of Ireland?"
    model = "meta-llama/Llama-3.1-8B-Instruct"

    openai_responses_impl.web_search_api.tool_def.return_value = ToolDef(
        name="web_search",
        toolgroup_id="web_search",
        description="Search the web for information",
        input_schema={
            "type": "object",
            "properties": {"query": {"type": "string", "description": "The query to search for"}},
            "required": ["query"],
        },
    )

    openai_responses_impl.web_search_api.search.return_value = WebSearchResult(content="Dublin")

    # Execute
    for tool_name in WebSearchToolTypes:
        # Reset mock states as we loop through each tool type
        mock_inference_api.openai_chat_completion.side_effect = [
            fake_stream("tool_call_completion.yaml"),
            fake_stream(),
        ]
        openai_responses_impl.web_search_api.tool_def.reset_mock()
        openai_responses_impl.web_search_api.search.reset_mock()
        openai_responses_impl.responses_store.upsert_response_object.reset_mock()

        result = await openai_responses_impl.create_openai_response(
            CreateResponseRequest(
                input=input_text,
                model=model,
                temperature=0.1,
                tools=[
                    OpenAIResponseInputToolWebSearch(
                        type=tool_name,
                    )
                ],
            )
        )

        # Verify
        first_call = mock_inference_api.openai_chat_completion.call_args_list[0]
        first_params = first_call.args[0]
        assert first_params.messages[0].content == "What is the capital of Ireland?"
        assert first_params.tools is not None
        assert first_params.temperature == 0.1

        second_call = mock_inference_api.openai_chat_completion.call_args_list[1]
        second_params = second_call.args[0]
        # web_search results are wrapped in untrusted-content delimiters (#6263)
        # before being fed back to the model -- the raw content is no longer
        # passed through verbatim.
        assert "Dublin" in second_params.messages[-1].content
        assert second_params.temperature == 0.1

        openai_responses_impl.web_search_api.tool_def.assert_awaited_once()
        openai_responses_impl.web_search_api.search.assert_called_once_with(None, "What is the capital of Ireland?")

        openai_responses_impl.responses_store.upsert_response_object.assert_called()

        # Check that we got the content from our mocked tool execution result
        assert len(result.output) >= 1
        assert isinstance(result.output[1], OpenAIResponseMessage)
        assert result.output[1].content[0].text == "Dublin"
        assert result.output[1].content[0].annotations == []


async def test_create_openai_response_with_tool_call_type_none(openai_responses_impl, mock_inference_api):
    """Test creating an OpenAI response with a tool call response that has a type of None."""
    # Setup
    input_text = "How hot it is in San Francisco today?"
    model = "meta-llama/Llama-3.1-8B-Instruct"

    async def fake_stream_toolcall():
        yield ChatCompletionChunk(
            id="123",
            choices=[
                Choice(
                    index=0,
                    delta=ChoiceDelta(
                        tool_calls=[
                            ChoiceDeltaToolCall(
                                index=0,
                                id="tc_123",
                                function=ChoiceDeltaToolCallFunction(name="get_weather", arguments="{}"),
                                type=None,
                            )
                        ]
                    ),
                ),
            ],
            created=1,
            model=model,
            object="chat.completion.chunk",
        )

    mock_inference_api.openai_chat_completion.return_value = fake_stream_toolcall()

    # Execute
    result = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input=input_text,
            model=model,
            stream=True,
            temperature=0.1,
            tools=[
                OpenAIResponseInputToolFunction(
                    name="get_weather",
                    description="Get current temperature for a given location.",
                    parameters={
                        "location": "string",
                    },
                )
            ],
        )
    )

    # Check that we got the content from our mocked tool execution result
    chunks = [chunk async for chunk in result]

    # Verify event types
    # Should have: response.created, response.in_progress, output_item.added,
    # function_call_arguments.delta, function_call_arguments.done, output_item.done, response.completed
    assert len(chunks) == 7

    event_types = [chunk.type for chunk in chunks]
    assert event_types == [
        "response.created",
        "response.in_progress",
        "response.output_item.added",
        "response.function_call_arguments.delta",
        "response.function_call_arguments.done",
        "response.output_item.done",
        "response.completed",
    ]

    # Verify inference API was called correctly (after iterating over result)
    first_call = mock_inference_api.openai_chat_completion.call_args_list[0]
    first_params = first_call.args[0]
    assert first_params.messages[0].content == input_text
    assert first_params.tools is not None
    assert first_params.temperature == 0.1

    # Check response.created event (should have empty output)
    assert len(chunks[0].response.output) == 0

    # Check response.completed event (should have the tool call)
    completed_chunk = chunks[-1]
    assert completed_chunk.type == "response.completed"
    assert len(completed_chunk.response.output) == 1
    assert completed_chunk.response.output[0].type == "function_call"
    assert completed_chunk.response.output[0].name == "get_weather"


async def test_create_openai_response_with_tool_call_function_arguments_none(openai_responses_impl, mock_inference_api):
    """Test creating an OpenAI response with tool calls that omit arguments."""

    input_text = "What is the time right now?"
    model = "meta-llama/Llama-3.1-8B-Instruct"

    async def fake_stream_toolcall():
        yield ChatCompletionChunk(
            id="123",
            choices=[
                Choice(
                    index=0,
                    delta=ChoiceDelta(
                        tool_calls=[
                            ChoiceDeltaToolCall(
                                index=0,
                                id="tc_123",
                                function=ChoiceDeltaToolCallFunction(name="get_current_time", arguments=None),
                                type=None,
                            )
                        ]
                    ),
                ),
            ],
            created=1,
            model=model,
            object="chat.completion.chunk",
        )

    def assert_common_expectations(chunks) -> None:
        first_call = mock_inference_api.openai_chat_completion.call_args_list[0]
        first_params = first_call.args[0]
        assert first_params.messages[0].content == input_text
        assert first_params.tools is not None
        assert first_params.temperature == 0.1
        assert len(chunks[0].response.output) == 0
        completed_chunk = chunks[-1]
        assert completed_chunk.type == "response.completed"
        assert len(completed_chunk.response.output) == 1
        assert completed_chunk.response.output[0].type == "function_call"
        assert completed_chunk.response.output[0].name == "get_current_time"
        assert completed_chunk.response.output[0].arguments == "{}"

    # Function does not accept arguments
    mock_inference_api.openai_chat_completion.return_value = fake_stream_toolcall()
    result = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input=input_text,
            model=model,
            stream=True,
            temperature=0.1,
            tools=[
                OpenAIResponseInputToolFunction(
                    name="get_current_time", description="Get current time for system's timezone", parameters={}
                )
            ],
        )
    )
    chunks = [chunk async for chunk in result]
    assert [chunk.type for chunk in chunks] == [
        "response.created",
        "response.in_progress",
        "response.output_item.added",
        "response.function_call_arguments.done",
        "response.output_item.done",
        "response.completed",
    ]
    assert_common_expectations(chunks)

    # Function accepts optional arguments
    mock_inference_api.openai_chat_completion.return_value = fake_stream_toolcall()
    result = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input=input_text,
            model=model,
            stream=True,
            temperature=0.1,
            tools=[
                OpenAIResponseInputToolFunction(
                    name="get_current_time",
                    description="Get current time for system's timezone",
                    parameters={"timezone": "string"},
                )
            ],
        )
    )
    chunks = [chunk async for chunk in result]
    assert [chunk.type for chunk in chunks] == [
        "response.created",
        "response.in_progress",
        "response.output_item.added",
        "response.function_call_arguments.done",
        "response.output_item.done",
        "response.completed",
    ]
    assert_common_expectations(chunks)

    # Function accepts optional arguments with additional optional fields
    mock_inference_api.openai_chat_completion.return_value = fake_stream_toolcall()
    result = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input=input_text,
            model=model,
            stream=True,
            temperature=0.1,
            tools=[
                OpenAIResponseInputToolFunction(
                    name="get_current_time",
                    description="Get current time for system's timezone",
                    parameters={"timezone": "string", "location": "string"},
                )
            ],
        )
    )
    chunks = [chunk async for chunk in result]
    assert [chunk.type for chunk in chunks] == [
        "response.created",
        "response.in_progress",
        "response.output_item.added",
        "response.function_call_arguments.done",
        "response.output_item.done",
        "response.completed",
    ]
    assert_common_expectations(chunks)
    mock_inference_api.openai_chat_completion.return_value = fake_stream_toolcall()


@patch("ogx.providers.inline.responses.builtin.responses.streaming.list_mcp_tools")
async def test_reuse_mcp_tool_list(
    mock_list_mcp_tools, openai_responses_impl, mock_responses_store, mock_inference_api
):
    """Test that mcp_list_tools can be reused where appropriate."""

    mock_inference_api.openai_chat_completion.return_value = fake_stream()
    mock_list_mcp_tools.return_value = ListToolDefsResponse(
        data=[ToolDef(name="test_tool", description="a test tool", input_schema={}, output_schema={})]
    )

    res1 = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input="What is 2+2?",
            model="meta-llama/Llama-3.1-8B-Instruct",
            store=True,
            tools=[
                OpenAIResponseInputToolFunction(name="fake", parameters=None),
                OpenAIResponseInputToolMCP(server_label="alabel", server_url="http://8.8.8.8/mcp"),
            ],
        )
    )
    args = mock_responses_store.upsert_response_object.call_args
    data = args.kwargs["response_object"].model_dump()
    data["input"] = [input_item.model_dump() for input_item in args.kwargs["input"]]
    data["messages"] = [msg.model_dump() for msg in args.kwargs["messages"]]
    stored = _OpenAIResponseObjectWithInputAndMessages(**data)
    mock_responses_store.get_response_object.return_value = stored

    res2 = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            previous_response_id=res1.id,
            input="Now what is 3+3?",
            model="meta-llama/Llama-3.1-8B-Instruct",
            store=True,
            tools=[
                OpenAIResponseInputToolMCP(server_label="alabel", server_url="http://8.8.8.8/mcp"),
            ],
        )
    )
    assert len(mock_inference_api.openai_chat_completion.call_args_list) == 2
    second_call = mock_inference_api.openai_chat_completion.call_args_list[1]
    second_params = second_call.args[0]
    tools_seen = second_params.tools
    assert len(tools_seen) == 1
    assert tools_seen[0]["function"]["name"] == "test_tool"
    assert tools_seen[0]["function"]["description"] == "a test tool"

    assert mock_list_mcp_tools.call_count == 1
    listings = [obj for obj in res2.output if obj.type == "mcp_list_tools"]
    assert len(listings) == 1
    assert listings[0].server_label == "alabel"
    assert len(listings[0].tools) == 1
    assert listings[0].tools[0].name == "test_tool"


@patch("ogx.providers.inline.responses.builtin.responses.streaming.list_mcp_tools")
async def test_mcp_tool_connector_id_resolved_to_server_url(
    mock_list_mcp_tools, openai_responses_impl, mock_responses_store, mock_inference_api, mock_connectors_api
):
    """Test that connector_id is resolved to server_url when using MCP tools."""
    from ogx_api import Connector, ConnectorType

    # Setup mock connector that will be returned when resolving connector_id
    mock_connector = Connector(
        connector_id="my-mcp-connector",
        connector_type=ConnectorType.MCP,
        url="http://resolved-mcp-server:8080/mcp",
        server_label="Resolved MCP Server",
    )
    mock_connectors_api.get_connector.return_value = mock_connector

    mock_inference_api.openai_chat_completion.return_value = fake_stream()
    mock_list_mcp_tools.return_value = ListToolDefsResponse(
        data=[ToolDef(name="resolved_tool", description="a resolved tool", input_schema={}, output_schema={})]
    )

    # Create a response using connector_id instead of server_url
    result = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input="Test connector resolution",
            model="meta-llama/Llama-3.1-8B-Instruct",
            store=True,
            tools=[
                OpenAIResponseInputToolMCP(server_label="my-label", connector_id="my-mcp-connector"),
            ],
        )
    )

    # Verify the connector_id was resolved via the connectors API. The tool's
    # authorization (None here) must be forwarded: get_connector pings the MCP
    # server to read its name/version, so authenticated connectors 401 otherwise.
    mock_connectors_api.get_connector.assert_called_once_with(
        GetConnectorRequest(connector_id="my-mcp-connector"),
        authorization=None,
    )

    # Verify list_mcp_tools was called with the resolved URL
    mock_list_mcp_tools.assert_called_once()
    call_kwargs = mock_list_mcp_tools.call_args.kwargs
    assert call_kwargs["endpoint"] == "http://resolved-mcp-server:8080/mcp"

    # Connector-resolved endpoints are admin-configured: no SSRF validation, no pinning
    assert call_kwargs["endpoint_pins"] is None

    # Verify the response contains the resolved tools
    listings = [obj for obj in result.output if obj.type == "mcp_list_tools"]
    assert len(listings) == 1
    assert listings[0].server_label == "my-label"
    assert len(listings[0].tools) == 1
    assert listings[0].tools[0].name == "resolved_tool"


async def test_resolve_mcp_connector_id_forwards_tool_authorization():
    from ogx.providers.inline.responses.builtin.responses.streaming import resolve_mcp_connector_id
    from ogx_api import Connector, ConnectorType

    connectors_api = AsyncMock()
    connectors_api.get_connector.return_value = Connector(
        connector_id="admin-connector",
        connector_type=ConnectorType.MCP,
        url="http://10.0.0.5:8080/mcp",
        server_label="Admin MCP Server",
    )
    tool = OpenAIResponseInputToolMCP(server_label="mcp", connector_id="admin-connector", authorization="secret")
    resolved = await resolve_mcp_connector_id(tool, connectors_api)

    connectors_api.get_connector.assert_awaited_once_with(
        GetConnectorRequest(connector_id="admin-connector"),
        authorization="secret",
    )
    assert resolved.server_url == "http://10.0.0.5:8080/mcp"
    assert resolved.authorization == "secret"

    # A tool that already has a server_url (and no connector_id) is untouched
    plain = OpenAIResponseInputToolMCP(server_label="mcp", server_url="http://mcp.example.com/sse")
    assert await resolve_mcp_connector_id(plain, connectors_api) is plain
    assert connectors_api.get_connector.await_count == 1


@patch("ogx.providers.inline.responses.builtin.responses.streaming.list_mcp_tools")
async def test_mcp_tool_caller_supplied_private_url_rejected_before_connection(
    mock_list_mcp_tools, openai_responses_impl, mock_responses_store, mock_inference_api
):
    """SSRF guard: a caller-supplied server_url that resolves to a private address is
    rejected (ValueError -> 400) before any connection is opened to the MCP server,
    and before the model is called."""
    mock_inference_api.openai_chat_completion.return_value = fake_stream()

    with pytest.raises(ValueError, match="private IP addresses are not allowed"):
        await openai_responses_impl.create_openai_response(
            CreateResponseRequest(
                input="What is the boiling point of myawesomeliquid in Celsius?",
                model="meta-llama/Llama-3.1-8B-Instruct",
                store=False,
                tools=[
                    OpenAIResponseInputToolMCP(server_label="internal", server_url="http://127.0.0.1:5199/sse"),
                ],
            )
        )

    mock_list_mcp_tools.assert_not_called()
    mock_inference_api.openai_chat_completion.assert_not_called()


@patch("ogx.providers.inline.responses.builtin.responses.streaming.validate_mcp_endpoint")
@patch("ogx.providers.inline.responses.builtin.responses.streaming.list_mcp_tools")
async def test_mcp_tool_public_url_is_pinned_before_list(
    mock_list_mcp_tools, mock_validate, openai_responses_impl, mock_responses_store, mock_inference_api
):
    """Caller-supplied public endpoints are re-resolved right before connecting and the
    connection is pinned to the validated IP (narrows the DNS-rebinding TOCTOU window)."""
    mock_validate.return_value = {"mcp.example.com": "93.184.216.34"}
    mock_list_mcp_tools.return_value = ListToolDefsResponse(
        data=[ToolDef(name="test_tool", description="a test tool", input_schema={}, output_schema={})]
    )
    mock_inference_api.openai_chat_completion.return_value = fake_stream()

    result = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input="What is 2+2?",
            model="meta-llama/Llama-3.1-8B-Instruct",
            store=False,
            tools=[
                OpenAIResponseInputToolMCP(server_label="mcp", server_url="http://mcp.example.com/sse"),
            ],
        )
    )

    mock_validate.assert_called_once_with("http://mcp.example.com/sse")
    list_kwargs = mock_list_mcp_tools.call_args.kwargs
    assert list_kwargs["endpoint"] == "http://mcp.example.com/sse"
    assert list_kwargs["endpoint_pins"] == {"mcp.example.com": "93.184.216.34"}
    assert any(obj.type == "mcp_list_tools" for obj in result.output)


@patch("ogx.providers.inline.responses.builtin.responses.streaming.validate_mcp_endpoint")
@patch("ogx.providers.inline.responses.builtin.responses.streaming.list_mcp_tools")
async def test_mcp_tool_connector_resolved_private_url_is_trusted(
    mock_list_mcp_tools,
    mock_validate,
    openai_responses_impl,
    mock_responses_store,
    mock_inference_api,
    mock_connectors_api,
):
    """Admin-configured connectors may point at private endpoints: they bypass SSRF
    validation and IP pinning entirely (the supported way to reach internal MCP servers)."""
    from ogx_api import Connector, ConnectorType

    mock_connector = Connector(
        connector_id="admin-connector",
        connector_type=ConnectorType.MCP,
        url="http://127.0.0.1:5199/sse",
        server_label="Admin MCP Server",
    )
    mock_connectors_api.get_connector.return_value = mock_connector
    mock_list_mcp_tools.return_value = ListToolDefsResponse(
        data=[ToolDef(name="test_tool", description="a test tool", input_schema={}, output_schema={})]
    )
    mock_inference_api.openai_chat_completion.return_value = fake_stream()

    result = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input="What is 2+2?",
            model="meta-llama/Llama-3.1-8B-Instruct",
            store=False,
            tools=[
                OpenAIResponseInputToolMCP(server_label="mcp", connector_id="admin-connector"),
            ],
        )
    )

    mock_validate.assert_not_called()
    list_kwargs = mock_list_mcp_tools.call_args.kwargs
    assert list_kwargs["endpoint"] == "http://127.0.0.1:5199/sse"
    assert list_kwargs["endpoint_pins"] is None
    assert any(obj.type == "mcp_list_tools" for obj in result.output)


@patch("ogx.providers.inline.responses.builtin.responses.streaming.validate_mcp_endpoint")
@patch("ogx.providers.inline.responses.builtin.responses.streaming.list_mcp_tools")
async def test_mcp_tool_with_connector_id_and_caller_url_treats_url_as_untrusted(
    mock_list_mcp_tools,
    mock_validate,
    openai_responses_impl,
    mock_responses_store,
    mock_inference_api,
    mock_connectors_api,
):
    """A tool carrying both a connector_id and a caller-supplied server_url is
    treated as caller-supplied: the connector is never consulted and the URL is
    validated (and pinned), so a connector_id cannot smuggle trust for a
    caller-chosen endpoint."""
    mock_validate.return_value = {"mcp.example.com": "93.184.216.34"}
    mock_list_mcp_tools.return_value = ListToolDefsResponse(
        data=[ToolDef(name="test_tool", description="a test tool", input_schema={}, output_schema={})]
    )
    mock_inference_api.openai_chat_completion.return_value = fake_stream()

    result = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input="What is 2+2?",
            model="meta-llama/Llama-3.1-8B-Instruct",
            store=False,
            tools=[
                OpenAIResponseInputToolMCP(
                    server_label="mcp",
                    connector_id="admin-connector",
                    server_url="http://mcp.example.com/sse",
                ),
            ],
        )
    )

    mock_connectors_api.get_connector.assert_not_awaited()
    mock_validate.assert_called_once_with("http://mcp.example.com/sse")
    list_kwargs = mock_list_mcp_tools.call_args.kwargs
    assert list_kwargs["endpoint"] == "http://mcp.example.com/sse"
    assert list_kwargs["endpoint_pins"] == {"mcp.example.com": "93.184.216.34"}
    assert any(obj.type == "mcp_list_tools" for obj in result.output)


@patch("ogx.providers.inline.responses.builtin.responses.streaming.list_mcp_tools")
async def test_mcp_tool_with_connector_id_and_private_caller_url_is_rejected(
    mock_list_mcp_tools, openai_responses_impl, mock_responses_store, mock_inference_api, mock_connectors_api
):
    """The private-URL variant of the same case: if the connector_id were
    (incorrectly) trusted, this would connect to the private address instead of
    raising."""
    mock_inference_api.openai_chat_completion.return_value = fake_stream()

    with pytest.raises(ValueError, match="private IP addresses are not allowed"):
        await openai_responses_impl.create_openai_response(
            CreateResponseRequest(
                input="What is 2+2?",
                model="meta-llama/Llama-3.1-8B-Instruct",
                store=False,
                tools=[
                    OpenAIResponseInputToolMCP(
                        server_label="mcp",
                        connector_id="admin-connector",
                        server_url="http://127.0.0.1:5199/sse",
                    ),
                ],
            )
        )

    mock_connectors_api.get_connector.assert_not_awaited()
    mock_list_mcp_tools.assert_not_called()
    mock_inference_api.openai_chat_completion.assert_not_called()


async def test_file_search_uses_default_search_mode_from_config(mock_vector_io_api):
    """Test that file_search tool executor passes default_search_mode from VectorStoresConfig."""
    from ogx.core.datatypes import ChunkRetrievalParams

    query = "What is machine learning?"
    vector_store_id = "test_vector_store"

    mock_vector_io_api.openai_search_vector_store.return_value = VectorStoreSearchResponsePage(
        search_query=[query],
        has_more=False,
        data=[],
    )

    # Test with hybrid mode configured
    hybrid_config = VectorStoresConfig(
        chunk_retrieval_params=ChunkRetrievalParams(default_search_mode="hybrid"),
    )
    tool_executor = ToolExecutor(
        vector_io_api=mock_vector_io_api,
        vector_stores_config=hybrid_config,
        mcp_session_manager=None,
    )

    file_search_tool = OpenAIResponseInputToolFileSearch(vector_store_ids=[vector_store_id])
    await tool_executor._execute_file_search_via_vector_store(
        query=query,
        response_file_search_tool=file_search_tool,
    )

    # Verify search_mode="hybrid" was passed in the request
    call_kwargs = mock_vector_io_api.openai_search_vector_store.call_args
    request = call_kwargs.kwargs["request"]
    assert request.search_mode == "hybrid", f"Expected search_mode='hybrid', got '{request.search_mode}'"

    # Test with default config (should use "vector")
    mock_vector_io_api.openai_search_vector_store.reset_mock()
    default_config = VectorStoresConfig()
    tool_executor_default = ToolExecutor(
        vector_io_api=mock_vector_io_api,
        vector_stores_config=default_config,
        mcp_session_manager=None,
    )

    await tool_executor_default._execute_file_search_via_vector_store(
        query=query,
        response_file_search_tool=file_search_tool,
    )

    call_kwargs = mock_vector_io_api.openai_search_vector_store.call_args
    request = call_kwargs.kwargs["request"]
    assert request.search_mode == "vector", f"Expected search_mode='vector', got '{request.search_mode}'"


async def test_file_search_results_include_chunk_metadata_attributes(mock_vector_io_api):
    """Test that file_search tool executor preserves chunk metadata attributes."""
    query = "What is machine learning?"
    vector_store_id = "test_vector_store"

    # Mock vector_io to return search results with custom attributes
    mock_vector_io_api.openai_search_vector_store.return_value = VectorStoreSearchResponsePage(
        search_query=[query],
        has_more=False,
        data=[
            VectorStoreSearchResponse(
                file_id="doc-123",
                filename="ml-intro.md",
                content=[VectorStoreContent(type="text", text="Machine learning is a subset of AI")],
                score=0.95,
                attributes={
                    "document_id": "ml-intro",
                    "source_url": "https://example.com/ml-guide",
                    "title": "Introduction to ML",
                    "author": "John Doe",
                    "year": "2024",
                },
            ),
            VectorStoreSearchResponse(
                file_id="doc-456",
                filename="dl-basics.md",
                content=[VectorStoreContent(type="text", text="Deep learning uses neural networks")],
                score=0.85,
                attributes={
                    "document_id": "dl-basics",
                    "source_url": "https://example.com/dl-guide",
                    "title": "Deep Learning Basics",
                    "category": "tutorial",
                },
            ),
        ],
    )

    # Create tool executor with mock vector_io
    tool_executor = ToolExecutor(
        vector_io_api=mock_vector_io_api,
        vector_stores_config=VectorStoresConfig(),
        mcp_session_manager=None,
    )

    # Execute the file search
    file_search_tool = OpenAIResponseInputToolFileSearch(vector_store_ids=[vector_store_id])
    result = await tool_executor._execute_file_search_via_vector_store(
        query=query,
        response_file_search_tool=file_search_tool,
    )

    mock_vector_io_api.openai_search_vector_store.assert_called_once()

    # Verify the result metadata includes chunk attributes
    assert result.metadata is not None
    assert "attributes" in result.metadata
    attributes = result.metadata["attributes"]
    assert len(attributes) == 2

    # Verify first result has all expected attributes
    attrs1 = attributes[0]
    assert attrs1["document_id"] == "ml-intro"
    assert attrs1["source_url"] == "https://example.com/ml-guide"
    assert attrs1["title"] == "Introduction to ML"
    assert attrs1["author"] == "John Doe"
    assert attrs1["year"] == "2024"

    # Verify second result has its attributes
    attrs2 = attributes[1]
    assert attrs2["document_id"] == "dl-basics"
    assert attrs2["source_url"] == "https://example.com/dl-guide"
    assert attrs2["title"] == "Deep Learning Basics"
    assert attrs2["category"] == "tutorial"

    # Verify scores and document_ids are also present
    assert result.metadata["scores"] == [0.95, 0.85]
    assert result.metadata["document_ids"] == ["doc-123", "doc-456"]
    assert result.metadata["chunks"] == [
        "Machine learning is a subset of AI",
        "Deep learning uses neural networks",
    ]


async def test_file_search_works_without_explicit_vector_stores_config(mock_vector_io_api):
    """Test that file_search works when vector_stores_config is not passed to ToolExecutor."""
    query = "What is machine learning?"
    vector_store_id = "test_vector_store"

    mock_vector_io_api.openai_search_vector_store.return_value = VectorStoreSearchResponsePage(
        search_query=[query],
        has_more=False,
        data=[
            VectorStoreSearchResponse(
                file_id="doc-123",
                filename="ml-intro.md",
                content=[VectorStoreContent(type="text", text="Machine learning is a subset of AI")],
                score=0.95,
                attributes={},
            ),
        ],
    )

    tool_executor = ToolExecutor(
        vector_io_api=mock_vector_io_api,
        mcp_session_manager=None,
    )

    file_search_tool = OpenAIResponseInputToolFileSearch(vector_store_ids=[vector_store_id])
    result = await tool_executor._execute_file_search_via_vector_store(
        query=query,
        response_file_search_tool=file_search_tool,
    )

    mock_vector_io_api.openai_search_vector_store.assert_called_once()
    assert result.content is not None


async def test_tool_call_arguments_arrive_in_subsequent_delta(openai_responses_impl, mock_inference_api):
    """Test that tool call arguments are correctly accumulated when the model streams
    arguments=None in the first delta and actual arguments in a subsequent delta.

    This is the streaming pattern used by vllm with llama3_json tool call parser:
    - Delta 1: function name + index, arguments=None
    - Delta 2: actual arguments JSON

    Regression test for bug where arguments were initialized to "{}" causing
    concatenation like '{}{"location": "..."}' which is invalid JSON.
    """
    input_text = "What is the weather in San Francisco?"
    model = "meta-llama/Llama-3.1-8B-Instruct"

    async def fake_stream_vllm_style():
        # Delta 1: function name arrives, arguments is None (vllm streaming behavior)
        yield ChatCompletionChunk(
            id="123",
            choices=[
                Choice(
                    index=0,
                    delta=ChoiceDelta(
                        tool_calls=[
                            ChoiceDeltaToolCall(
                                index=0,
                                id="tc_123",
                                function=ChoiceDeltaToolCallFunction(name="get_weather", arguments=None),
                                type="function",
                            )
                        ]
                    ),
                ),
            ],
            created=1,
            model=model,
            object="chat.completion.chunk",
        )
        # Delta 2: actual arguments arrive in subsequent chunk
        yield ChatCompletionChunk(
            id="123",
            choices=[
                Choice(
                    index=0,
                    delta=ChoiceDelta(
                        tool_calls=[
                            ChoiceDeltaToolCall(
                                index=0,
                                id=None,
                                function=ChoiceDeltaToolCallFunction(
                                    name=None, arguments='{"location": "San Francisco"}'
                                ),
                                type=None,
                            )
                        ]
                    ),
                ),
            ],
            created=1,
            model=model,
            object="chat.completion.chunk",
        )

    mock_inference_api.openai_chat_completion.return_value = fake_stream_vllm_style()

    result = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input=input_text,
            model=model,
            stream=True,
            temperature=0.1,
            tools=[
                OpenAIResponseInputToolFunction(
                    name="get_weather",
                    description="Get current temperature for a given location.",
                    parameters={
                        "type": "object",
                        "properties": {"location": {"type": "string"}},
                        "required": ["location"],
                    },
                )
            ],
        )
    )
    chunks = [chunk async for chunk in result]

    completed_chunk = chunks[-1]
    assert completed_chunk.type == "response.completed"
    assert len(completed_chunk.response.output) == 1
    assert completed_chunk.response.output[0].type == "function_call"
    assert completed_chunk.response.output[0].name == "get_weather"
    # Arguments must be valid JSON — not '{}{"location": "..."}' which was the bug
    import json

    parsed = json.loads(completed_chunk.response.output[0].arguments)
    assert parsed == {"location": "San Francisco"}


async def test_tool_call_arguments_split_across_multiple_deltas(openai_responses_impl, mock_inference_api):
    """Test that tool call arguments are correctly accumulated when streamed
    across more than two deltas (name, partial args, remaining args).
    """
    input_text = "What is the weather in Boston?"
    model = "meta-llama/Llama-3.1-8B-Instruct"

    async def fake_stream_split_args():
        # Delta 1: function name, no arguments
        yield ChatCompletionChunk(
            id="123",
            choices=[
                Choice(
                    index=0,
                    delta=ChoiceDelta(
                        tool_calls=[
                            ChoiceDeltaToolCall(
                                index=0,
                                id="tc_123",
                                function=ChoiceDeltaToolCallFunction(name="get_weather", arguments=None),
                                type="function",
                            )
                        ]
                    ),
                ),
            ],
            created=1,
            model=model,
            object="chat.completion.chunk",
        )
        # Delta 2: first part of arguments
        yield ChatCompletionChunk(
            id="123",
            choices=[
                Choice(
                    index=0,
                    delta=ChoiceDelta(
                        tool_calls=[
                            ChoiceDeltaToolCall(
                                index=0,
                                id=None,
                                function=ChoiceDeltaToolCallFunction(name=None, arguments='{"location":'),
                                type=None,
                            )
                        ]
                    ),
                ),
            ],
            created=1,
            model=model,
            object="chat.completion.chunk",
        )
        # Delta 3: remaining arguments
        yield ChatCompletionChunk(
            id="123",
            choices=[
                Choice(
                    index=0,
                    delta=ChoiceDelta(
                        tool_calls=[
                            ChoiceDeltaToolCall(
                                index=0,
                                id=None,
                                function=ChoiceDeltaToolCallFunction(name=None, arguments=' "Boston"}'),
                                type=None,
                            )
                        ]
                    ),
                ),
            ],
            created=1,
            model=model,
            object="chat.completion.chunk",
        )

    mock_inference_api.openai_chat_completion.return_value = fake_stream_split_args()

    result = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input=input_text,
            model=model,
            stream=True,
            tools=[
                OpenAIResponseInputToolFunction(
                    name="get_weather",
                    description="Get current temperature for a given location.",
                    parameters={
                        "type": "object",
                        "properties": {"location": {"type": "string"}},
                        "required": ["location"],
                    },
                )
            ],
        )
    )
    chunks = [chunk async for chunk in result]

    completed_chunk = chunks[-1]
    assert completed_chunk.type == "response.completed"
    assert completed_chunk.response.output[0].type == "function_call"
    assert completed_chunk.response.output[0].name == "get_weather"

    import json

    parsed = json.loads(completed_chunk.response.output[0].arguments)
    assert parsed == {"location": "Boston"}


async def test_tool_call_no_parameters_still_returns_empty_json(openai_responses_impl, mock_inference_api):
    """Test that a no-parameter function with arguments=None across all deltas
    still produces valid '{}' arguments at the end of streaming.
    """
    input_text = "What time is it?"
    model = "meta-llama/Llama-3.1-8B-Instruct"

    async def fake_stream_no_args():
        yield ChatCompletionChunk(
            id="123",
            choices=[
                Choice(
                    index=0,
                    delta=ChoiceDelta(
                        tool_calls=[
                            ChoiceDeltaToolCall(
                                index=0,
                                id="tc_123",
                                function=ChoiceDeltaToolCallFunction(name="get_current_time", arguments=None),
                                type="function",
                            )
                        ]
                    ),
                ),
            ],
            created=1,
            model=model,
            object="chat.completion.chunk",
        )

    mock_inference_api.openai_chat_completion.return_value = fake_stream_no_args()

    result = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input=input_text,
            model=model,
            stream=True,
            tools=[
                OpenAIResponseInputToolFunction(
                    name="get_current_time",
                    description="Get the current time",
                    parameters={},
                )
            ],
        )
    )
    chunks = [chunk async for chunk in result]

    completed_chunk = chunks[-1]
    assert completed_chunk.type == "response.completed"
    assert completed_chunk.response.output[0].type == "function_call"
    assert completed_chunk.response.output[0].name == "get_current_time"
    # No-parameter functions should produce valid empty JSON
    import json

    parsed = json.loads(completed_chunk.response.output[0].arguments)
    assert parsed == {}


async def test_function_tool_strict_field_excluded_when_none(openai_responses_impl, mock_inference_api):
    """Test that function tool 'strict' field is excluded when None (fix for #4617)."""
    input_text = "What is the weather?"
    model = "meta-llama/Llama-3.1-8B-Instruct"

    # Mock inference response
    mock_inference_api.openai_chat_completion.return_value = fake_stream()

    # Execute with function tool that has strict=None (default)
    await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input=input_text,
            model=model,
            stream=False,
            tools=[
                OpenAIResponseInputToolFunction(
                    type="function",
                    name="get_weather",
                    description="Get weather information",
                    parameters={
                        "type": "object",
                        "properties": {"location": {"type": "string"}},
                        "required": ["location"],
                    },
                    # strict is None by default
                )
            ],
        )
    )

    # Verify the call was made
    assert mock_inference_api.openai_chat_completion.call_count == 1
    params = mock_inference_api.openai_chat_completion.call_args[0][0]

    # Verify tools were passed
    assert params.tools is not None
    assert len(params.tools) == 1

    # Critical: verify 'strict' field is NOT present when it's None
    # This prevents "strict: null" from being sent to OpenAI API
    tool_function = params.tools[0]["function"]
    assert "strict" not in tool_function, (
        "strict field should be excluded when None to avoid OpenAI API validation error"
    )

    # Verify other fields are present
    assert tool_function["name"] == "get_weather"
    assert tool_function["description"] == "Get weather information"
    assert tool_function["parameters"] is not None


async def test_function_tool_strict_field_included_when_set(openai_responses_impl, mock_inference_api):
    """Test that function tool 'strict' field is included when explicitly set."""
    input_text = "What is the weather?"
    model = "meta-llama/Llama-3.1-8B-Instruct"

    # Mock inference response
    mock_inference_api.openai_chat_completion.return_value = fake_stream()

    # Execute with function tool that has strict=True
    await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input=input_text,
            model=model,
            stream=False,
            tools=[
                OpenAIResponseInputToolFunction(
                    type="function",
                    name="get_weather",
                    description="Get weather information",
                    parameters={
                        "type": "object",
                        "properties": {"location": {"type": "string"}},
                        "required": ["location"],
                    },
                    strict=True,  # Explicitly set to True
                )
            ],
        )
    )

    # Verify the call was made
    assert mock_inference_api.openai_chat_completion.call_count == 1
    params = mock_inference_api.openai_chat_completion.call_args[0][0]

    # Verify tools were passed
    assert params.tools is not None
    assert len(params.tools) == 1

    # Verify 'strict' field IS present when explicitly set
    tool_function = params.tools[0]["function"]
    assert "strict" in tool_function, "strict field should be included when explicitly set"
    assert tool_function["strict"] is True, "strict field should have the correct value"

    # Verify other fields are present
    assert tool_function["name"] == "get_weather"
    assert tool_function["description"] == "Get weather information"


async def test_function_tool_strict_false_included(openai_responses_impl, mock_inference_api):
    """Test that function tool 'strict' field is included when set to False."""
    input_text = "What is the weather?"
    model = "meta-llama/Llama-3.1-8B-Instruct"

    # Mock inference response
    mock_inference_api.openai_chat_completion.return_value = fake_stream()

    # Execute with function tool that has strict=False
    await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input=input_text,
            model=model,
            stream=False,
            tools=[
                OpenAIResponseInputToolFunction(
                    type="function",
                    name="get_weather",
                    description="Get weather information",
                    parameters={
                        "type": "object",
                        "properties": {"location": {"type": "string"}},
                        "required": ["location"],
                    },
                    strict=False,  # Explicitly set to False
                )
            ],
        )
    )

    # Verify the call was made
    assert mock_inference_api.openai_chat_completion.call_count == 1
    params = mock_inference_api.openai_chat_completion.call_args[0][0]

    # Verify 'strict' field IS present and set to False
    tool_function = params.tools[0]["function"]
    assert "strict" in tool_function, "strict field should be included when explicitly set to False"
    assert tool_function["strict"] is False, "strict field should be False"


async def test_file_search_citation_populated_when_model_cites_inline(
    openai_responses_impl, mock_inference_api, mock_vector_io_api
):
    """Regression test for annotations never being populated for file_search results.

    Round 1: the model calls file_search. Round 2: the model answers, citing the
    retrieved file with the instructed `<|file-id|>` marker. The final response's
    output_text annotations should contain a matching file_citation.
    """
    mock_vector_io_api.openai_search_vector_store.return_value = VectorStoreSearchResponsePage(
        search_query=["What is global warming?"],
        has_more=False,
        data=[
            VectorStoreSearchResponse(
                file_id="file-abc123",
                filename="climate.pdf",
                score=0.9,
                content=[VectorStoreContent(type="text", text="Greenhouse gases trap heat.")],
            )
        ],
    )
    mock_inference_api.openai_chat_completion.side_effect = [
        fake_stream("file_search_tool_call_completion.yaml"),
        fake_stream("file_search_final_answer_completion.yaml"),
    ]

    result = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input="What is global warming in two lines?",
            model="ollama/llama3.2:3b",
            tools=[OpenAIResponseInputToolFileSearch(type="file_search", vector_store_ids=["vs_1"])],
        )
    )

    messages = [item for item in result.output if isinstance(item, OpenAIResponseMessage)]
    assert len(messages) == 1
    text_content = messages[0].content[0]
    assert text_content.text == "Global warming is caused by greenhouse gases."
    assert len(text_content.annotations) == 1
    assert text_content.annotations[0].file_id == "file-abc123"
    assert text_content.annotations[0].filename == "climate.pdf"


async def test_file_search_citation_falls_back_when_model_does_not_cite(
    openai_responses_impl, mock_inference_api, mock_vector_io_api
):
    """When a weak/local model ignores the citation-marker instruction entirely, the
    response should still attribute the answer to the single highest-scoring retrieved
    file rather than returning empty annotations, and rather than citing every file
    retrieved this turn (which would overstate how many sources actually back the answer).
    """
    mock_vector_io_api.openai_search_vector_store.return_value = VectorStoreSearchResponsePage(
        search_query=["What is global warming?"],
        has_more=False,
        data=[
            VectorStoreSearchResponse(
                file_id="file-abc123",
                filename="climate.pdf",
                score=0.9,
                content=[VectorStoreContent(type="text", text="Greenhouse gases trap heat.")],
            ),
            VectorStoreSearchResponse(
                file_id="file-def456",
                filename="unrelated.pdf",
                score=0.3,
                content=[VectorStoreContent(type="text", text="Some other, less relevant chunk.")],
            ),
        ],
    )

    async def uncited_final_answer():
        yield ChatCompletionChunk(
            id="chat-completion-458",
            created=1234567892,
            model="ollama/llama3.2:3b",
            object="chat.completion.chunk",
            choices=[
                Choice(
                    index=0,
                    delta=ChoiceDelta(
                        role="assistant",
                        content="Global warming is caused by greenhouse gases trapping heat.",
                    ),
                    finish_reason="stop",
                )
            ],
        )

    mock_inference_api.openai_chat_completion.side_effect = [
        fake_stream("file_search_tool_call_completion.yaml"),
        uncited_final_answer(),
    ]

    result = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input="What is global warming in two lines?",
            model="ollama/llama3.2:3b",
            tools=[OpenAIResponseInputToolFileSearch(type="file_search", vector_store_ids=["vs_1"])],
        )
    )

    messages = [item for item in result.output if isinstance(item, OpenAIResponseMessage)]
    assert len(messages) == 1
    text_content = messages[0].content[0]
    assert text_content.text == "Global warming is caused by greenhouse gases trapping heat."
    assert len(text_content.annotations) == 1
    assert text_content.annotations[0].file_id == "file-abc123"
    assert text_content.annotations[0].filename == "climate.pdf"


async def test_file_search_citation_falls_back_when_model_does_not_cite_streaming(
    openai_responses_impl, mock_inference_api, mock_vector_io_api
):
    """Same scenario as test_file_search_citation_falls_back_when_model_does_not_cite, but
    driven through the actual `stream=True` SSE path rather than the aggregated response.

    The two non-streaming citation tests above only ever inspect the final aggregated
    OpenAIResponseObject; they never consume the raw event stream, so they never exercise
    (i.e. assert against) the content_part.done / output_item.done events built directly in
    streaming.py's per-chunk processing loop. This drives the same fixtures through
    `request.stream=True` and asserts those streamed events themselves carry the
    single-highest-scoring-file fallback citation, not one annotation per retrieved file.
    Two files are retrieved (with different scores) so that "cite only the best one" is
    actually distinguishable from the old "cite every retrieved file" behavior.
    """
    mock_vector_io_api.openai_search_vector_store.return_value = VectorStoreSearchResponsePage(
        search_query=["What is global warming?"],
        has_more=False,
        data=[
            VectorStoreSearchResponse(
                file_id="file-abc123",
                filename="climate.pdf",
                score=0.9,
                content=[VectorStoreContent(type="text", text="Greenhouse gases trap heat.")],
            ),
            VectorStoreSearchResponse(
                file_id="file-def456",
                filename="unrelated.pdf",
                score=0.3,
                content=[VectorStoreContent(type="text", text="Some other, less relevant chunk.")],
            ),
        ],
    )

    async def uncited_final_answer():
        yield ChatCompletionChunk(
            id="chat-completion-458",
            created=1234567892,
            model="ollama/llama3.2:3b",
            object="chat.completion.chunk",
            choices=[
                Choice(
                    index=0,
                    delta=ChoiceDelta(
                        role="assistant",
                        content="Global warming is caused by greenhouse gases trapping heat.",
                    ),
                    finish_reason="stop",
                )
            ],
        )

    mock_inference_api.openai_chat_completion.side_effect = [
        fake_stream("file_search_tool_call_completion.yaml"),
        uncited_final_answer(),
    ]

    stream = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input="What is global warming in two lines?",
            model="ollama/llama3.2:3b",
            tools=[OpenAIResponseInputToolFileSearch(type="file_search", vector_store_ids=["vs_1"])],
            stream=True,
        )
    )

    content_part_done_events = []
    output_item_done_message_events = []
    async for event in stream:
        if isinstance(event, OpenAIResponseObjectStreamResponseContentPartDone):
            content_part_done_events.append(event)
        elif isinstance(event, OpenAIResponseObjectStreamResponseOutputItemDone) and isinstance(
            event.item, OpenAIResponseMessage
        ):
            output_item_done_message_events.append(event)

    # The final answer round is the only one that streams actual text content.
    final_content_part_events = [e for e in content_part_done_events if e.part.text]
    assert len(final_content_part_events) == 1
    part = final_content_part_events[0].part
    assert part.text == "Global warming is caused by greenhouse gases trapping heat."
    assert len(part.annotations) == 1
    assert part.annotations[0].file_id == "file-abc123"
    assert part.annotations[0].filename == "climate.pdf"

    final_output_item_events = [e for e in output_item_done_message_events if e.item.content]
    assert len(final_output_item_events) == 1
    item_content = final_output_item_events[0].item.content[0]
    assert item_content.text == "Global warming is caused by greenhouse gases trapping heat."
    assert len(item_content.annotations) == 1
    assert item_content.annotations[0].file_id == "file-abc123"
    assert item_content.annotations[0].filename == "climate.pdf"


async def test_streaming_deltas_stay_consistent_with_final_text_when_marker_split_across_chunks(
    openai_responses_impl, mock_inference_api, mock_vector_io_api
):
    """Regression test: text delta events must stay consistent with the cleaned text in
    content_part.done, even when a citation marker is split across multiple raw provider
    chunks (a real possibility with live token-by-token streaming). Concatenating every
    delta's text must reproduce exactly the cleaned final text, and no individual delta may
    ever leak a fragment of the raw marker syntax.
    """
    mock_vector_io_api.openai_search_vector_store.return_value = VectorStoreSearchResponsePage(
        search_query=["What is global warming?"],
        has_more=False,
        data=[
            VectorStoreSearchResponse(
                file_id="file-abc123",
                filename="climate.pdf",
                score=0.9,
                content=[VectorStoreContent(type="text", text="Greenhouse gases trap heat.")],
            )
        ],
    )

    async def split_marker_final_answer():
        # "<|file-abc123|>" is deliberately split across three separate chunk deltas.
        chunks_content = ["Global warming is caused by greenhouse gases ", "<|file-abc", "123|>", "."]
        for i, delta_text in enumerate(chunks_content):
            yield ChatCompletionChunk(
                id="chat-completion-999",
                created=1234567893,
                model="ollama/llama3.2:3b",
                object="chat.completion.chunk",
                choices=[
                    Choice(
                        index=0,
                        delta=ChoiceDelta(role="assistant", content=delta_text),
                        finish_reason="stop" if i == len(chunks_content) - 1 else None,
                    )
                ],
            )

    mock_inference_api.openai_chat_completion.side_effect = [
        fake_stream("file_search_tool_call_completion.yaml"),
        split_marker_final_answer(),
    ]

    stream = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input="What is global warming in two lines?",
            model="ollama/llama3.2:3b",
            tools=[OpenAIResponseInputToolFileSearch(type="file_search", vector_store_ids=["vs_1"])],
            stream=True,
        )
    )

    delta_texts = []
    content_part_done_text = None
    async for event in stream:
        if isinstance(event, OpenAIResponseObjectStreamResponseOutputTextDelta):
            delta_texts.append(event.delta)
            assert "<|file-" not in event.delta, "raw marker syntax must never leak into a delta"
            assert "|>" not in event.delta, "raw marker syntax must never leak into a delta"
        elif isinstance(event, OpenAIResponseObjectStreamResponseContentPartDone) and event.part.text:
            content_part_done_text = event.part.text

    assert content_part_done_text == "Global warming is caused by greenhouse gases."
    assert "".join(delta_texts) == content_part_done_text


def _weather_call_chunks(model: str, calls: list[tuple[int, str, str]], content: str | None = None):
    def _chunk(delta: ChoiceDelta, finish_reason=None) -> ChatCompletionChunk:
        return ChatCompletionChunk(
            id="123",
            choices=[Choice(index=0, delta=delta, finish_reason=finish_reason)],
            created=1,
            model=model,
            object="chat.completion.chunk",
        )

    chunks = []
    if content:
        chunks.append(_chunk(ChoiceDelta(content=content)))
    for index, call_id, city in calls:
        chunks.append(
            _chunk(
                ChoiceDelta(
                    tool_calls=[
                        ChoiceDeltaToolCall(
                            index=index,
                            id=call_id,
                            function=ChoiceDeltaToolCallFunction(name="get_weather", arguments=""),
                            type="function",
                        )
                    ]
                )
            )
        )
        chunks.append(
            _chunk(
                ChoiceDelta(
                    tool_calls=[
                        ChoiceDeltaToolCall(
                            index=index, function=ChoiceDeltaToolCallFunction(arguments=f'{{"city": "{city}"}}')
                        )
                    ]
                )
            )
        )
    chunks.append(_chunk(ChoiceDelta(), finish_reason="tool_calls" if calls else "stop"))
    return chunks


def _assert_stream_output_indexes_match_final_output(chunks) -> None:
    """Every streamed output_index must point at the item the final response has there,
    and no two items may be announced at the same index (clients such as the OpenAI SDK
    stream helper key their state by output_index)."""
    final = chunks[-1].response
    position_by_id = {item.id: index for index, item in enumerate(final.output)}
    added_indexes = []
    for chunk in chunks:
        output_index = getattr(chunk, "output_index", None)
        item = getattr(chunk, "item", None)
        item_id = item.id if item is not None else getattr(chunk, "item_id", None)
        if output_index is None or item_id is None:
            continue
        if chunk.type == "response.output_item.added":
            added_indexes.append(output_index)
        assert position_by_id.get(item_id) == output_index, (chunk.type, item_id, output_index)
    assert len(added_indexes) == len(set(added_indexes)) == len(final.output)


WEATHER_TOOL = OpenAIResponseInputToolFunction(
    name="get_weather",
    parameters={"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
)

TIME_TOOL = OpenAIResponseInputToolFunction(
    name="get_time",
    parameters={"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
)


@pytest.mark.parametrize(
    "content,expected_types",
    [
        (None, ["function_call", "function_call"]),
        ("Let me check the weather.", ["message", "function_call", "function_call"]),
    ],
)
async def test_streamed_function_calls_get_distinct_output_indexes(
    openai_responses_impl, mock_inference_api, content, expected_types
):
    model = "meta-llama/Llama-3.1-8B-Instruct"

    async def fake_stream_parallel_calls():
        for chunk in _weather_call_chunks(model, [(0, "call_paris", "Paris"), (1, "call_london", "London")], content):
            yield chunk

    mock_inference_api.openai_chat_completion.return_value = fake_stream_parallel_calls()

    result = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(input="Weather in Paris and London?", model=model, stream=True, tools=[WEATHER_TOOL])
    )
    chunks = [chunk async for chunk in result]

    final = chunks[-1].response
    assert [item.type for item in final.output] == expected_types
    assert [item.arguments for item in final.output if item.type == "function_call"] == [
        '{"city": "Paris"}',
        '{"city": "London"}',
    ]
    _assert_stream_output_indexes_match_final_output(chunks)
    # The text streamed before the calls is kept, in the output and in the history.
    if content:
        assert final.output[0].content[0].text == content


async def test_streamed_reasoning_uses_its_own_item(openai_responses_impl, mock_inference_api):
    model = "meta-llama/Llama-3.1-8B-Instruct"

    async def fake_reasoning_stream():
        for reasoning, chunk in zip(
            ["Two cities, ", "two calls."],
            _weather_call_chunks(model, [(0, "call_paris", "Paris"), (1, "call_london", "London")])[:2],
            strict=True,
        ):
            yield OpenAIChatCompletionChunkWithReasoning(chunk=chunk, reasoning_content=reasoning)
        for chunk in _weather_call_chunks(model, [(0, "call_paris", "Paris"), (1, "call_london", "London")])[2:]:
            yield OpenAIChatCompletionChunkWithReasoning(chunk=chunk)

    mock_inference_api.openai_chat_completions_with_reasoning.return_value = fake_reasoning_stream()

    result = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input="Weather in Paris and London?",
            model=model,
            stream=True,
            tools=[WEATHER_TOOL],
            reasoning=OpenAIResponseReasoning(effort="low"),
        )
    )
    chunks = [chunk async for chunk in result]

    final = chunks[-1].response
    assert [item.type for item in final.output] == ["reasoning", "function_call", "function_call"]
    assert final.output[0].content[0].text == "Two cities, two calls."
    reasoning_deltas = [chunk for chunk in chunks if chunk.type == "response.reasoning_text.delta"]
    assert {chunk.item_id for chunk in reasoning_deltas} == {final.output[0].id}
    _assert_stream_output_indexes_match_final_output(chunks)


async def test_streamed_reasoning_and_answer_in_one_chunk(openai_responses_impl, mock_inference_api):
    """vLLM reasoning parsers can return the end of the reasoning and the start of the
    answer in one delta; the reasoning item must still come first."""
    model = "meta-llama/Llama-3.1-8B-Instruct"

    def _chunk(content: str | None, finish_reason=None) -> ChatCompletionChunk:
        return ChatCompletionChunk(
            id="123",
            choices=[Choice(index=0, delta=ChoiceDelta(content=content), finish_reason=finish_reason)],
            created=1,
            model=model,
            object="chat.completion.chunk",
        )

    async def fake_reasoning_stream():
        yield OpenAIChatCompletionChunkWithReasoning(chunk=_chunk(None), reasoning_content="The user greets me.")
        yield OpenAIChatCompletionChunkWithReasoning(chunk=_chunk("Hi"), reasoning_content=" Reply briefly.")
        yield OpenAIChatCompletionChunkWithReasoning(chunk=_chunk("!", finish_reason="stop"))

    mock_inference_api.openai_chat_completions_with_reasoning.return_value = fake_reasoning_stream()

    result = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(input="Hello", model=model, stream=True, reasoning=OpenAIResponseReasoning(effort="low"))
    )
    chunks = [chunk async for chunk in result]

    final = chunks[-1].response
    assert [item.type for item in final.output] == ["reasoning", "message"]
    assert final.output[1].content[0].text == "Hi!"
    _assert_stream_output_indexes_match_final_output(chunks)


async def test_streamed_interleaved_parallel_call_deltas_route_to_correct_items(
    openai_responses_impl, mock_inference_api
):
    """When two parallel tool calls stream their argument chunks interleaved
    (index 0 and index 1 alternated mid-arguments), each delta must route to its
    own call's item: reconstructing arguments from the delta stream alone must
    yield each call's exact JSON, and every event's output_index must match the
    call's final position."""
    model = "meta-llama/Llama-3.1-8B-Instruct"

    def _tc(index, call_id=None, name=None, arguments=None):
        return ChoiceDeltaToolCall(
            index=index,
            id=call_id,
            function=ChoiceDeltaToolCallFunction(name=name, arguments=arguments),
            type="function" if name else None,
        )

    def _chunk(*tool_calls):
        return ChatCompletionChunk(
            id="123",
            choices=[Choice(index=0, delta=ChoiceDelta(tool_calls=list(tool_calls)))],
            created=1,
            model=model,
            object="chat.completion.chunk",
        )

    async def fake_stream_interleaved():
        # Both calls are announced first...
        yield _chunk(_tc(0, call_id="call_paris", name="get_weather"))
        yield _chunk(_tc(1, call_id="call_london", name="get_time"))
        # ...then their argument chunks are alternated between the two calls.
        yield _chunk(_tc(0, arguments='{"city": "P'))
        yield _chunk(_tc(1, arguments='{"city": "Lon'))
        yield _chunk(_tc(0, arguments='aris"}'))
        yield _chunk(_tc(1, arguments='don"}'))
        yield _chunk()

    mock_inference_api.openai_chat_completion.return_value = fake_stream_interleaved()

    result = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input="Weather in Paris and London?",
            model=model,
            stream=True,
            tools=[WEATHER_TOOL, TIME_TOOL],
        )
    )
    chunks = [chunk async for chunk in result]

    final = chunks[-1].response
    assert [item.type for item in final.output] == ["function_call", "function_call"]

    # Reconstruct each call's arguments from the delta stream alone, routing
    # purely by the item_id each delta carries.
    added = {c.item.call_id: c.item.id for c in chunks if c.type == "response.output_item.added"}
    call_by_item_id = {v: k for k, v in added.items()}
    reconstructed = {}
    for c in chunks:
        if c.type == "response.function_call_arguments.delta":
            call = call_by_item_id[c.item_id]
            reconstructed[call] = reconstructed.get(call, "") + c.delta
    import json

    assert json.loads(reconstructed["call_paris"]) == {"city": "Paris"}
    assert json.loads(reconstructed["call_london"]) == {"city": "London"}

    _assert_stream_output_indexes_match_final_output(chunks)


@patch("ogx.providers.utils.tools.mcp.invoke_mcp_tool")
@patch("ogx.providers.inline.responses.builtin.responses.streaming.list_mcp_tools")
async def test_mcp_tool_image_result_does_not_fail_the_response(
    mock_list_mcp_tools, mock_invoke_mcp_tool, openai_responses_impl, mock_inference_api
):
    """An MCP tool returning an image (e.g. a screenshot) used to fail the whole response:
    the image part was put into the text-only tool message. The image data is carried as
    a data URL string in the tool message, so the turn completes and the data survives."""
    model = "meta-llama/Llama-3.1-8B-Instruct"
    mock_list_mcp_tools.return_value = ListToolDefsResponse(
        data=[
            ToolDef(name="take_screenshot", description="screenshot", input_schema={}, output_schema={}),
            ToolDef(name="read_page", description="read", input_schema={}, output_schema={}),
        ]
    )

    async def fake_invoke(*, tool_name, **kwargs):
        if tool_name == "take_screenshot":
            return ToolInvocationResult(
                content=[
                    TextContentItem(text="screenshot taken"),
                    ImageContentItem(image=_URLOrData(url=URL(uri="data:image/png;base64,iVBORw0="))),
                ]
            )
        return ToolInvocationResult(content=[TextContentItem(text="page text")])

    mock_invoke_mcp_tool.side_effect = fake_invoke

    def _tool_call(index: int, call_id: str, name: str) -> ChoiceDeltaToolCall:
        return ChoiceDeltaToolCall(
            index=index,
            id=call_id,
            function=ChoiceDeltaToolCallFunction(name=name, arguments='{"url": "https://example.com"}'),
            type="function",
        )

    async def fake_stream_two_mcp_calls():
        yield ChatCompletionChunk(
            id="123",
            choices=[
                Choice(
                    index=0,
                    delta=ChoiceDelta(
                        tool_calls=[_tool_call(0, "call_1", "take_screenshot"), _tool_call(1, "call_2", "read_page")]
                    ),
                    finish_reason="tool_calls",
                )
            ],
            created=1,
            model=model,
            object="chat.completion.chunk",
        )

    mock_inference_api.openai_chat_completion.side_effect = [fake_stream_two_mcp_calls(), fake_stream()]

    result = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input="Look at the page",
            model=model,
            store=False,
            tools=[
                OpenAIResponseInputToolMCP(
                    server_label="browser", server_url="http://8.8.8.8/mcp", require_approval="never"
                )
            ],
        )
    )

    assert result.status == "completed"
    second_messages = mock_inference_api.openai_chat_completion.call_args_list[1].args[0].messages
    assert [m.role for m in second_messages] == ["user", "assistant", "tool", "tool"]
    assert [part.text for part in second_messages[2].content] == [
        "screenshot taken",
        "data:image/png;base64,iVBORw0=",
    ]
    assert [part.text for part in second_messages[3].content] == ["page text"]


def _consume_stream_with_openai_sdk(chunks):
    """Feed raw streamed Responses events through the official OpenAI Python SDK's
    ``client.responses.stream()`` state machine over an in-memory SSE transport."""
    seq_numbers = [chunk.sequence_number for chunk in chunks if hasattr(chunk, "sequence_number")]
    assert seq_numbers == list(range(len(seq_numbers)))

    sse_payload = "".join(create_sse_event(chunk) for chunk in chunks).encode("utf-8")

    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse_payload,
            request=request,
        )

    http_client = httpx.Client(transport=httpx.MockTransport(_handler))
    try:
        client = OpenAI(api_key="test-key", base_url="http://ogx.test/v1", http_client=http_client)
        with client.responses.stream(model="meta-llama/Llama-3.1-8B-Instruct", input="test") as stream:
            sdk_events = list(stream)
            final_response = stream.get_final_response()
        return sdk_events, final_response
    finally:
        http_client.close()


def _stream_chunk(
    model: str,
    *,
    content: str | None = None,
    tool_calls: list[ChoiceDeltaToolCall] | None = None,
    finish_reason: str | None = None,
) -> ChatCompletionChunk:
    return ChatCompletionChunk(
        id="chatcmpl_test",
        choices=[
            Choice(
                index=0,
                delta=ChoiceDelta(content=content, tool_calls=tool_calls),
                finish_reason=finish_reason,
            )
        ],
        created=1,
        model=model,
        object="chat.completion.chunk",
    )


def _delta_tc(
    index: int,
    *,
    call_id: str | None = None,
    name: str | None = None,
    arguments: str | None = None,
) -> ChoiceDeltaToolCall:
    return ChoiceDeltaToolCall(
        index=index,
        id=call_id,
        function=ChoiceDeltaToolCallFunction(name=name, arguments=arguments),
        type="function" if name else None,
    )


@pytest.mark.parametrize(
    "tool_kind,preamble,expected_types",
    [
        ("web_search", None, ["web_search_call", "message"]),
        ("web_search", "Let me search for that.", ["message", "web_search_call", "message"]),
        ("file_search", None, ["file_search_call", "message"]),
    ],
)
async def test_streamed_builtin_search_tools_do_not_emit_function_call_argument_events(
    openai_responses_impl,
    mock_inference_api,
    mock_web_search_api,
    mock_vector_io_api,
    tool_kind,
    preamble,
    expected_types,
):
    """Built-in server tools (web_search / file_search) must never emit unannounced
    function_call_arguments.delta/.done events while their arguments stream."""
    model = "meta-llama/Llama-3.1-8B-Instruct"
    mock_web_search_api.search.return_value = WebSearchResult(content="OGX release notes", query="ogx", sources=[])
    mock_vector_io_api.openai_search_vector_store.return_value = VectorStoreSearchResponsePage(
        search_query=["ogx"],
        has_more=False,
        data=[
            VectorStoreSearchResponse(
                file_id="file_1",
                filename="notes.txt",
                score=0.95,
                content=[VectorStoreContent(type="text", text="OGX documentation")],
            )
        ],
    )

    async def round_one():
        if preamble:
            yield _stream_chunk(model, content=preamble)
        yield _stream_chunk(model, tool_calls=[_delta_tc(0, call_id="call_search", name=tool_kind, arguments="")])
        yield _stream_chunk(model, tool_calls=[_delta_tc(0, arguments='{"qu')])
        yield _stream_chunk(model, tool_calls=[_delta_tc(0, arguments='ery": "ogx"}')])
        yield _stream_chunk(model, finish_reason="tool_calls")

    async def round_two():
        yield _stream_chunk(model, content="Here is what I found.")
        yield _stream_chunk(model, finish_reason="stop")

    mock_inference_api.openai_chat_completion.side_effect = [round_one(), round_two()]

    tool = (
        OpenAIResponseInputToolWebSearch()
        if tool_kind == "web_search"
        else OpenAIResponseInputToolFileSearch(vector_store_ids=["vs_1"])
    )
    result = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(input="Find OGX info", model=model, stream=True, store=False, tools=[tool])
    )
    chunks = [chunk async for chunk in result]

    assert not [
        c
        for c in chunks
        if c.type in {"response.function_call_arguments.delta", "response.function_call_arguments.done"}
    ]
    assert [item.type for item in chunks[-1].response.output] == expected_types
    _assert_stream_output_indexes_match_final_output(chunks)

    _, sdk_final = _consume_stream_with_openai_sdk(chunks)
    assert [item.type for item in sdk_final.output] == expected_types
    assert sdk_final.output[-1].content[0].text == "Here is what I found."


async def test_streamed_web_search_does_not_contaminate_sibling_client_function_call(
    openai_responses_impl, mock_inference_api, mock_web_search_api
):
    """When a turn mixes a client function_call with web_search, web_search argument
    chunks must never leak onto the client function_call's output_index."""
    model = "meta-llama/Llama-3.1-8B-Instruct"
    mock_web_search_api.search.return_value = WebSearchResult(content="Sunny in Paris", query="Paris", sources=[])

    async def mixed_round():
        yield _stream_chunk(model, tool_calls=[_delta_tc(0, call_id="call_weather", name="get_weather", arguments="")])
        yield _stream_chunk(model, tool_calls=[_delta_tc(1, call_id="call_web", name="web_search", arguments="")])
        yield _stream_chunk(model, tool_calls=[_delta_tc(0, arguments='{"city": ')])
        yield _stream_chunk(model, tool_calls=[_delta_tc(1, arguments='{"query": ')])
        yield _stream_chunk(model, tool_calls=[_delta_tc(0, arguments='"Paris"}')])
        yield _stream_chunk(model, tool_calls=[_delta_tc(1, arguments='"Paris weather"}')])
        yield _stream_chunk(model, finish_reason="tool_calls")

    mock_inference_api.openai_chat_completion.return_value = mixed_round()

    result = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input="Check Paris weather",
            model=model,
            stream=True,
            store=False,
            tools=[WEATHER_TOOL, OpenAIResponseInputToolWebSearch()],
        )
    )
    chunks = [chunk async for chunk in result]

    final = chunks[-1].response
    assert [item.type for item in final.output] == ["function_call", "web_search_call"]
    assert final.output[0].arguments == '{"city": "Paris"}'

    fc_deltas = [c for c in chunks if c.type == "response.function_call_arguments.delta"]
    assert {c.item_id for c in fc_deltas} == {final.output[0].id}
    assert "".join(c.delta for c in fc_deltas) == '{"city": "Paris"}'
    _assert_stream_output_indexes_match_final_output(chunks)

    sdk_events, sdk_final = _consume_stream_with_openai_sdk(chunks)
    sdk_fc_deltas = [e for e in sdk_events if e.type == "response.function_call_arguments.delta"]
    assert sdk_fc_deltas[-1].snapshot == '{"city": "Paris"}'
    assert sdk_final.output[0].arguments == '{"city": "Paris"}'


@patch("ogx.providers.utils.tools.mcp.invoke_mcp_tool")
@patch("ogx.providers.inline.responses.builtin.responses.streaming.list_mcp_tools")
async def test_streamed_multichunk_interleaved_mcp_calls_scope_argument_events_after_item_added(
    mock_list_mcp_tools, mock_invoke_mcp_tool, openai_responses_impl, mock_inference_api
):
    """Multi-chunk MCP tool calls omit function.name on continuation deltas; they must
    not be misclassified as function_call_arguments.delta, and MCP argument events must
    follow each mcp_call item's output_item.added at the matching output_index."""
    model = "meta-llama/Llama-3.1-8B-Instruct"
    mock_list_mcp_tools.return_value = ListToolDefsResponse(
        data=[
            ToolDef(name="take_screenshot", description="screenshot", input_schema={}, output_schema={}),
            ToolDef(name="read_page", description="read", input_schema={}, output_schema={}),
        ]
    )
    mock_invoke_mcp_tool.return_value = ToolInvocationResult(content=[TextContentItem(text="ok")])

    async def round_one_interleaved_mcp():
        yield _stream_chunk(model, tool_calls=[_delta_tc(0, call_id="mcp_1", name="take_screenshot", arguments="")])
        yield _stream_chunk(model, tool_calls=[_delta_tc(1, call_id="mcp_2", name="read_page", arguments="")])
        yield _stream_chunk(model, tool_calls=[_delta_tc(0, arguments='{"url": "https://')])
        yield _stream_chunk(model, tool_calls=[_delta_tc(1, arguments='{"url": "https://')])
        yield _stream_chunk(model, tool_calls=[_delta_tc(0, arguments='example.com"}')])
        yield _stream_chunk(model, tool_calls=[_delta_tc(1, arguments='ogx.dev"}')])
        yield _stream_chunk(model, finish_reason="tool_calls")

    async def round_two_answer():
        yield _stream_chunk(model, content="Inspected both pages.")
        yield _stream_chunk(model, finish_reason="stop")

    mock_inference_api.openai_chat_completion.side_effect = [round_one_interleaved_mcp(), round_two_answer()]

    result = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input="Inspect pages",
            model=model,
            stream=True,
            store=False,
            tools=[
                OpenAIResponseInputToolMCP(
                    server_label="browser", server_url="http://8.8.8.8/mcp", require_approval="never"
                )
            ],
        )
    )
    chunks = [chunk async for chunk in result]

    assert not [
        c
        for c in chunks
        if c.type in {"response.function_call_arguments.delta", "response.function_call_arguments.done"}
    ]

    final = chunks[-1].response
    assert [item.type for item in final.output] == ["mcp_list_tools", "mcp_call", "mcp_call", "message"]
    _assert_stream_output_indexes_match_final_output(chunks)

    added_seq_by_item_id = {
        c.item.id: c.sequence_number
        for c in chunks
        if c.type == "response.output_item.added" and c.item.type == "mcp_call"
    }
    reconstructed: dict[str, str] = {}
    for chunk in chunks:
        if chunk.type == "response.mcp_call.arguments.delta":
            assert chunk.sequence_number > added_seq_by_item_id[chunk.item_id]
            reconstructed[chunk.item_id] = reconstructed.get(chunk.item_id, "") + chunk.delta
        elif chunk.type == "response.mcp_call.arguments.done":
            assert chunk.sequence_number > added_seq_by_item_id[chunk.item_id]
            assert chunk.arguments == reconstructed[chunk.item_id]

    assert json.loads(reconstructed[final.output[1].id]) == {"url": "https://example.com"}
    assert json.loads(reconstructed[final.output[2].id]) == {"url": "https://ogx.dev"}

    _, sdk_final = _consume_stream_with_openai_sdk(chunks)
    assert [item.type for item in sdk_final.output] == ["mcp_list_tools", "mcp_call", "mcp_call", "message"]


@patch("ogx.providers.inline.responses.builtin.responses.streaming.list_mcp_tools")
async def test_streamed_mixed_mcp_approval_and_client_function_call_keep_distinct_indexes(
    mock_list_mcp_tools, openai_responses_impl, mock_inference_api
):
    """A pending mcp_approval_request must follow client function_calls announced
    in-stream instead of stealing their announced output_index."""
    model = "meta-llama/Llama-3.1-8B-Instruct"
    mock_list_mcp_tools.return_value = ListToolDefsResponse(
        data=[ToolDef(name="delete_record", description="delete", input_schema={}, output_schema={})]
    )

    async def mixed_approval_and_function():
        yield _stream_chunk(model, tool_calls=[_delta_tc(0, call_id="call_del", name="delete_record", arguments="")])
        yield _stream_chunk(model, tool_calls=[_delta_tc(1, call_id="call_weather", name="get_weather", arguments="")])
        yield _stream_chunk(model, tool_calls=[_delta_tc(0, arguments='{"id": "42"}')])
        yield _stream_chunk(model, tool_calls=[_delta_tc(1, arguments='{"city": "Tokyo"}')])
        yield _stream_chunk(model, finish_reason="tool_calls")

    mock_inference_api.openai_chat_completion.return_value = mixed_approval_and_function()

    result = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input="Delete record 42 and check Tokyo weather",
            model=model,
            stream=True,
            store=False,
            tools=[
                OpenAIResponseInputToolMCP(
                    server_label="admin", server_url="http://8.8.8.8/mcp", require_approval="always"
                ),
                WEATHER_TOOL,
            ],
        )
    )
    chunks = [chunk async for chunk in result]

    assert not [
        c for c in chunks if c.type in {"response.mcp_call.arguments.delta", "response.mcp_call.arguments.done"}
    ]
    final = chunks[-1].response
    assert [item.type for item in final.output] == ["mcp_list_tools", "function_call", "mcp_approval_request"]
    assert final.output[1].arguments == '{"city": "Tokyo"}'
    assert final.output[2].arguments == '{"id": "42"}'
    _assert_stream_output_indexes_match_final_output(chunks)

    _, sdk_final = _consume_stream_with_openai_sdk(chunks)
    assert [item.type for item in sdk_final.output] == ["mcp_list_tools", "function_call", "mcp_approval_request"]


@patch("ogx.providers.inline.responses.builtin.responses.streaming.list_mcp_tools")
async def test_streamed_denied_mcp_approval_emits_no_orphan_argument_events(
    mock_list_mcp_tools, openai_responses_impl, mock_inference_api
):
    """A denied MCP tool call produces neither an mcp_call nor an mcp_approval_request
    output item and must not leak orphan mcp_call.arguments.* events."""
    model = "meta-llama/Llama-3.1-8B-Instruct"
    mock_list_mcp_tools.return_value = ListToolDefsResponse(
        data=[ToolDef(name="delete_record", description="delete", input_schema={}, output_schema={})]
    )

    async def denied_call_with_text():
        yield _stream_chunk(model, content="Understood, skipping deletion.")
        yield _stream_chunk(model, tool_calls=[_delta_tc(0, call_id="call_del", name="delete_record", arguments="")])
        yield _stream_chunk(model, tool_calls=[_delta_tc(0, arguments='{"id": "42"}')])
        yield _stream_chunk(model, finish_reason="tool_calls")

    mock_inference_api.openai_chat_completion.return_value = denied_call_with_text()

    result = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input=[
                OpenAIResponseMessage(role="user", content="Delete record 42"),
                OpenAIResponseMCPApprovalRequest(
                    id="approval_req_1",
                    name="delete_record",
                    arguments='{"id": "42"}',
                    server_label="admin",
                ),
                OpenAIResponseMCPApprovalResponse(
                    id="approval_resp_1",
                    approval_request_id="approval_req_1",
                    approve=False,
                ),
            ],
            model=model,
            stream=True,
            store=False,
            tools=[
                OpenAIResponseInputToolMCP(
                    server_label="admin", server_url="http://8.8.8.8/mcp", require_approval="always"
                )
            ],
        )
    )
    chunks = [chunk async for chunk in result]

    assert not [
        c for c in chunks if c.type in {"response.mcp_call.arguments.delta", "response.mcp_call.arguments.done"}
    ]
    final = chunks[-1].response
    assert [item.type for item in final.output] == ["mcp_list_tools", "message"]
    _assert_stream_output_indexes_match_final_output(chunks)

    _, sdk_final = _consume_stream_with_openai_sdk(chunks)
    assert [item.type for item in sdk_final.output] == ["mcp_list_tools", "message"]


@patch("ogx.providers.utils.tools.mcp.invoke_mcp_tool")
@patch("ogx.providers.inline.responses.builtin.responses.streaming.list_mcp_tools")
async def test_streamed_skipped_mcp_call_at_max_tool_calls_emits_no_orphan_events(
    mock_list_mcp_tools, mock_invoke_mcp_tool, openai_responses_impl, mock_inference_api
):
    """MCP calls skipped due to max_tool_calls must not emit orphan argument events."""
    model = "meta-llama/Llama-3.1-8B-Instruct"
    mock_list_mcp_tools.return_value = ListToolDefsResponse(
        data=[
            ToolDef(name="take_screenshot", description="screenshot", input_schema={}, output_schema={}),
            ToolDef(name="read_page", description="read", input_schema={}, output_schema={}),
        ]
    )
    mock_invoke_mcp_tool.return_value = ToolInvocationResult(content=[TextContentItem(text="ok")])

    async def two_mcp_calls():
        yield _stream_chunk(model, tool_calls=[_delta_tc(0, call_id="mcp_1", name="take_screenshot", arguments="")])
        yield _stream_chunk(model, tool_calls=[_delta_tc(1, call_id="mcp_2", name="read_page", arguments="")])
        yield _stream_chunk(model, tool_calls=[_delta_tc(0, arguments='{"url": "https://a.example"}')])
        yield _stream_chunk(model, tool_calls=[_delta_tc(1, arguments='{"url": "https://b.example"}')])
        yield _stream_chunk(model, finish_reason="tool_calls")

    async def second_turn():
        yield _stream_chunk(model, content="Done with one call.")
        yield _stream_chunk(model, finish_reason="stop")

    mock_inference_api.openai_chat_completion.side_effect = [two_mcp_calls(), second_turn()]

    result = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input="Run tools",
            model=model,
            stream=True,
            store=False,
            max_tool_calls=1,
            tools=[
                OpenAIResponseInputToolMCP(
                    server_label="browser", server_url="http://8.8.8.8/mcp", require_approval="never"
                )
            ],
        )
    )
    chunks = [chunk async for chunk in result]

    final = chunks[-1].response
    assert [item.type for item in final.output] == ["mcp_list_tools", "mcp_call", "message"]
    mcp_arg_events = [
        c for c in chunks if c.type in {"response.mcp_call.arguments.delta", "response.mcp_call.arguments.done"}
    ]
    assert {c.item_id for c in mcp_arg_events} == {final.output[1].id}
    _assert_stream_output_indexes_match_final_output(chunks)
    _consume_stream_with_openai_sdk(chunks)


async def test_streamed_server_only_hallucinated_tool_retry_emits_no_ghost_function_call(
    openai_responses_impl, mock_inference_api
):
    """When only server-side tools are configured and the model hallucinates an unknown
    tool name, the internal retry must not announce a ghost function_call output item."""
    model = "meta-llama/Llama-3.1-8B-Instruct"

    async def round_one_hallucinated():
        yield _stream_chunk(
            model, tool_calls=[_delta_tc(0, call_id="call_bad", name="nonexistent_search", arguments="")]
        )
        yield _stream_chunk(model, tool_calls=[_delta_tc(0, arguments='{"q": "test"}')])
        yield _stream_chunk(model, finish_reason="tool_calls")

    async def round_two_recovered():
        yield _stream_chunk(model, content="Answering directly without tools.")
        yield _stream_chunk(model, finish_reason="stop")

    mock_inference_api.openai_chat_completion.side_effect = [round_one_hallucinated(), round_two_recovered()]

    result = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input="Hello",
            model=model,
            stream=True,
            store=False,
            tools=[OpenAIResponseInputToolWebSearch()],
        )
    )
    chunks = [chunk async for chunk in result]

    assert not [c for c in chunks if c.type == "response.output_item.added" and c.item.type == "function_call"]
    assert not [
        c
        for c in chunks
        if c.type in {"response.function_call_arguments.delta", "response.function_call_arguments.done"}
    ]
    assert [item.type for item in chunks[-1].response.output] == ["message"]
    _assert_stream_output_indexes_match_final_output(chunks)

    _, sdk_final = _consume_stream_with_openai_sdk(chunks)
    assert sdk_final.output_text == "Answering directly without tools."


async def test_streamed_out_of_order_parallel_function_calls_preserve_announced_indexes(
    openai_responses_impl, mock_inference_api
):
    """If a provider announces tool_call.index=1 before tool_call.index=0, post-stream
    completion must preserve the announced output_index order."""
    model = "meta-llama/Llama-3.1-8B-Instruct"

    async def out_of_order_calls():
        yield _stream_chunk(model, tool_calls=[_delta_tc(1, call_id="call_london", name="get_time", arguments="")])
        yield _stream_chunk(model, tool_calls=[_delta_tc(0, call_id="call_paris", name="get_weather", arguments="")])
        yield _stream_chunk(model, tool_calls=[_delta_tc(1, arguments='{"city": "London"}')])
        yield _stream_chunk(model, tool_calls=[_delta_tc(0, arguments='{"city": "Paris"}')])
        yield _stream_chunk(model, finish_reason="tool_calls")

    mock_inference_api.openai_chat_completion.return_value = out_of_order_calls()

    result = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input="Time in London and weather in Paris?",
            model=model,
            stream=True,
            store=False,
            tools=[WEATHER_TOOL, TIME_TOOL],
        )
    )
    chunks = [chunk async for chunk in result]

    final = chunks[-1].response
    assert [(item.call_id, item.name) for item in final.output] == [
        ("call_london", "get_time"),
        ("call_paris", "get_weather"),
    ]
    _assert_stream_output_indexes_match_final_output(chunks)

    _, sdk_final = _consume_stream_with_openai_sdk(chunks)
    assert [item.call_id for item in sdk_final.output] == ["call_london", "call_paris"]
