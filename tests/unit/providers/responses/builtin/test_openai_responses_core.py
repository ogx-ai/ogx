# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from ogx.core.access_control.access_control import default_policy
from ogx.core.storage.datatypes import ResponsesStoreReference, SqliteSqlStoreConfig
from ogx.core.storage.sqlstore.sqlstore import register_sqlstore_backends
from ogx.providers.utils.responses.responses_store import (
    ResponsesStore,
    _OpenAIResponseObjectWithInputAndMessages,
)
from ogx_api import (
    Order,
    ResponseItemInclude,
)
from ogx_api.inference import (
    OpenAIAssistantMessageParam,
    OpenAIChatCompletionContentPartTextParam,
    OpenAIChatCompletionRequestWithExtraBody,
    OpenAIDeveloperMessageParam,
    OpenAIJSONSchema,
    OpenAIResponseFormatJSONObject,
    OpenAIResponseFormatJSONSchema,
    OpenAIUserMessageParam,
)
from ogx_api.openai_responses import (
    ListOpenAIResponseInputItem,
    OpenAIResponseCompaction,
    OpenAIResponseInput,
    OpenAIResponseInputFunctionToolCallOutput,
    OpenAIResponseInputMessageContentText,
    OpenAIResponseMCPApprovalRequest,
    OpenAIResponseMCPApprovalResponse,
    OpenAIResponseMessage,
    OpenAIResponseObject,
    OpenAIResponseOutputMessageContentOutputText,
    OpenAIResponseOutputMessageFunctionToolCall,
    OpenAIResponseOutputMessageMCPCall,
    OpenAIResponseOutputMessageWebSearchToolCall,
    OpenAIResponseText,
    OpenAIResponseTextFormatJSONObject,
    OpenAIResponseTextFormatJSONSchema,
    OpenAIResponseTextFormatText,
)
from ogx_api.responses.models import ContextManagement, CreateResponseRequest
from tests.unit.providers.responses.builtin.fixtures import load_chat_completion_fixture
from tests.unit.providers.responses.builtin.test_openai_responses_helpers import fake_stream


async def test_create_openai_response_with_string_input(openai_responses_impl, mock_inference_api):
    """Test creating an OpenAI response with a simple string input."""
    # Setup
    input_text = "What is the capital of Ireland?"
    model = "meta-llama/Llama-3.1-8B-Instruct"

    # Load the chat completion fixture
    mock_inference_api.openai_chat_completion.return_value = fake_stream()

    # Execute
    result = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input=input_text,
            model=model,
            temperature=0.1,
            stream=True,  # Enable streaming to test content part events
        )
    )

    # For streaming response, collect all chunks
    chunks = [chunk async for chunk in result]

    mock_inference_api.openai_chat_completion.assert_called_once_with(
        OpenAIChatCompletionRequestWithExtraBody(
            model=model,
            messages=[OpenAIUserMessageParam(role="user", content="What is the capital of Ireland?", name=None)],
            response_format=None,
            tools=None,
            stream=True,
            temperature=0.1,
            stream_options={
                "include_usage": True,
            },
        )
    )

    # Should have content part events for text streaming
    # Expected: response.created, response.in_progress, content_part.added, output_text.delta, content_part.done, response.completed
    assert len(chunks) >= 5
    assert chunks[0].type == "response.created"
    assert any(chunk.type == "response.in_progress" for chunk in chunks)

    # Check for content part events
    content_part_added_events = [c for c in chunks if c.type == "response.content_part.added"]
    content_part_done_events = [c for c in chunks if c.type == "response.content_part.done"]
    text_delta_events = [c for c in chunks if c.type == "response.output_text.delta"]

    assert len(content_part_added_events) >= 1, "Should have content_part.added event for text"
    assert len(content_part_done_events) >= 1, "Should have content_part.done event for text"
    assert len(text_delta_events) >= 1, "Should have text delta events"

    added_event = content_part_added_events[0]
    done_event = content_part_done_events[0]
    assert added_event.content_index == 0
    assert done_event.content_index == 0
    assert added_event.output_index == done_event.output_index == 0
    assert added_event.item_id == done_event.item_id
    assert added_event.response_id == done_event.response_id

    # Verify final event is completion
    assert chunks[-1].type == "response.completed"

    # When streaming, the final response is in the last chunk
    final_response = chunks[-1].response
    assert final_response.model == model
    assert len(final_response.output) == 1
    assert isinstance(final_response.output[0], OpenAIResponseMessage)


async def test_create_openai_response_does_not_mutate_request_include(openai_responses_impl, mock_inference_api):
    mock_inference_api.openai_chat_completion.return_value = fake_stream()
    request = CreateResponseRequest(
        input="What is the capital of Ireland?",
        model="meta-llama/Llama-3.1-8B-Instruct",
        stream=False,
        include=[ResponseItemInclude.reasoning_encrypted_content, ResponseItemInclude.file_search_call_results],
    )

    result = await openai_responses_impl.create_openai_response(request)

    assert result.status == "completed"
    assert request.include == [
        ResponseItemInclude.reasoning_encrypted_content,
        ResponseItemInclude.file_search_call_results,
    ]


async def test_streaming_response_does_not_mutate_request_skills(
    openai_responses_impl,
    mock_inference_api,
    mock_responses_store,
):
    previous_response = _OpenAIResponseObjectWithInputAndMessages(
        id="resp_previous",
        created_at=1234567890,
        model="test-model",
        status="completed",
        output=[],
        input=[],
        messages=[],
        skills=["skill-previous"],
        store=True,
    )
    mock_responses_store.get_response_object.return_value = previous_response
    request = CreateResponseRequest(
        input="continue",
        model="test-model",
        previous_response_id="resp_previous",
        stream=True,
    )

    mock_inference_api.openai_chat_completion.return_value = fake_stream()
    openai_responses_impl.skills_api = AsyncMock()
    openai_responses_impl._resolve_skill_instructions = AsyncMock(return_value=[])
    result = await openai_responses_impl.create_openai_response(request)
    chunks = [chunk async for chunk in result]

    assert chunks[-1].type == "response.completed"
    assert request.skills is None


async def test_create_openai_response_with_multiple_messages(openai_responses_impl, mock_inference_api, mock_files_api):
    """Test creating an OpenAI response with multiple messages."""
    # Setup
    input_messages = [
        OpenAIResponseMessage(role="developer", content="You are a helpful assistant", name=None),
        OpenAIResponseMessage(role="user", content="Name some towns in Ireland", name=None),
        OpenAIResponseMessage(
            role="assistant",
            content=[
                OpenAIResponseInputMessageContentText(text="Galway, Longford, Sligo"),
                OpenAIResponseInputMessageContentText(text="Dublin"),
            ],
            name=None,
        ),
        OpenAIResponseMessage(role="user", content="Which is the largest town in Ireland?", name=None),
    ]
    model = "meta-llama/Llama-3.1-8B-Instruct"

    mock_inference_api.openai_chat_completion.return_value = fake_stream()

    # Execute
    await openai_responses_impl.create_openai_response(
        CreateResponseRequest(input=input_messages, model=model, temperature=0.1)
    )

    # Verify the the correct messages were sent to the inference API i.e.
    # All of the responses message were convered to the chat completion message objects
    call_args = mock_inference_api.openai_chat_completion.call_args_list[0]
    params = call_args.args[0]
    inference_messages = params.messages
    for i, m in enumerate(input_messages):
        if isinstance(m.content, str):
            assert inference_messages[i].content == m.content
        else:
            assert inference_messages[i].content[0].text == m.content[0].text
            assert isinstance(inference_messages[i].content[0], OpenAIChatCompletionContentPartTextParam)
        assert inference_messages[i].role == m.role
        if m.role == "user":
            assert isinstance(inference_messages[i], OpenAIUserMessageParam)
        elif m.role == "assistant":
            assert isinstance(inference_messages[i], OpenAIAssistantMessageParam)
        else:
            assert isinstance(inference_messages[i], OpenAIDeveloperMessageParam)


async def test_prepend_previous_response_basic(openai_responses_impl, mock_responses_store):
    """Test prepending a basic previous response to a new response."""

    input_item_message = OpenAIResponseMessage(
        id="123",
        content=[OpenAIResponseInputMessageContentText(text="fake_previous_input")],
        role="user",
    )
    response_output_message = OpenAIResponseMessage(
        id="123",
        content=[OpenAIResponseOutputMessageContentOutputText(text="fake_response")],
        status="completed",
        role="assistant",
    )
    previous_response = _OpenAIResponseObjectWithInputAndMessages(
        created_at=1,
        id="resp_123",
        model="fake_model",
        output=[response_output_message],
        status="completed",
        text=OpenAIResponseText(format=OpenAIResponseTextFormatText()),
        input=[input_item_message],
        messages=[OpenAIUserMessageParam(content="fake_previous_input")],
        store=True,
    )
    mock_responses_store.get_response_object.return_value = previous_response

    input = await openai_responses_impl._prepend_previous_response("fake_input", previous_response)

    assert len(input) == 3
    # Check for previous input
    assert isinstance(input[0], OpenAIResponseMessage)
    assert input[0].content[0].text == "fake_previous_input"
    # Check for previous output
    assert isinstance(input[1], OpenAIResponseMessage)
    assert input[1].content[0].text == "fake_response"
    # Check for new input
    assert isinstance(input[2], OpenAIResponseMessage)
    assert input[2].content == "fake_input"


async def test_prepend_previous_response_web_search(openai_responses_impl, mock_responses_store):
    """Test prepending a web search previous response to a new response."""
    input_item_message = OpenAIResponseMessage(
        id="123",
        content=[OpenAIResponseInputMessageContentText(text="fake_previous_input")],
        role="user",
    )
    output_web_search = OpenAIResponseOutputMessageWebSearchToolCall(
        id="ws_123",
        status="completed",
    )
    output_message = OpenAIResponseMessage(
        id="123",
        content=[OpenAIResponseOutputMessageContentOutputText(text="fake_web_search_response")],
        status="completed",
        role="assistant",
    )
    response = _OpenAIResponseObjectWithInputAndMessages(
        created_at=1,
        id="resp_123",
        model="fake_model",
        output=[output_web_search, output_message],
        status="completed",
        text=OpenAIResponseText(format=OpenAIResponseTextFormatText()),
        input=[input_item_message],
        messages=[OpenAIUserMessageParam(content="test input")],
        store=True,
    )
    mock_responses_store.get_response_object.return_value = response

    input_messages = [OpenAIResponseMessage(content="fake_input", role="user")]
    input = await openai_responses_impl._prepend_previous_response(input_messages, response)

    assert len(input) == 4
    # Check for previous input
    assert isinstance(input[0], OpenAIResponseMessage)
    assert input[0].content[0].text == "fake_previous_input"
    # Check for previous output web search tool call
    assert isinstance(input[1], OpenAIResponseOutputMessageWebSearchToolCall)
    # Check for previous output web search response
    assert isinstance(input[2], OpenAIResponseMessage)
    assert input[2].content[0].text == "fake_web_search_response"
    # Check for new input
    assert isinstance(input[3], OpenAIResponseMessage)
    assert input[3].content == "fake_input"


async def test_prepend_previous_response_mcp_tool_call(openai_responses_impl, mock_responses_store):
    """Test prepending a previous response which included an mcp tool call to a new response."""
    input_item_message = OpenAIResponseMessage(
        id="123",
        content=[OpenAIResponseInputMessageContentText(text="fake_previous_input")],
        role="user",
    )
    output_tool_call = OpenAIResponseOutputMessageMCPCall(
        id="ws_123",
        name="fake-tool",
        arguments="fake-arguments",
        server_label="fake-label",
    )
    output_message = OpenAIResponseMessage(
        id="123",
        content=[OpenAIResponseOutputMessageContentOutputText(text="fake_tool_call_response")],
        status="completed",
        role="assistant",
    )
    response = _OpenAIResponseObjectWithInputAndMessages(
        created_at=1,
        id="resp_123",
        model="fake_model",
        output=[output_tool_call, output_message],
        status="completed",
        text=OpenAIResponseText(format=OpenAIResponseTextFormatText()),
        input=[input_item_message],
        messages=[OpenAIUserMessageParam(content="test input")],
        store=True,
    )
    mock_responses_store.get_response_object.return_value = response

    input_messages = [OpenAIResponseMessage(content="fake_input", role="user")]
    input = await openai_responses_impl._prepend_previous_response(input_messages, response)

    assert len(input) == 4
    # Check for previous input
    assert isinstance(input[0], OpenAIResponseMessage)
    assert input[0].content[0].text == "fake_previous_input"
    # Check for previous output MCP tool call
    assert isinstance(input[1], OpenAIResponseOutputMessageMCPCall)
    # Check for previous output web search response
    assert isinstance(input[2], OpenAIResponseMessage)
    assert input[2].content[0].text == "fake_tool_call_response"
    # Check for new input
    assert isinstance(input[3], OpenAIResponseMessage)
    assert input[3].content == "fake_input"


async def test_create_openai_response_with_instructions(openai_responses_impl, mock_inference_api):
    # Setup
    input_text = "What is the capital of Ireland?"
    model = "meta-llama/Llama-3.1-8B-Instruct"
    instructions = "You are a geography expert. Provide concise answers."

    mock_inference_api.openai_chat_completion.return_value = fake_stream()

    # Execute
    await openai_responses_impl.create_openai_response(
        CreateResponseRequest(input=input_text, model=model, instructions=instructions)
    )

    # Verify
    mock_inference_api.openai_chat_completion.assert_called_once()
    call_args = mock_inference_api.openai_chat_completion.call_args
    params = call_args.args[0]
    sent_messages = params.messages

    # Check that instructions were prepended as a system message
    assert len(sent_messages) == 2
    assert sent_messages[0].role == "system"
    assert sent_messages[0].content == instructions
    assert sent_messages[1].role == "user"
    assert sent_messages[1].content == input_text


async def test_create_openai_response_with_instructions_and_multiple_messages(
    openai_responses_impl, mock_inference_api, mock_files_api
):
    # Setup
    input_messages = [
        OpenAIResponseMessage(role="user", content="Name some towns in Ireland", name=None),
        OpenAIResponseMessage(
            role="assistant",
            content="Galway, Longford, Sligo",
            name=None,
        ),
        OpenAIResponseMessage(role="user", content="Which is the largest?", name=None),
    ]
    model = "meta-llama/Llama-3.1-8B-Instruct"
    instructions = "You are a geography expert. Provide concise answers."

    mock_inference_api.openai_chat_completion.return_value = fake_stream()

    # Execute
    await openai_responses_impl.create_openai_response(
        CreateResponseRequest(input=input_messages, model=model, instructions=instructions)
    )

    # Verify
    mock_inference_api.openai_chat_completion.assert_called_once()
    call_args = mock_inference_api.openai_chat_completion.call_args
    params = call_args.args[0]
    sent_messages = params.messages

    # Check that instructions were prepended as a system message
    assert len(sent_messages) == 4  # 1 system + 3 input messages
    assert sent_messages[0].role == "system"
    assert sent_messages[0].content == instructions

    # Check the rest of the messages were converted correctly
    assert sent_messages[1].role == "user"
    assert sent_messages[1].content == "Name some towns in Ireland"
    assert sent_messages[2].role == "assistant"
    assert sent_messages[2].content == "Galway, Longford, Sligo"
    assert sent_messages[3].role == "user"
    assert sent_messages[3].content == "Which is the largest?"


async def test_create_openai_response_with_instructions_and_previous_response(
    openai_responses_impl, mock_responses_store, mock_inference_api
):
    """Test prepending both instructions and previous response."""

    input_item_message = OpenAIResponseMessage(
        id="123",
        content="Name some towns in Ireland",
        role="user",
    )
    response_output_message = OpenAIResponseMessage(
        id="123",
        content="Galway, Longford, Sligo",
        status="completed",
        role="assistant",
    )
    response = _OpenAIResponseObjectWithInputAndMessages(
        created_at=1,
        id="resp_123",
        model="fake_model",
        output=[response_output_message],
        status="completed",
        text=OpenAIResponseText(format=OpenAIResponseTextFormatText()),
        input=[input_item_message],
        messages=[
            OpenAIUserMessageParam(content="Name some towns in Ireland"),
            OpenAIAssistantMessageParam(content="Galway, Longford, Sligo"),
        ],
        store=True,
    )
    mock_responses_store.get_response_object.return_value = response

    model = "meta-llama/Llama-3.1-8B-Instruct"
    instructions = "You are a geography expert. Provide concise answers."

    mock_inference_api.openai_chat_completion.return_value = fake_stream()

    # Execute
    await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input="Which is the largest?", model=model, instructions=instructions, previous_response_id="123"
        )
    )

    # Verify
    mock_inference_api.openai_chat_completion.assert_called_once()
    call_args = mock_inference_api.openai_chat_completion.call_args
    params = call_args.args[0]
    sent_messages = params.messages

    # Check that instructions were prepended as a system message
    assert len(sent_messages) == 4, sent_messages
    assert sent_messages[0].role == "system"
    assert sent_messages[0].content == instructions

    # Check the rest of the messages were converted correctly
    assert sent_messages[1].role == "user"
    assert sent_messages[1].content == "Name some towns in Ireland"
    assert sent_messages[2].role == "assistant"
    assert sent_messages[2].content == "Galway, Longford, Sligo"
    assert sent_messages[3].role == "user"
    assert sent_messages[3].content == "Which is the largest?"


async def test_create_openai_response_with_previous_response_instructions(
    openai_responses_impl, mock_responses_store, mock_inference_api
):
    """Test prepending instructions and previous response with instructions."""

    input_item_message = OpenAIResponseMessage(
        id="123",
        content="Name some towns in Ireland",
        role="user",
    )
    response_output_message = OpenAIResponseMessage(
        id="123",
        content="Galway, Longford, Sligo",
        status="completed",
        role="assistant",
    )
    response = _OpenAIResponseObjectWithInputAndMessages(
        created_at=1,
        id="resp_123",
        model="fake_model",
        output=[response_output_message],
        status="completed",
        text=OpenAIResponseText(format=OpenAIResponseTextFormatText()),
        input=[input_item_message],
        messages=[
            OpenAIUserMessageParam(content="Name some towns in Ireland"),
            OpenAIAssistantMessageParam(content="Galway, Longford, Sligo"),
        ],
        instructions="You are a helpful assistant.",
        store=True,
    )
    mock_responses_store.get_response_object.return_value = response

    model = "meta-llama/Llama-3.1-8B-Instruct"
    instructions = "You are a geography expert. Provide concise answers."

    mock_inference_api.openai_chat_completion.return_value = fake_stream()

    # Execute
    await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input="Which is the largest?", model=model, instructions=instructions, previous_response_id="123"
        )
    )

    # Verify
    mock_inference_api.openai_chat_completion.assert_called_once()
    call_args = mock_inference_api.openai_chat_completion.call_args
    params = call_args.args[0]
    sent_messages = params.messages

    # Check that instructions were prepended as a system message
    # and that the previous response instructions were not carried over
    assert len(sent_messages) == 4, sent_messages
    assert sent_messages[0].role == "system"
    assert sent_messages[0].content == instructions

    # Check the rest of the messages were converted correctly
    assert sent_messages[1].role == "user"
    assert sent_messages[1].content == "Name some towns in Ireland"
    assert sent_messages[2].role == "assistant"
    assert sent_messages[2].content == "Galway, Longford, Sligo"
    assert sent_messages[3].role == "user"
    assert sent_messages[3].content == "Which is the largest?"


async def test_list_openai_response_input_items_delegation(openai_responses_impl, mock_responses_store):
    """Test that list_openai_response_input_items properly delegates to responses_store with correct parameters."""
    # Setup
    response_id = "resp_123"
    after = "msg_after"
    before = "msg_before"
    include = [ResponseItemInclude.file_search_call_results]
    limit = 5
    order = Order.asc

    input_message = OpenAIResponseMessage(
        id="msg_123",
        content="Test message",
        role="user",
    )

    expected_result = ListOpenAIResponseInputItem(data=[input_message])
    mock_responses_store.list_response_input_items.return_value = expected_result

    # Execute with all parameters to test delegation
    result = await openai_responses_impl.list_openai_response_input_items(
        response_id, after=after, before=before, include=include, limit=limit, order=order
    )

    # Verify all parameters are passed through correctly to the store
    mock_responses_store.list_response_input_items.assert_called_once_with(
        response_id, after, before, include, limit, order
    )

    # Verify the result is returned as-is from the store
    assert result.object == "list"
    assert len(result.data) == 1
    assert result.data[0].id == "msg_123"


async def test_get_openai_response_skips_input_reconstruction(openai_responses_impl, mock_responses_store):
    """GET response should avoid reconstructing incremental input because input is not returned."""

    mock_responses_store.get_response_object.return_value = _OpenAIResponseObjectWithInputAndMessages(
        id="resp_get_123",
        object="response",
        created_at=1234567890,
        model="meta-llama/Llama-3.1-8B-Instruct",
        status="completed",
        text=OpenAIResponseText(format=OpenAIResponseTextFormatText()),
        input=[OpenAIResponseMessage(id="msg_1", role="user", content="Hi")],
        output=[],
        store=True,
    )

    result = await openai_responses_impl.get_openai_response("resp_get_123")

    mock_responses_store.get_response_object.assert_awaited_once_with(
        "resp_get_123",
        reconstruct_input=False,
    )
    assert result.id == "resp_get_123"


async def test_responses_store_list_input_items_logic():
    """Test ResponsesStore list_response_input_items logic - mocks get_response_object to test actual ordering/limiting."""

    # Create mock store and response store
    mock_sql_store = AsyncMock()
    backend_name = "sql_responses_test"
    register_sqlstore_backends({backend_name: SqliteSqlStoreConfig(db_path="mock_db_path")})
    responses_store = ResponsesStore(
        ResponsesStoreReference(backend=backend_name, table_name="responses"), policy=default_policy()
    )
    responses_store.sql_store = mock_sql_store

    # Setup test data - multiple input items
    input_items = [
        OpenAIResponseMessage(id="msg_1", content="First message", role="user"),
        OpenAIResponseMessage(id="msg_2", content="Second message", role="user"),
        OpenAIResponseMessage(id="msg_3", content="Third message", role="user"),
        OpenAIResponseMessage(id="msg_4", content="Fourth message", role="user"),
    ]

    response_with_input = _OpenAIResponseObjectWithInputAndMessages(
        id="resp_123",
        model="test_model",
        created_at=1234567890,
        object="response",
        status="completed",
        output=[],
        text=OpenAIResponseText(format=(OpenAIResponseTextFormatText())),
        input=input_items,
        messages=[OpenAIUserMessageParam(content="First message")],
        store=True,
    )

    # Mock the get_response_object method to return our test data
    mock_sql_store.fetch_one.return_value = {"response_object": response_with_input.model_dump()}

    # Test 1: Default behavior (no limit, desc order)
    result = await responses_store.list_response_input_items("resp_123")
    assert result.object == "list"
    assert len(result.data) == 4
    # Should be reversed for desc order
    assert result.data[0].id == "msg_4"
    assert result.data[1].id == "msg_3"
    assert result.data[2].id == "msg_2"
    assert result.data[3].id == "msg_1"

    # Test 2: With limit=2, desc order
    result = await responses_store.list_response_input_items("resp_123", limit=2, order=Order.desc)
    assert result.object == "list"
    assert len(result.data) == 2
    # Should be first 2 items in desc order
    assert result.data[0].id == "msg_4"
    assert result.data[1].id == "msg_3"

    # Test 3: With limit=2, asc order
    result = await responses_store.list_response_input_items("resp_123", limit=2, order=Order.asc)
    assert result.object == "list"
    assert len(result.data) == 2
    # Should be first 2 items in original order (asc)
    assert result.data[0].id == "msg_1"
    assert result.data[1].id == "msg_2"

    # Test 4: Asc order without limit
    result = await responses_store.list_response_input_items("resp_123", order=Order.asc)
    assert result.object == "list"
    assert len(result.data) == 4
    # Should be in original order (asc)
    assert result.data[0].id == "msg_1"
    assert result.data[1].id == "msg_2"
    assert result.data[2].id == "msg_3"
    assert result.data[3].id == "msg_4"

    # Test 5: Large limit (larger than available items)
    result = await responses_store.list_response_input_items("resp_123", limit=10, order=Order.desc)
    assert result.object == "list"
    assert len(result.data) == 4  # Should return all available items
    assert result.data[0].id == "msg_4"

    # Test 6: Zero limit edge case
    result = await responses_store.list_response_input_items("resp_123", limit=0, order=Order.asc)
    assert result.object == "list"
    assert len(result.data) == 0  # Should return no items


async def test_store_response_uses_incremental_input_with_previous_response(
    openai_responses_impl, mock_responses_store, mock_inference_api
):
    """Test that storage uses only new input items when previous_response_id is provided,
    with incremental_input=True flag to enable O(n) storage instead of O(n²)."""

    # Setup - Create a previous response that should be included in the stored input
    previous_response = _OpenAIResponseObjectWithInputAndMessages(
        id="resp-previous-123",
        object="response",
        created_at=1234567890,
        model="meta-llama/Llama-3.1-8B-Instruct",
        status="completed",
        text=OpenAIResponseText(format=OpenAIResponseTextFormatText()),
        input=[
            OpenAIResponseMessage(
                id="msg-prev-user", role="user", content=[OpenAIResponseInputMessageContentText(text="What is 2+2?")]
            )
        ],
        output=[
            OpenAIResponseMessage(
                id="msg-prev-assistant",
                role="assistant",
                content=[OpenAIResponseOutputMessageContentOutputText(text="2+2 equals 4.")],
            )
        ],
        messages=[
            OpenAIUserMessageParam(content="What is 2+2?"),
            OpenAIAssistantMessageParam(content="2+2 equals 4."),
        ],
        store=True,
    )

    mock_responses_store.get_response_object.return_value = previous_response

    current_input = "Now what is 3+3?"
    model = "meta-llama/Llama-3.1-8B-Instruct"

    mock_inference_api.openai_chat_completion.return_value = fake_stream()

    # Execute - Create response with previous_response_id
    result = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(input=current_input, model=model, previous_response_id="resp-previous-123", store=True)
    )

    store_call_args = mock_responses_store.upsert_response_object.call_args
    stored_input = store_call_args.kwargs["input"]

    # Only the new input for this turn should be stored (not the full accumulated history)
    assert len(stored_input) == 1
    assert stored_input[0].role == "user"
    assert stored_input[0].content[0].text == "Now what is 3+3?"

    # The incremental_input flag must be set so the store knows to reconstruct on read
    assert store_call_args.kwargs["incremental_input"] is True
    assert store_call_args.kwargs["response_object"].previous_response_id == "resp-previous-123"

    # Verify the response itself is correct
    assert result.model == model
    assert result.status == "completed"


async def test_store_response_disables_incremental_input_when_auto_compaction_applies(
    openai_responses_impl, mock_responses_store, mock_inference_api
):
    """When auto-compaction rewrites history, storage must persist the effective compacted input snapshot."""

    previous_response = _OpenAIResponseObjectWithInputAndMessages(
        id="resp-previous-123",
        object="response",
        created_at=1234567890,
        model="meta-llama/Llama-3.1-8B-Instruct",
        status="completed",
        text=OpenAIResponseText(format=OpenAIResponseTextFormatText()),
        input=[
            OpenAIResponseMessage(
                id="msg-prev-user",
                role="user",
                content=[OpenAIResponseInputMessageContentText(text="What is 2+2?")],
            )
        ],
        output=[
            OpenAIResponseMessage(
                id="msg-prev-assistant",
                role="assistant",
                content=[OpenAIResponseOutputMessageContentOutputText(text="2+2 equals 4.")],
            )
        ],
        messages=[
            OpenAIUserMessageParam(content="What is 2+2?"),
            OpenAIAssistantMessageParam(content="2+2 equals 4."),
        ],
        store=True,
    )

    mock_responses_store.get_response_object.return_value = previous_response
    mock_inference_api.openai_chat_completion.return_value = fake_stream()

    compacted_input = [
        OpenAIResponseMessage(
            id="msg-compacted-user",
            role="user",
            content=[OpenAIResponseInputMessageContentText(text="Now what is 3+3?")],
        ),
        OpenAIResponseCompaction(id="cmp_123", encrypted_content="Compacted context summary"),
    ]
    openai_responses_impl._maybe_auto_compact = AsyncMock(return_value=compacted_input)

    await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input="Now what is 3+3?",
            model="meta-llama/Llama-3.1-8B-Instruct",
            previous_response_id="resp-previous-123",
            context_management=[{"type": "compaction", "compact_threshold": 1}],
            store=True,
        )
    )

    openai_responses_impl._maybe_auto_compact.assert_awaited_once()
    store_call_args = mock_responses_store.upsert_response_object.call_args
    stored_input = store_call_args.kwargs["input"]

    assert store_call_args.kwargs["incremental_input"] is False
    assert len(stored_input) == 2
    assert isinstance(stored_input[0], OpenAIResponseMessage)
    assert stored_input[0].content[0].text == "Now what is 3+3?"
    assert isinstance(stored_input[1], OpenAIResponseCompaction)
    assert stored_input[1].encrypted_content == "Compacted context summary"


@pytest.mark.parametrize(
    "text_format, response_format",
    [
        (OpenAIResponseText(format=OpenAIResponseTextFormatText()), None),
        (
            OpenAIResponseText(format=OpenAIResponseTextFormatJSONSchema(name="Test", schema={"foo": "bar"})),
            OpenAIResponseFormatJSONSchema(json_schema=OpenAIJSONSchema(name="Test", schema_={"foo": "bar"})),
        ),
        (OpenAIResponseText(format=OpenAIResponseTextFormatJSONObject()), OpenAIResponseFormatJSONObject()),
        # ensure text param with no format specified defaults to None
        (OpenAIResponseText(format=None), None),
        # ensure text param of None defaults to None
        (None, None),
    ],
)
async def test_create_openai_response_with_text_format(
    openai_responses_impl, mock_inference_api, text_format, response_format
):
    """Test creating Responses with text formats."""
    # Setup
    input_text = "How hot it is in San Francisco today?"
    model = "meta-llama/Llama-3.1-8B-Instruct"

    mock_inference_api.openai_chat_completion.return_value = fake_stream()

    # Execute
    _result = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(input=input_text, model=model, text=text_format)
    )

    # Verify
    first_call = mock_inference_api.openai_chat_completion.call_args_list[0]
    first_params = first_call.args[0]
    assert first_params.messages[0].content == input_text
    assert first_params.response_format == response_format


async def test_create_openai_response_with_invalid_text_format(openai_responses_impl, mock_inference_api):
    """Test creating an OpenAI response with an invalid text format."""
    # Setup
    input_text = "How hot it is in San Francisco today?"
    model = "meta-llama/Llama-3.1-8B-Instruct"

    # Execute
    with pytest.raises(ValueError):
        _result = await openai_responses_impl.create_openai_response(
            CreateResponseRequest(input=input_text, model=model, text=OpenAIResponseText(format={"type": "invalid"}))
        )


async def test_create_openai_response_with_output_types_as_input(
    openai_responses_impl, mock_inference_api, mock_responses_store
):
    """Test that response outputs can be used as inputs in multi-turn conversations.

    Before adding OpenAIResponseOutput types to OpenAIResponseInput,
    creating a _OpenAIResponseObjectWithInputAndMessages with some output types
    in the input field would fail with a Pydantic ValidationError.

    This test simulates storing a response where the input contains output message
    types (MCP calls, function calls), which happens in multi-turn conversations.
    """
    model = "meta-llama/Llama-3.1-8B-Instruct"

    # Mock the inference response
    mock_inference_api.openai_chat_completion.return_value = fake_stream()

    # Create a response with store=True to trigger the storage path
    result = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(input="What's the weather?", model=model, stream=True, temperature=0.1, store=True)
    )

    # Consume the stream
    _ = [chunk async for chunk in result]

    # Verify store was called
    assert mock_responses_store.upsert_response_object.called

    # Get the stored data
    store_call_args = mock_responses_store.upsert_response_object.call_args
    stored_response = store_call_args.kwargs["response_object"]

    # Now simulate a multi-turn conversation where outputs become inputs
    input_with_output_types = [
        OpenAIResponseMessage(role="user", content="What's the weather?", name=None),
        # These output types need to be valid OpenAIResponseInput
        OpenAIResponseOutputMessageFunctionToolCall(
            call_id="call_123",
            name="get_weather",
            arguments='{"city": "Tokyo"}',
            type="function_call",
        ),
        OpenAIResponseOutputMessageMCPCall(
            id="mcp_456",
            type="mcp_call",
            server_label="weather_server",
            name="get_temperature",
            arguments='{"location": "Tokyo"}',
            output="25°C",
        ),
    ]

    # This simulates storing a response in a multi-turn conversation
    # where previous outputs are included in the input.
    stored_with_outputs = _OpenAIResponseObjectWithInputAndMessages(
        id=stored_response.id,
        created_at=stored_response.created_at,
        model=stored_response.model,
        status=stored_response.status,
        output=stored_response.output,
        input=input_with_output_types,  # This will trigger Pydantic validation
        messages=None,
        store=True,
    )

    assert stored_with_outputs.input == input_with_output_types
    assert len(stored_with_outputs.input) == 3


async def test_prepare_input_items_for_storage_assigns_unique_ids(openai_responses_impl):
    """Test that list-input messages without IDs are assigned unique msg_ IDs."""
    messages = [
        OpenAIResponseMessage(
            role="user",
            content=[OpenAIResponseInputMessageContentText(text="Hi")],
        ),
        OpenAIResponseMessage(
            role="user",
            content=[OpenAIResponseInputMessageContentText(text="Answer briefly.")],
        ),
    ]

    prepared = openai_responses_impl._prepare_input_items_for_storage(messages)
    assert len(prepared) == 2
    assert all(isinstance(item, OpenAIResponseMessage) for item in prepared)
    assert all(item.id is not None for item in prepared)
    assert all(item.id.startswith("msg_") for item in prepared)
    assert prepared[0].id != prepared[1].id


async def test_prepare_input_items_for_storage_preserves_existing_id(openai_responses_impl):
    """Test that messages with existing IDs retain them."""
    messages = [
        OpenAIResponseMessage(
            role="user",
            content=[OpenAIResponseInputMessageContentText(text="Custom")],
            id="msg_existing_12345",
        ),
    ]

    prepared = openai_responses_impl._prepare_input_items_for_storage(messages)
    assert len(prepared) == 1
    assert prepared[0].id == "msg_existing_12345"


async def test_create_openai_response_with_list_input_stores_ids(
    openai_responses_impl, mock_inference_api, mock_responses_store
):
    """Test that creating a response with list of messages stores each with an ID."""
    mock_inference_api.openai_chat_completion.return_value = fake_stream()

    messages = [
        OpenAIResponseMessage(
            role="user",
            content=[OpenAIResponseInputMessageContentText(text="Hi")],
        ),
        OpenAIResponseMessage(
            role="user",
            content=[OpenAIResponseInputMessageContentText(text="Answer briefly.")],
        ),
    ]

    await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input=messages,
            model="meta-llama/Llama-3.1-8B-Instruct",
            temperature=0.1,
            stream=False,
            store=True,
        )
    )

    assert mock_responses_store.upsert_response_object.called
    store_call_args = mock_responses_store.upsert_response_object.call_args
    stored_input = store_call_args.kwargs["input"]
    assert len(stored_input) == 2
    assert all(item.id is not None for item in stored_input)
    assert all(item.id.startswith("msg_") for item in stored_input)
    assert stored_input[0].id != stored_input[1].id


async def test_background_response_queued_snapshot_stores_input_with_ids(
    openai_responses_impl, mock_responses_store, monkeypatch
):
    """The queued snapshot of a background response must store input items with ids. (#7057)"""

    async def _no_workers():
        pass

    # Keep the test hermetic: a live worker would consume the queue item and need a full
    # lifecycle (and the worker's cancellation handling is not under test here).
    monkeypatch.setattr(openai_responses_impl, "_ensure_workers_started", _no_workers)

    messages = [
        OpenAIResponseMessage(
            role="user",
            content=[OpenAIResponseInputMessageContentText(text="Hi")],
        ),
        OpenAIResponseMessage(
            role="user",
            content=[OpenAIResponseInputMessageContentText(text="Answer briefly.")],
        ),
    ]

    await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input=messages,
            model="meta-llama/Llama-3.1-8B-Instruct",
            background=True,
        )
    )

    assert mock_responses_store.store_response_object.called
    stored_input = mock_responses_store.store_response_object.call_args.kwargs["input"]
    assert len(stored_input) == 2
    assert all(item.id is not None for item in stored_input)
    assert all(item.id.startswith("msg_") for item in stored_input)
    assert stored_input[0].id != stored_input[1].id


async def test_background_response_enqueues_prepared_items_matching_queued_snapshot(
    openai_responses_impl, mock_responses_store, monkeypatch
):
    """The background worker must receive the prepared input items (same ids as the queued snapshot),
    so stored ids stay stable for the response lifetime instead of being re-assigned on completion.
    The raw request input is passed separately for generation so the provider request body is
    unchanged. (#7057)"""

    async def _no_workers():
        pass

    # Keep the test hermetic: a live worker would race with get_nowait() for the queue item.
    monkeypatch.setattr(openai_responses_impl, "_ensure_workers_started", _no_workers)

    messages = [
        OpenAIResponseMessage(
            role="user",
            content=[OpenAIResponseInputMessageContentText(text="Hi")],
        ),
        OpenAIResponseMessage(
            role="user",
            content=[OpenAIResponseInputMessageContentText(text="Answer briefly.")],
        ),
    ]

    await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input=messages,
            model="meta-llama/Llama-3.1-8B-Instruct",
            background=True,
        )
    )

    work_item = openai_responses_impl._background_queue.get_nowait()
    enqueued_items = work_item.kwargs["input_items"]
    assert len(enqueued_items) == 2
    assert all(item.id is not None for item in enqueued_items)

    queued_input = mock_responses_store.store_response_object.call_args.kwargs["input"]
    assert [item.id for item in enqueued_items] == [item.id for item in queued_input]


async def test_prepare_input_items_for_storage_assigns_ids_to_non_message_items(openai_responses_impl):
    """Test that non-message input items without IDs are assigned IDs with a prefix for their type."""
    items = [
        OpenAIResponseOutputMessageFunctionToolCall(call_id="call_123", name="get_weather", arguments="{}"),
        OpenAIResponseInputFunctionToolCallOutput(call_id="call_123", output="25C"),
        OpenAIResponseMCPApprovalResponse(approval_request_id="mcpr_123", approve=True),
        OpenAIResponseCompaction(encrypted_content="Summary of earlier turns."),
        OpenAIResponseOutputMessageFunctionToolCall(
            call_id="call_456", name="get_weather", arguments="{}", id="fc_existing_12345"
        ),
    ]

    prepared = openai_responses_impl._prepare_input_items_for_storage(items)
    assert [item.type for item in prepared] == [item.type for item in items]
    assert prepared[0].id.startswith("fc_")
    assert prepared[1].id.startswith("msg_")
    assert prepared[2].id.startswith("msg_")
    assert prepared[3].id.startswith("cmp_")
    assert prepared[4].id == "fc_existing_12345"
    assert len({item.id for item in prepared}) == len(prepared)


async def test_create_openai_response_with_function_call_input_stores_ids(
    openai_responses_impl, mock_inference_api, mock_responses_store
):
    """Test that function call items passed back as input are stored with IDs."""
    mock_inference_api.openai_chat_completion.return_value = fake_stream()

    items = [
        OpenAIResponseMessage(role="user", content="What's the weather in Tokyo?"),
        OpenAIResponseOutputMessageFunctionToolCall(call_id="call_123", name="get_weather", arguments="{}"),
        OpenAIResponseInputFunctionToolCallOutput(call_id="call_123", output="25C"),
    ]

    await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input=items,
            model="meta-llama/Llama-3.1-8B-Instruct",
            temperature=0.1,
            stream=False,
            store=True,
        )
    )

    assert mock_responses_store.upsert_response_object.called
    stored_input = mock_responses_store.upsert_response_object.call_args.kwargs["input"]
    assert len(stored_input) == 3
    assert all(item.id is not None for item in stored_input)
    assert stored_input[1].id.startswith("fc_")
    assert len({item.id for item in stored_input}) == 3


@pytest.fixture
async def sqlite_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, openai_responses_impl, mock_inference_api
) -> AsyncIterator[tuple[ResponsesStore, list[str]]]:
    backend_name = f"sql_responses_{uuid4().hex}"
    register_sqlstore_backends({backend_name: SqliteSqlStoreConfig(db_path=str(tmp_path / "responses.db"))})
    store = ResponsesStore(
        ResponsesStoreReference(backend=backend_name, table_name="responses"), policy=default_policy()
    )
    await store.initialize()
    read_ids: list[str] = []
    orig_fetch_one = store.sql_store.fetch_one

    async def counting_fetch_one(table: str, *args: Any, **kwargs: Any) -> dict[str, Any] | None:
        row = await orig_fetch_one(table, *args, **kwargs)
        if table == "responses" and row is not None and "response_object" in row:
            read_ids.append(row["response_object"]["id"])
        return row

    monkeypatch.setattr(store.sql_store, "fetch_one", counting_fetch_one)
    openai_responses_impl.responses_store = store
    mock_inference_api.openai_chat_completion.side_effect = lambda p: (
        fake_stream() if p.stream else load_chat_completion_fixture("simple_chat_completion.yaml")
    )
    try:
        yield store, read_ids
    finally:
        await store.shutdown()


async def _store_completed_turn(
    store: ResponsesStore, resp_id: str, text: str, out: list[Any], msgs: list[Any], prev: str | None = None
) -> None:
    resp = OpenAIResponseObject(
        id=resp_id, created_at=1, model="m", status="completed", previous_response_id=prev, output=out, store=True
    )
    user_msg: list[OpenAIResponseInput] = [OpenAIResponseMessage(id=f"in-{resp_id}", role="user", content=text)]
    await store.store_response_object(resp, user_msg, msgs, incremental_input=prev is not None)


async def test_previous_response_turn_reads_only_last_row(sqlite_store, openai_responses_impl, mock_inference_api):
    store, read_ids = sqlite_store
    prev_id: str | None = None
    for idx in range(5):
        read_ids.clear()
        req = CreateResponseRequest(input=f"Turn {idx}", model="m", previous_response_id=prev_id, store=True)
        resp = await openai_responses_impl.create_openai_response(req)
        if prev_id is not None:
            assert set(read_ids) <= {prev_id, resp.id}
        prev_id = resp.id
    sent = mock_inference_api.openai_chat_completion.call_args_list[-1].args[0].messages
    assert [m.content for m in sent if m.role == "user"] == [f"Turn {i}" for i in range(5)]
    assert prev_id is not None
    assert len((await store.list_response_input_items(prev_id, order=Order.asc)).data) == 9


async def test_previous_response_reconstructs_when_context_management_set(sqlite_store, openai_responses_impl):
    store, _ = sqlite_store
    r1 = await openai_responses_impl.create_openai_response(CreateResponseRequest(input="T1", model="m", store=True))
    r2 = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(input="T2", model="m", previous_response_id=r1.id, store=True)
    )
    cm = [ContextManagement(type="compaction", compact_threshold=1)]
    r3 = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(input="T3", model="m", previous_response_id=r2.id, context_management=cm, store=True)
    )
    stored = await store.get_response_object(r3.id, reconstruct_input=False)
    assert stored.input_storage_mode is None
    msgs = [i for i in stored.input if isinstance(i, OpenAIResponseMessage) and isinstance(i.content, list)]
    texts = [p.text for i in msgs for p in i.content if isinstance(p, OpenAIResponseInputMessageContentText)]
    assert texts == ["T1", "T2", "T3"]


async def test_previous_response_reconstructs_legacy_row_without_messages(
    sqlite_store, openai_responses_impl, mock_inference_api
):
    store, _ = sqlite_store
    await _store_completed_turn(store, "r1", "Q1", [OpenAIResponseMessage(id="o1", role="assistant", content="A1")], [])
    await _store_completed_turn(
        store, "r2", "Q2", [OpenAIResponseMessage(id="o2", role="assistant", content="A2")], [], "r1"
    )
    await openai_responses_impl.create_openai_response(
        CreateResponseRequest(input="Q3", model="m", previous_response_id="r2", store=True)
    )
    sent = mock_inference_api.openai_chat_completion.call_args.args[0].messages
    got = [m.content if isinstance(m.content, str) else m.content[0].text for m in sent]
    assert got == ["Q1", "A1", "Q2", "A2", "Q3"]


async def test_previous_response_reconstructs_only_for_older_mcp_approval(sqlite_store, openai_responses_impl):
    store, read_ids = sqlite_store
    req_old = OpenAIResponseMCPApprovalRequest(id="mcpr_old", name="run_tool", arguments="{}", server_label="srv")
    req_new = OpenAIResponseMCPApprovalRequest(id="mcpr_new", name="run_tool", arguments="{}", server_label="srv")
    m1 = [OpenAIUserMessageParam(content="Run old")]
    await _store_completed_turn(store, "r1", "Run old", [req_old], m1)
    await _store_completed_turn(
        store, "r2", "Run new", [req_new], [*m1, OpenAIUserMessageParam(content="Run new")], "r1"
    )
    cases: list[tuple[list[OpenAIResponseInput], set[str]]] = [
        ([OpenAIResponseMCPApprovalResponse(approval_request_id="mcpr_new", approve=True)], set()),
        ([req_old, OpenAIResponseMCPApprovalResponse(approval_request_id="mcpr_old", approve=True)], set()),
        ([OpenAIResponseMCPApprovalResponse(approval_request_id="mcpr_old", approve=True)], {"r1"}),
    ]
    for inp, expected_ancestors in cases:
        read_ids.clear()
        await openai_responses_impl.create_openai_response(
            CreateResponseRequest(input=inp, model="m", previous_response_id="r2", store=False)
        )
        assert (set(read_ids) - {"r2"}) == expected_ancestors
