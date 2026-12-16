# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

import json
import logging  # allow-direct-logging

import httpx2
import ogx_client
import openai
import pytest

from ogx.core.datatypes import AuthenticationRequiredError
from tests.common.mcp import dependency_tools, make_mcp_server
from tests.integration.fixtures.thinking_off import is_library_client

from .fixtures.test_cases import (
    custom_tool_test_cases,
    mcp_tool_test_cases,
    multi_turn_tool_execution_streaming_test_cases,
    multi_turn_tool_execution_test_cases,
)
from .helpers import (
    assert_text_contains,
    normalize_text,
    skip_if_provider_is_vertexai,
    skip_if_text_model_prefix,
    upload_file,
)
from .streaming_assertions import StreamingValidator


@pytest.fixture(autouse=True)
def _skip_tool_tests_for_unreliable_tool_calling(request):
    """Skip all tool tests for models with unreliable tool calling."""
    skip_if_text_model_prefix(request, "watsonx/", "WatsonX does not reliably support tool calling")
    skip_if_text_model_prefix(request, "bedrock/", "Bedrock GPT-OSS does not reliably support tool calling")


# Port must match the connector URL configured in ci-tests/config.yaml
CONNECTOR_MCP_PORT = 5199


@pytest.mark.parametrize("case", mcp_tool_test_cases)
def test_response_non_streaming_mcp_tool(responses_client, client_with_models, text_model_id, case, caplog):
    skip_if_provider_is_vertexai(
        client_with_models, text_model_id, "MCP tool calling behavior differs from expected output structure"
    )
    with make_mcp_server(port=CONNECTOR_MCP_PORT) as _mcp_server_info:
        tools = case.tools

        response = responses_client.responses.create(
            model=text_model_id,
            input=case.input,
            tools=tools,
            stream=False,
        )

        assert len(response.output) >= 3
        list_tools = response.output[0]
        assert list_tools.type == "mcp_list_tools"
        assert list_tools.server_label == "localmcp"
        assert len(list_tools.tools) == 2
        assert {t.name for t in list_tools.tools} == {
            "get_boiling_point",
            "greet_everyone",
        }

        call = response.output[1]
        assert call.type == "mcp_call"
        assert call.name == "get_boiling_point"
        args = json.loads(call.arguments)
        assert args["liquid_name"] == "myawesomeliquid"
        # celsius has a default value of True, so it may be omitted or explicitly set
        assert args.get("celsius", True) is True
        assert call.error is None
        assert "-100" in call.output

        # sometimes the model will call the tool again, so we need to get the last message
        message = response.output[-1]
        text_content = message.content[0].text
        assert_text_contains(text_content, "-100")

    with make_mcp_server(port=CONNECTOR_MCP_PORT, required_auth_token="test-token") as _mcp_server_info:
        tools = [dict(t) for t in case.tools]

        exc_type = (
            AuthenticationRequiredError
            if is_library_client(responses_client)
            else (httpx2.HTTPStatusError, openai.AuthenticationError, ogx_client.AuthenticationError)
        )
        # Suppress expected auth error logs only for the failing auth attempt
        with caplog.at_level(logging.CRITICAL, logger="ogx.providers.inline.responses.builtin.responses.streaming"):
            with pytest.raises(exc_type):
                responses_client.responses.create(
                    model=text_model_id,
                    input=case.input,
                    tools=tools,
                    stream=False,
                )

        for tool in tools:
            if tool["type"] == "mcp":
                tool["authorization"] = "test-token"

        response = responses_client.responses.create(
            model=text_model_id,
            input=case.input,
            tools=tools,
            stream=False,
        )
        assert len(response.output) >= 3


@pytest.mark.parametrize("case", mcp_tool_test_cases)
def test_response_sequential_mcp_tool(responses_client, client_with_models, text_model_id, case):
    skip_if_provider_is_vertexai(
        client_with_models, text_model_id, "MCP tool calling behavior differs from expected output structure"
    )
    with make_mcp_server(port=CONNECTOR_MCP_PORT) as _mcp_server_info:
        tools = case.tools

        response = responses_client.responses.create(
            model=text_model_id,
            input=case.input,
            tools=tools,
            stream=False,
        )

        assert len(response.output) >= 3
        list_tools = response.output[0]
        assert list_tools.type == "mcp_list_tools"
        assert list_tools.server_label == "localmcp"
        assert len(list_tools.tools) == 2
        assert {t.name for t in list_tools.tools} == {
            "get_boiling_point",
            "greet_everyone",
        }

        call = response.output[1]
        assert call.type == "mcp_call"
        assert call.name == "get_boiling_point"
        args = json.loads(call.arguments)
        assert args["liquid_name"] == "myawesomeliquid"
        # celsius has a default value of True, so it may be omitted or explicitly set
        assert args.get("celsius", True) is True
        assert call.error is None
        assert "-100" in call.output

        # sometimes the model will call the tool again, so we need to get the last message
        message = response.output[-1]
        text_content = message.content[0].text
        assert normalize_text("boiling point") in normalize_text(text_content) or "-100" in text_content, (
            f"Expected 'boiling point' or tool result '-100' in response: {text_content}"
        )

        response2 = responses_client.responses.create(
            model=text_model_id, input=case.input, tools=tools, stream=False, previous_response_id=response.id
        )

        assert len(response2.output) >= 1
        message = response2.output[-1]
        text_content = message.content[0].text
        assert normalize_text("boiling point") in normalize_text(text_content) or "-100" in text_content, (
            f"Expected 'boiling point' or tool result '-100' in response: {text_content}"
        )


def test_response_connector_resolution_mcp_tool(responses_client, client_with_models, text_model_id):
    """Test that connector_id is resolved to the server_url from the registered connector
    and the MCP tool call goes through correctly.

    The 'test-mcp-connector' connector is pre-registered in the ci-tests config with
    url http://localhost:5199/sse. This test starts an MCP server on that port and
    references the connector by connector_id instead of server_url.
    """
    skip_if_provider_is_vertexai(
        client_with_models, text_model_id, "MCP tool calling behavior differs from expected output structure"
    )
    with make_mcp_server(port=CONNECTOR_MCP_PORT) as _mcp_server_info:
        tools = [
            {
                "type": "mcp",
                "server_label": "localmcp",
                "connector_id": "test-mcp-connector",
            }
        ]

        response = responses_client.responses.create(
            model=text_model_id,
            input="What is the boiling point of myawesomeliquid in Celsius?",
            tools=tools,
            stream=False,
        )

        assert len(response.output) >= 3

        list_tools = response.output[0]
        assert list_tools.type == "mcp_list_tools"
        assert list_tools.server_label == "localmcp"
        assert len(list_tools.tools) == 2
        assert {t.name for t in list_tools.tools} == {
            "get_boiling_point",
            "greet_everyone",
        }

        call = response.output[1]
        assert call.type == "mcp_call"
        assert call.name == "get_boiling_point"
        args = json.loads(call.arguments)
        assert args["liquid_name"] == "myawesomeliquid"
        assert args.get("celsius", True) is True
        assert call.error is None
        assert "-100" in call.output

        message = response.output[-1]
        text_content = message.content[0].text
        assert_text_contains(text_content, "-100")


@pytest.mark.parametrize("case", mcp_tool_test_cases)
@pytest.mark.parametrize("approve", [True, False])
def test_response_mcp_tool_approval(responses_client, client_with_models, text_model_id, case, approve):
    skip_if_provider_is_vertexai(
        client_with_models, text_model_id, "MCP tool calling behavior differs from expected output structure"
    )
    with make_mcp_server(port=CONNECTOR_MCP_PORT) as _mcp_server_info:
        tools = [dict(t) for t in case.tools]
        for tool in tools:
            tool["require_approval"] = "always"

        response = responses_client.responses.create(
            model=text_model_id,
            input=case.input,
            tools=tools,
            stream=False,
        )

        assert len(response.output) >= 2
        list_tools = response.output[0]
        assert list_tools.type == "mcp_list_tools"
        assert list_tools.server_label == "localmcp"
        assert len(list_tools.tools) == 2
        assert {t.name for t in list_tools.tools} == {
            "get_boiling_point",
            "greet_everyone",
        }

        approval_request = response.output[1]
        assert approval_request.type == "mcp_approval_request"
        assert approval_request.name == "get_boiling_point"
        args = json.loads(approval_request.arguments)
        assert args["liquid_name"] == "myawesomeliquid"
        # celsius has a default value of True, so it may be omitted or explicitly set
        assert args.get("celsius", True) is True

        # send approval response
        response = responses_client.responses.create(
            previous_response_id=response.id,
            model=text_model_id,
            input=[{"type": "mcp_approval_response", "approval_request_id": approval_request.id, "approve": approve}],
            tools=tools,
            stream=False,
        )

        if approve:
            assert len(response.output) >= 3
            list_tools = response.output[0]
            assert list_tools.type == "mcp_list_tools"
            assert list_tools.server_label == "localmcp"
            assert len(list_tools.tools) == 2
            assert {t.name for t in list_tools.tools} == {
                "get_boiling_point",
                "greet_everyone",
            }

            call = response.output[1]
            assert call.type == "mcp_call"
            assert call.name == "get_boiling_point"
            args = json.loads(call.arguments)
            assert args["liquid_name"] == "myawesomeliquid"
            # celsius has a default value of True, so it may be omitted or explicitly set
            assert args.get("celsius", True) is True
            assert call.error is None
            assert "-100" in call.output

            # sometimes the model will call the tool again, so we need to get the last message
            message = response.output[-1]
            text_content = message.content[0].text
            assert_text_contains(text_content, "-100")
        else:
            assert len(response.output) >= 1
            for output in response.output:
                assert output.type != "mcp_call"


@pytest.mark.parametrize("case", custom_tool_test_cases)
def test_response_non_streaming_custom_tool(responses_client, text_model_id, case):
    response = responses_client.responses.create(
        model=text_model_id,
        input=case.input,
        tools=case.tools,
        stream=False,
    )
    assert len(response.output) == 1
    assert response.output[0].type == "function_call"
    assert response.output[0].status == "completed"
    assert response.output[0].name == "get_weather"


@pytest.mark.parametrize("case", custom_tool_test_cases)
def test_response_function_call_ordering_1(responses_client, text_model_id, case):
    response = responses_client.responses.create(
        model=text_model_id,
        input=case.input,
        tools=case.tools,
        stream=False,
    )
    assert len(response.output) == 1
    assert response.output[0].type == "function_call"
    assert response.output[0].status == "completed"
    assert response.output[0].name == "get_weather"
    inputs = []
    inputs.append(
        {
            "role": "user",
            "content": case.input,
        }
    )
    inputs.append(
        {
            "type": "function_call_output",
            "output": "It is raining.",
            "call_id": response.output[0].call_id,
        }
    )
    response = responses_client.responses.create(
        model=text_model_id, input=inputs, tools=case.tools, stream=False, previous_response_id=response.id
    )
    assert len(response.output) == 1


def test_response_function_call_ordering_2(responses_client, client_with_models, text_model_id):
    skip_if_provider_is_vertexai(
        client_with_models, text_model_id, "does not guarantee deterministic tool call ordering"
    )
    tools = [
        {
            "type": "function",
            "name": "get_weather",
            "description": "Get current temperature for a given location.",
            "parameters": {
                "additionalProperties": False,
                "properties": {
                    "location": {
                        "description": "City and country e.g. Bogotá, Colombia",
                        "type": "string",
                    }
                },
                "required": ["location"],
                "type": "object",
            },
        }
    ]
    inputs = [
        {
            "role": "user",
            "content": "Is the weather better in San Francisco or Los Angeles?",
        }
    ]
    response = responses_client.responses.create(
        model=text_model_id,
        input=inputs,
        tools=tools,
        stream=False,
    )
    for output in response.output:
        if output.type == "function_call" and output.status == "completed" and output.name == "get_weather":
            inputs.append(output)
    for output in response.output:
        if output.type == "function_call" and output.status == "completed" and output.name == "get_weather":
            weather = "It is raining."
            if "Los Angeles" in output.arguments:
                weather = "It is cloudy."
            inputs.append(
                {
                    "type": "function_call_output",
                    "output": weather,
                    "call_id": output.call_id,
                }
            )
    response = responses_client.responses.create(
        model=text_model_id,
        input=inputs,
        tools=tools,
        stream=False,
    )
    assert len(response.output) == 1
    assert_text_contains(response.output_text, "Los Angeles")


def test_function_call_output_list_text(responses_client, text_model_id):
    """Test that function_call_output.output accepts a list of input_text content blocks."""
    tools = [
        {
            "type": "function",
            "name": "get_weather",
            "description": "Get current temperature for a given location.",
            "parameters": {
                "additionalProperties": False,
                "properties": {
                    "location": {
                        "description": "City and country e.g. Bogotá, Colombia",
                        "type": "string",
                    }
                },
                "required": ["location"],
                "type": "object",
            },
        }
    ]
    response = responses_client.responses.create(
        model=text_model_id,
        input="What is the weather in Paris?",
        tools=tools,
        stream=False,
    )
    assert len(response.output) == 1
    assert response.output[0].type == "function_call"
    call_id = response.output[0].call_id

    inputs = [
        {
            "type": "function_call_output",
            "call_id": call_id,
            "output": [{"type": "input_text", "text": "It is sunny and 22 degrees Celsius in Paris."}],
        },
    ]
    response2 = responses_client.responses.create(
        model=text_model_id,
        input=inputs,
        tools=tools,
        stream=False,
        previous_response_id=response.id,
    )
    assert len(response2.output) == 1
    assert response2.output[0].type == "message"
    assert response2.output_text


def test_function_call_output_list_text_multi_block(responses_client, client_with_models, text_model_id):
    """Test that function_call_output.output accepts multiple input_text blocks in a list."""
    skip_if_provider_is_vertexai(
        client_with_models, text_model_id, "does not properly handle multi-block function call output"
    )
    tools = [
        {
            "type": "function",
            "name": "get_weather",
            "description": "Get current temperature for a given location.",
            "parameters": {
                "additionalProperties": False,
                "properties": {
                    "location": {
                        "description": "City and country e.g. Bogotá, Colombia",
                        "type": "string",
                    }
                },
                "required": ["location"],
                "type": "object",
            },
        }
    ]
    response = responses_client.responses.create(
        model=text_model_id,
        input="What is the weather in London?",
        tools=tools,
        stream=False,
    )
    assert len(response.output) == 1
    assert response.output[0].type == "function_call"
    call_id = response.output[0].call_id

    inputs = [
        {
            "type": "function_call_output",
            "call_id": call_id,
            "output": [
                {"type": "input_text", "text": "Current conditions: overcast skies."},
                {"type": "input_text", "text": "Temperature: 15 degrees Celsius."},
            ],
        },
    ]
    response2 = responses_client.responses.create(
        model=text_model_id,
        input=inputs,
        tools=tools,
        stream=False,
        previous_response_id=response.id,
    )
    assert len(response2.output) == 1
    assert response2.output[0].type == "message"
    assert response2.output_text


def test_function_call_output_list_image(responses_client, client_with_models, vision_model_id):
    """Test that function_call_output.output accepts a list containing an input_image block."""
    if vision_model_id is None:
        pytest.skip("No vision model configured")
    skip_if_provider_is_vertexai(
        client_with_models, vision_model_id, "does not properly handle image in function call output"
    )
    if "llama3.2-vision:11b" in vision_model_id:
        pytest.skip("registry.ollama.ai/library/llama3.2-vision:11b does not support tools")

    tools = [
        {
            "type": "function",
            "name": "capture_screenshot",
            "description": "Capture a screenshot of the current state of the application.",
            "parameters": {
                "additionalProperties": False,
                "properties": {
                    "url": {
                        "description": "The URL of the page to screenshot",
                        "type": "string",
                    }
                },
                "required": ["url"],
                "type": "object",
            },
        }
    ]
    response = responses_client.responses.create(
        model=vision_model_id,
        input="Take a screenshot of example.com and describe what you see.",
        tools=tools,
        stream=False,
    )
    assert len(response.output) == 1
    assert response.output[0].type == "function_call"
    call_id = response.output[0].call_id

    # 50x50 RGB PNG — small but large enough for OpenAI's minimum image requirements
    tiny_png_b64 = (
        "iVBORw0KGgoAAAANSUhEUgAAADIAAAAyCAIAAACRXR/mAAAApklEQVR4nO2YsQ2AMBADnV8qC/FTZSEyVSiCCaKi"
        "Ahe+DqU5vZBluezbhhu1tftnz/zlNQSdemYIOuG6lpQTppaaE4AyxlBzwuOXF3GqrYWgE65rSTlhaqk5AShO+YVT"
        "njjlSXfKn0ilVwg6wSkPd3niLk/c5Rfu8sQpT9zlSfViE99fAi9evdikF5uJuzzxYrPwLk+8yxPv8qR7l4/vL4EX"
        "r6K7/AGZuvY6STxy/gAAAABJRU5ErkJggg=="
    )
    image_data_url = f"data:image/png;base64,{tiny_png_b64}"

    inputs = [
        {
            "type": "function_call_output",
            "call_id": call_id,
            "output": [{"type": "input_image", "image_url": image_data_url}],
        },
    ]
    response2 = responses_client.responses.create(
        model=vision_model_id,
        input=inputs,
        tools=tools,
        # The model may want to call the tool again; force a message so the
        # test validates the list-form function_call_output round-trip, not
        # the model's decision to stop calling tools.
        tool_choice="none",
        stream=False,
        previous_response_id=response.id,
    )
    assert len(response2.output) == 1
    assert response2.output[0].type == "message"
    assert response2.output_text


def test_function_call_output_list_file(responses_client, text_model_id, tmp_path):
    """Test that function_call_output.output accepts a list containing an input_file block."""
    tools = [
        {
            "type": "function",
            "name": "get_report",
            "description": "Retrieve the latest quarterly report for a given company.",
            "parameters": {
                "additionalProperties": False,
                "properties": {
                    "company": {
                        "description": "Company name",
                        "type": "string",
                    }
                },
                "required": ["company"],
                "type": "object",
            },
        }
    ]
    response = responses_client.responses.create(
        model=text_model_id,
        input="Get the latest quarterly report for Acme Corp and summarize it.",
        tools=tools,
        stream=False,
    )
    assert len(response.output) == 1
    assert response.output[0].type == "function_call"
    call_id = response.output[0].call_id

    report_text = "Q3 2024 Report: Revenue was $50M, up 12% YoY. Net income was $8M."
    report_path = tmp_path / "acme_q3_2024.txt"
    report_path.write_text(report_text)
    file_response = upload_file(responses_client, "acme_q3_2024.txt", report_path)

    inputs = [
        {
            "type": "function_call_output",
            "call_id": call_id,
            "output": [{"type": "input_file", "file_id": file_response.id}],
        },
    ]
    response2 = responses_client.responses.create(
        model=text_model_id,
        input=inputs,
        tools=tools,
        stream=False,
        previous_response_id=response.id,
    )
    assert len(response2.output) == 1
    assert response2.output[0].type == "message"
    assert response2.output_text


@pytest.mark.parametrize("case", multi_turn_tool_execution_test_cases)
def test_response_non_streaming_multi_turn_tool_execution(responses_client, client_with_models, text_model_id, case):
    """Test multi-turn tool execution where multiple MCP tool calls are performed in sequence."""
    skip_if_provider_is_vertexai(
        client_with_models, text_model_id, "MCP tool calling behavior differs from expected output structure"
    )
    with make_mcp_server(port=CONNECTOR_MCP_PORT, tools=dependency_tools()) as _mcp_server_info:
        tools = case.tools

        response = responses_client.responses.create(
            input=case.input,
            model=text_model_id,
            tools=tools,
        )

        # Verify we have MCP tool calls in the output
        mcp_list_tools = [output for output in response.output if output.type == "mcp_list_tools"]
        mcp_calls = [output for output in response.output if output.type == "mcp_call"]
        message_outputs = [output for output in response.output if output.type == "message"]

        # Should have exactly 1 MCP list tools message (at the beginning)
        assert len(mcp_list_tools) == 1, f"Expected exactly 1 mcp_list_tools, got {len(mcp_list_tools)}"
        assert mcp_list_tools[0].server_label == "localmcp"
        assert len(mcp_list_tools[0].tools) == 5  # Updated for dependency tools
        expected_tool_names = {
            "get_user_id",
            "get_user_permissions",
            "check_file_access",
            "get_experiment_id",
            "get_experiment_results",
        }
        assert {t.name for t in mcp_list_tools[0].tools} == expected_tool_names

        assert len(mcp_calls) >= 1, f"Expected at least 1 mcp_call, got {len(mcp_calls)}"
        for mcp_call in mcp_calls:
            assert mcp_call.error is None, f"MCP call should not have errors, got: {mcp_call.error}"

        assert len(message_outputs) >= 1, f"Expected at least 1 message output, got {len(message_outputs)}"

        final_message = message_outputs[-1]
        assert final_message.role == "assistant", f"Final message should be from assistant, got {final_message.role}"
        assert final_message.status == "completed", f"Final message should be completed, got {final_message.status}"
        assert len(final_message.content) > 0, "Final message should have content"

        assert_text_contains(response.output_text, case.expected)


@pytest.mark.parametrize("case", multi_turn_tool_execution_streaming_test_cases)
def test_response_streaming_multi_turn_tool_execution(responses_client, client_with_models, text_model_id, case):
    """Test streaming multi-turn tool execution where multiple MCP tool calls are performed in sequence."""
    skip_if_provider_is_vertexai(
        client_with_models, text_model_id, "MCP tool calling behavior differs from expected output structure"
    )
    with make_mcp_server(port=CONNECTOR_MCP_PORT, tools=dependency_tools()) as _mcp_server_info:
        tools = case.tools

        stream = responses_client.responses.create(
            input=case.input,
            model=text_model_id,
            tools=tools,
            stream=True,
        )

        chunks = []
        for chunk in stream:
            chunks.append(chunk)

        # Use validator for common streaming checks
        validator = StreamingValidator(chunks)
        validator.assert_basic_event_sequence()
        validator.assert_response_consistency()
        validator.assert_has_tool_calls()
        validator.assert_has_mcp_events()
        validator.assert_rich_streaming()

        # Get the final response from the last chunk
        final_chunk = chunks[-1]
        if hasattr(final_chunk, "response"):
            final_response = final_chunk.response

            # Verify multi-turn MCP tool execution results
            mcp_list_tools = [output for output in final_response.output if output.type == "mcp_list_tools"]
            mcp_calls = [output for output in final_response.output if output.type == "mcp_call"]
            message_outputs = [output for output in final_response.output if output.type == "message"]

            # Should have exactly 1 MCP list tools message (at the beginning)
            assert len(mcp_list_tools) == 1, f"Expected exactly 1 mcp_list_tools, got {len(mcp_list_tools)}"
            assert mcp_list_tools[0].server_label == "localmcp"
            assert len(mcp_list_tools[0].tools) == 5  # Updated for dependency tools
            expected_tool_names = {
                "get_user_id",
                "get_user_permissions",
                "check_file_access",
                "get_experiment_id",
                "get_experiment_results",
            }
            assert {t.name for t in mcp_list_tools[0].tools} == expected_tool_names

            # Should have at least 1 MCP call (the model should call at least one tool)
            assert len(mcp_calls) >= 1, f"Expected at least 1 mcp_call, got {len(mcp_calls)}"

            # All MCP calls should be completed (verifies our tool execution works)
            for mcp_call in mcp_calls:
                assert mcp_call.error is None, f"MCP call should not have errors, got: {mcp_call.error}"

            # Should have at least one final message response
            assert len(message_outputs) >= 1, f"Expected at least 1 message output, got {len(message_outputs)}"

            # Final message should be from assistant and completed
            final_message = message_outputs[-1]
            assert final_message.role == "assistant", (
                f"Final message should be from assistant, got {final_message.role}"
            )
            assert final_message.status == "completed", f"Final message should be completed, got {final_message.status}"
            assert len(final_message.content) > 0, "Final message should have content"

            # Check that the expected output appears in the response
            assert_text_contains(final_response.output_text, case.expected)


def test_max_tool_calls_with_function_tools(responses_client, text_model_id):
    """Test handling of max_tool_calls with function tools in responses."""

    max_tool_calls = 1
    tools = [
        {
            "type": "function",
            "name": "get_weather",
            "description": "Get weather information for a specified location",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "The city name (e.g., 'New York', 'London')",
                    },
                },
            },
        },
        {
            "type": "function",
            "name": "get_time",
            "description": "Get current time for a specified location",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "The city name (e.g., 'New York', 'London')",
                    },
                },
            },
        },
    ]

    response = responses_client.responses.create(
        model=text_model_id,
        input="Can you tell me the weather in Paris and the current time?",
        tools=tools,
        stream=False,
        max_tool_calls=max_tool_calls,
    )

    # Verify we got two function calls and that the max_tool_calls does not affect function tools
    assert len(response.output) == 2
    assert response.output[0].type == "function_call"
    assert response.output[0].name == "get_weather"
    assert response.output[0].status == "completed"
    assert response.output[1].type == "function_call"
    assert response.output[1].name == "get_time"
    assert response.output[1].status == "completed"

    # Verify we have a valid max_tool_calls field
    assert response.max_tool_calls == max_tool_calls


def test_max_tool_calls_invalid(responses_client, text_model_id):
    """Test handling of invalid max_tool_calls in responses."""

    input = "Search for today's top technology news."
    invalid_max_tool_calls = 0
    tools = [
        {"type": "web_search"},
    ]

    # Create a response with an invalid max_tool_calls value i.e. 0
    # Handle ValueError from LLS and BadRequestError from OpenAI client
    with pytest.raises((ValueError, ogx_client.BadRequestError, openai.BadRequestError)) as excinfo:
        responses_client.responses.create(
            model=text_model_id,
            input=input,
            tools=tools,
            stream=False,
            max_tool_calls=invalid_max_tool_calls,
        )

    error_message = str(excinfo.value)
    # Pydantic validation error (custom validation was removed in PR #4780)
    assert "Input should be greater than or equal to 1" in error_message, (
        f"Expected Pydantic validation error about max_tool_calls >= 1, got: {error_message}"
    )


def test_max_tool_calls_with_mcp_tools(responses_client, client_with_models, text_model_id):
    """Test handling of max_tool_calls with mcp tools in responses."""
    skip_if_provider_is_vertexai(
        client_with_models, text_model_id, "MCP tool calling behavior differs from expected output structure"
    )
    with make_mcp_server(port=CONNECTOR_MCP_PORT, tools=dependency_tools()) as _mcp_server_info:
        input = "Get the experiment ID for 'boiling_point' and get the user ID for 'charlie'"
        max_tool_calls = [1, 5]
        tools = [
            {"type": "mcp", "server_label": "localmcp", "connector_id": "test-mcp-connector"},
        ]

        # First create a response that triggers mcp tools without max_tool_calls
        response = responses_client.responses.create(
            model=text_model_id,
            input=input,
            tools=tools,
            stream=False,
        )

        # Verify we got two mcp tool calls followed by a message
        assert len(response.output) == 4
        mcp_list_tools = [output for output in response.output if output.type == "mcp_list_tools"]
        mcp_calls = [output for output in response.output if output.type == "mcp_call"]
        message_outputs = [output for output in response.output if output.type == "message"]
        assert len(mcp_list_tools) == 1
        assert len(mcp_calls) == 2, f"Expected two mcp calls, got {len(mcp_calls)}"
        assert len(message_outputs) == 1, f"Expected one message output, got {len(message_outputs)}"

        # Next create a response that triggers mcp tools with max_tool_calls set to 1
        response_2 = responses_client.responses.create(
            model=text_model_id,
            input=input,
            tools=tools,
            stream=False,
            max_tool_calls=max_tool_calls[0],
        )

        # Verify we got one mcp tool call followed by a message
        assert len(response_2.output) == 3
        mcp_list_tools = [output for output in response_2.output if output.type == "mcp_list_tools"]
        mcp_calls = [output for output in response_2.output if output.type == "mcp_call"]
        message_outputs = [output for output in response_2.output if output.type == "message"]
        assert len(mcp_list_tools) == 1
        assert len(mcp_calls) == 1, f"Expected one mcp call, got {len(mcp_calls)}"
        assert len(message_outputs) == 1, f"Expected one message output, got {len(message_outputs)}"

        # Verify we have a valid max_tool_calls field
        assert response_2.max_tool_calls == max_tool_calls[0]

        # Finally create a response that triggers mcp tools with max_tool_calls set to 5
        response_3 = responses_client.responses.create(
            model=text_model_id,
            input=input,
            tools=tools,
            stream=False,
            max_tool_calls=max_tool_calls[1],
        )

        # Verify we got two mcp tool calls followed by a message
        assert len(response_3.output) == 4
        mcp_list_tools = [output for output in response_3.output if output.type == "mcp_list_tools"]
        mcp_calls = [output for output in response_3.output if output.type == "mcp_call"]
        message_outputs = [output for output in response_3.output if output.type == "message"]
        assert len(mcp_list_tools) == 1
        assert len(mcp_calls) == 2, f"Expected two mcp calls, got {len(mcp_calls)}"
        assert len(message_outputs) == 1, f"Expected one message output, got {len(message_outputs)}"

        # Verify we have a valid max_tool_calls field
        assert response_3.max_tool_calls == max_tool_calls[1]


def test_parallel_tool_calls_with_function_tools(responses_client, client_with_models, text_model_id):
    """Test handling of parallel_tool_calls with function tools in responses."""
    skip_if_provider_is_vertexai(client_with_models, text_model_id, "does not respect parallel_tool_calls=False")
    tools = [
        {
            "type": "function",
            "name": "get_weather",
            "description": "Get weather information for a specified location",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "The city name (e.g., 'New York', 'London')",
                    },
                },
            },
        },
        {
            "type": "function",
            "name": "get_time",
            "description": "Get current time for a specified location",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "The city name (e.g., 'New York', 'London')",
                    },
                },
            },
        },
    ]

    # First create a response that triggers function tools with parallel_tool_calls enabled
    response = responses_client.responses.create(
        model=text_model_id,
        input="Can you tell me the weather in Paris and the current time?",
        tools=tools,
        stream=False,
        parallel_tool_calls=True,
    )

    # Verify we got two function calls
    assert len(response.output) == 2
    assert response.output[0].type == "function_call"
    assert response.output[0].name == "get_weather"
    assert response.output[0].status == "completed"
    assert response.output[1].type == "function_call"
    assert response.output[1].name == "get_time"
    assert response.output[1].status == "completed"

    # Verify we have a valid parallel_tool_calls field
    assert response.parallel_tool_calls

    # Next create a response that triggers function tools with parallel_tool_calls disabled
    response2 = responses_client.responses.create(
        model=text_model_id,
        input="Can you tell me the weather in Paris and the current time?",
        tools=tools,
        stream=False,
        parallel_tool_calls=False,
    )

    # Verify we got one function call i.e. get_weather
    assert len(response2.output) == 1
    assert response2.output[0].type == "function_call"
    assert response2.output[0].name == "get_weather"
    assert response2.output[0].status == "completed"

    # Verify we have a valid parallel_tool_calls field
    assert not response2.parallel_tool_calls


def test_parallel_tool_calls_with_mcp_tools(responses_client, client_with_models, text_model_id):
    """Test handling of parallel_tool_calls with mcp tools in responses."""
    skip_if_provider_is_vertexai(client_with_models, text_model_id, "does not respect parallel_tool_calls=False")
    with make_mcp_server(port=CONNECTOR_MCP_PORT, tools=dependency_tools()) as _mcp_server_info:
        input = "Get the experiment ID for 'boiling_point' and get the user ID for 'charlie'"
        tools = [
            {"type": "mcp", "server_label": "localmcp", "connector_id": "test-mcp-connector"},
        ]

        # First create a response that triggers mcp tools with parallel_tool_calls enabled
        response = responses_client.responses.create(
            model=text_model_id,
            input=input,
            tools=tools,
            stream=False,
            parallel_tool_calls=True,
        )

        # Verify we got two mcp tool calls followed by a message
        assert len(response.output) == 4
        mcp_list_tools = [output for output in response.output if output.type == "mcp_list_tools"]
        mcp_calls = [output for output in response.output if output.type == "mcp_call"]
        message_outputs = [output for output in response.output if output.type == "message"]
        assert len(mcp_list_tools) == 1
        assert len(mcp_calls) == 2, f"Expected two mcp calls, got {len(mcp_calls)}"
        assert len(message_outputs) == 1, f"Expected one message output, got {len(message_outputs)}"

        # Verify we have a valid parallel_tool_calls field
        assert response.parallel_tool_calls

        # Next create a response that triggers mcp tools with parallel_tool_calls disabled
        response2 = responses_client.responses.create(
            model=text_model_id,
            input=input,
            tools=tools,
            stream=False,
            parallel_tool_calls=False,
        )

        # Verify we got two mcp tool calls followed by a message
        assert len(response2.output) == 4
        mcp_list_tools = [output for output in response2.output if output.type == "mcp_list_tools"]
        mcp_calls = [output for output in response2.output if output.type == "mcp_call"]
        message_outputs = [output for output in response2.output if output.type == "message"]
        assert len(mcp_list_tools) == 1
        assert len(mcp_calls) == 2, f"Expected two mcp calls, got {len(mcp_calls)}"
        assert len(message_outputs) == 1, f"Expected one message output, got {len(message_outputs)}"

        # Verify we have a valid parallel_tool_calls field
        assert not response2.parallel_tool_calls
