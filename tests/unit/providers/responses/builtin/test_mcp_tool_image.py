# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""MCP tool image results, with the MCP SDK mocked at its client boundary.

The streamable-HTTP transport and session are fakes, but the session returns
real ``mcp.types`` results (an ``ImageContent`` with a ``mime_type``, the shape
Playwright MCP's screenshot tool returns by default), so ``_parse_mcp_result``,
the tool message construction, and the ``mcp_call`` output item all run unmodified.
Only the inference API is scripted.
"""

from contextlib import asynccontextmanager
from unittest.mock import patch

from mcp import types as mcp_types
from openai.types.chat.chat_completion_chunk import (
    ChatCompletionChunk,
    Choice,
    ChoiceDelta,
    ChoiceDeltaToolCall,
    ChoiceDeltaToolCallFunction,
)

from ogx_api.openai_responses import OpenAIResponseInputToolMCP
from ogx_api.responses.models import CreateResponseRequest
from tests.unit.providers.responses.builtin.test_openai_responses_helpers import fake_stream

# A real 1x1 transparent PNG, base64.
PNG_1X1 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
DATA_URL = f"data:image/png;base64,{PNG_1X1}"

# A public IP so ogx's MCP SSRF guard accepts the endpoint; no connection is
# ever made because the SDK transport is mocked.
MCP_URL = "http://8.8.8.8/mcp"


class FakeMCPClientSession:
    """Stand-in for ``mcp.ClientSession``: no transport, real SDK result types."""

    def __init__(self, read_stream=None, write_stream=None):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def initialize(self):
        return None

    async def list_tools(self):
        return mcp_types.ListToolsResult(
            tools=[
                mcp_types.Tool(name="take_screenshot", description="screenshot", input_schema={}),
                mcp_types.Tool(name="read_page", description="read", input_schema={}),
            ]
        )

    async def call_tool(self, name, args):
        if name == "take_screenshot":
            return mcp_types.CallToolResult(
                content=[
                    mcp_types.TextContent(type="text", text=f"Screenshot of {args.get('url', '')}"),
                    mcp_types.ImageContent(type="image", data=PNG_1X1, mime_type="image/png"),
                ]
            )
        return mcp_types.CallToolResult(content=[mcp_types.TextContent(type="text", text="page text")])


@asynccontextmanager
async def fake_streamable_http_client(url, **kwargs):
    yield (None, None)


async def test_mcp_image_result_reaches_mcp_call_output(openai_responses_impl, mock_inference_api):
    """An MCP tool returning an image must not fail the response, and the image's
    data URL (payload + MIME type) must reach the mcp_call output item and the
    tool message of the follow-up inference call."""
    model = "meta-llama/Llama-3.1-8B-Instruct"

    def _tool_call(index: int, call_id: str, name: str) -> ChoiceDeltaToolCall:
        return ChoiceDeltaToolCall(
            index=index,
            id=call_id,
            function=ChoiceDeltaToolCallFunction(name=name, arguments='{"url": "https://example.com"}'),
            type="function",
        )

    async def first_stream():
        yield ChatCompletionChunk(
            id="123",
            choices=[
                Choice(
                    index=0,
                    delta=ChoiceDelta(tool_calls=[_tool_call(0, "call_1", "take_screenshot")]),
                    finish_reason="tool_calls",
                )
            ],
            created=1,
            model=model,
            object="chat.completion.chunk",
        )

    mock_inference_api.openai_chat_completion.side_effect = [first_stream(), fake_stream()]

    with (
        patch("ogx.providers.utils.tools.mcp.streamable_http_client", fake_streamable_http_client),
        patch("ogx.providers.utils.tools.mcp.ClientSession", FakeMCPClientSession),
    ):
        result = await openai_responses_impl.create_openai_response(
            CreateResponseRequest(
                input="Look at the page",
                model=model,
                store=False,
                tools=[
                    OpenAIResponseInputToolMCP(server_label="browser", server_url=MCP_URL, require_approval="never")
                ],
            )
        )

    assert result.status == "completed"

    # The mcp_call output item carries the highest-priority content item: the
    # image, as a data URL with the MIME type the server reported.
    mcp_calls = [item for item in result.output if getattr(item, "type", None) == "mcp_call"]
    assert len(mcp_calls) == 1
    assert mcp_calls[0].name == "take_screenshot"
    assert mcp_calls[0].error is None
    assert mcp_calls[0].output == DATA_URL

    # The tool message of the follow-up inference call carries it too.
    second_messages = mock_inference_api.openai_chat_completion.call_args_list[1].args[0].messages
    assert [m.role for m in second_messages] == ["user", "assistant", "tool"]
    assert [part.text for part in second_messages[2].content] == [
        "Screenshot of https://example.com",
        DATA_URL,
    ]
