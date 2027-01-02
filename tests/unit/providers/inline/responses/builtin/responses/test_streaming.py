# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, MagicMock

import pytest

from ogx.providers.inline.responses.builtin.responses.streaming import (
    StreamingResponseOrchestrator,
    _ContextLengthRetryError,
    convert_input_tool_to_chat_tool,
    convert_tooldef_to_chat_tool,
)
from ogx.providers.inline.responses.builtin.responses.types import ChatCompletionContext, ToolContext
from ogx.providers.inline.responses.builtin.responses.utils import (
    build_summary_prompt,
    should_summarize_reasoning,
    summarize_reasoning,
)
from ogx_api import ToolDef
from ogx_api.inference.models import (
    OpenAIAssistantMessageParam,
    OpenAIChatCompletion,
    OpenAIChatCompletionResponseMessage,
    OpenAIChatCompletionToolCall,
    OpenAIChatCompletionToolCallFunction,
    OpenAIChatCompletionUsage,
    OpenAIChatCompletionUsageCompletionTokensDetails,
    OpenAIChatCompletionUsagePromptTokensDetails,
    OpenAIChoice,
    OpenAIResponseFormatText,
    OpenAISystemMessageParam,
    OpenAIUserMessageParam,
)
from ogx_api.openai_responses import (
    OpenAIResponseInputToolFunction,
    OpenAIResponseInputToolMCP,
    OpenAIResponseReasoning,
    OpenAIResponseText,
)


@pytest.fixture
def mock_moderation_endpoint():
    return "http://localhost:8080/v1/moderations"


@pytest.fixture
def mock_inference_api():
    inference_api = AsyncMock()
    return inference_api


@pytest.fixture
def mock_context():
    context = AsyncMock(spec=ChatCompletionContext)
    # Add required attributes that StreamingResponseOrchestrator expects
    context.tool_context = AsyncMock()
    context.tool_context.previous_tools = {}
    context.messages = []
    context.tool_choice = None
    context.available_tools = MagicMock(return_value=[])
    return context


def test_convert_tooldef_to_chat_tool_preserves_items_field():
    """Test that array parameters preserve the items field during conversion.

    This test ensures that when converting ToolDef with array-type parameters
    to OpenAI ChatCompletionToolParam format, the 'items' field is preserved.
    Without this fix, array parameters would be missing schema information about their items.
    """
    tool_def = ToolDef(
        name="test_tool",
        description="A test tool with array parameter",
        input_schema={
            "type": "object",
            "properties": {"tags": {"type": "array", "description": "List of tags", "items": {"type": "string"}}},
            "required": ["tags"],
        },
    )

    result = convert_tooldef_to_chat_tool(tool_def)

    assert result["type"] == "function"
    assert result["function"]["name"] == "test_tool"

    tags_param = result["function"]["parameters"]["properties"]["tags"]
    assert tags_param["type"] == "array"
    assert "items" in tags_param, "items field should be preserved for array parameters"
    assert tags_param["items"] == {"type": "string"}


def test_function_tool_conversion_excludes_type_field():
    """Regression test for https://github.com/ogx-ai/ogx/issues/5678.

    input_tool.model_dump() leaks OpenAIResponseInputToolFunction.type ("function")
    into the inner function dict of ChatCompletionToolParam, which is invalid per
    the Chat Completions spec and causes Gemini to reject the request with 400.
    """
    input_tool = OpenAIResponseInputToolFunction(
        name="search",
        description="Search the web",
        parameters={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
        strict=None,
    )

    # Demonstrate the bug: model_dump leaks 'type' into the function dict
    assert "type" in input_tool.model_dump(exclude_none=True)

    # The fix: convert_input_tool_to_chat_tool must not include 'type' in function
    result = convert_input_tool_to_chat_tool(input_tool)

    assert result["type"] == "function"
    assert "type" not in result["function"]
    assert result["function"]["name"] == "search"
    assert result["function"]["description"] == "Search the web"
    assert result["function"]["parameters"] == {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
    }
    assert "strict" not in result["function"]


# ---------------------------------------------------------------------------
# _separate_tool_calls regression tests
# See: https://github.com/ogx-ai/ogx/issues/5301
# ---------------------------------------------------------------------------


def _make_mcp_server(**kwargs) -> OpenAIResponseInputToolMCP:
    defaults = {"server_label": "test-server", "server_url": "http://localhost:9999/mcp"}
    defaults.update(kwargs)
    return OpenAIResponseInputToolMCP(**defaults)


def _make_tool_call(call_id: str, name: str, arguments: str = "{}") -> OpenAIChatCompletionToolCall:
    return OpenAIChatCompletionToolCall(
        id=call_id,
        function=OpenAIChatCompletionToolCallFunction(name=name, arguments=arguments),
    )


def _build_orchestrator(mcp_tool_to_server: dict[str, OpenAIResponseInputToolMCP]) -> StreamingResponseOrchestrator:
    mock_ctx = MagicMock(spec=ChatCompletionContext)
    mock_ctx.tool_context = MagicMock(spec=ToolContext)
    mock_ctx.tool_context.previous_tools = mcp_tool_to_server
    mock_ctx.model = "test-model"
    mock_ctx.messages = []
    mock_ctx.temperature = None
    mock_ctx.top_p = None
    mock_ctx.frequency_penalty = None
    mock_ctx.response_format = MagicMock()
    mock_ctx.tool_choice = None
    mock_ctx.response_tools = [
        MagicMock(type="mcp", name="get_weather"),
        MagicMock(type="mcp", name="get_time"),
        MagicMock(type="mcp", name="get_news"),
    ]
    mock_ctx.approval_response = MagicMock(return_value=None)

    return StreamingResponseOrchestrator(
        inference_api=AsyncMock(),
        ctx=mock_ctx,
        response_id="resp_test",
        created_at=0,
        text=MagicMock(),
        max_infer_iters=1,
        tool_executor=MagicMock(),
        instructions=None,
        moderation_endpoint=None,
    )


def _make_response(tool_calls: list[OpenAIChatCompletionToolCall]):
    """Build a mock chat completion response with a single choice containing the given tool calls."""
    return MagicMock(
        choices=[
            OpenAIChoice(
                index=0,
                finish_reason="tool_calls",
                message=OpenAIChatCompletionResponseMessage(
                    role="assistant",
                    content=None,
                    tool_calls=tool_calls,
                ),
            )
        ]
    )


class TestAllDeferredOrDenied:
    """When all tool calls are deferred/denied, the assistant message should be fully popped."""

    def test_single_approval_pops_assistant_message(self):
        mcp_server = _make_mcp_server(require_approval="always")
        tool_map = {"get_weather": mcp_server}
        orch = _build_orchestrator(tool_map)

        tool_calls = [_make_tool_call("call_1", "get_weather")]
        response = _make_response(tool_calls)
        messages = ["system_msg", "user_msg"]

        _, _, approvals, result_messages, _ = orch._separate_tool_calls(response, messages)

        assert len(approvals) == 1
        assert len(result_messages) == 2
        assert result_messages == ["system_msg", "user_msg"]

    def test_multiple_approvals_pops_once_not_per_tool_call(self):
        mcp_server = _make_mcp_server(require_approval="always")
        tool_map = {"get_weather": mcp_server, "get_time": mcp_server, "get_news": mcp_server}
        orch = _build_orchestrator(tool_map)

        tool_calls = [
            _make_tool_call("call_1", "get_weather"),
            _make_tool_call("call_2", "get_time"),
            _make_tool_call("call_3", "get_news"),
        ]
        response = _make_response(tool_calls)
        messages = ["system_msg", "user_msg"]

        _, _, approvals, result_messages, _ = orch._separate_tool_calls(response, messages)

        assert len(approvals) == 3
        assert len(result_messages) == 2, (
            f"Expected 2 messages (original preserved), got {len(result_messages)}. "
            "The pop() bug is removing more than the assistant message."
        )
        assert result_messages == ["system_msg", "user_msg"]

    def test_two_approvals_does_not_eat_user_message(self):
        mcp_server = _make_mcp_server(require_approval="always")
        tool_map = {"get_weather": mcp_server, "get_time": mcp_server}
        orch = _build_orchestrator(tool_map)

        tool_calls = [
            _make_tool_call("call_1", "get_weather"),
            _make_tool_call("call_2", "get_time"),
        ]
        response = _make_response(tool_calls)
        messages = ["system_msg", "user_msg"]

        _, _, approvals, result_messages, _ = orch._separate_tool_calls(response, messages)

        assert len(approvals) == 2
        assert "user_msg" in result_messages
        assert "system_msg" in result_messages

    def test_all_denied_pops_assistant_message(self):
        mcp_server = _make_mcp_server(require_approval="always")
        tool_map = {"get_weather": mcp_server, "get_time": mcp_server}
        orch = _build_orchestrator(tool_map)

        denial = MagicMock()
        denial.approve = False
        orch.ctx.approval_response = MagicMock(return_value=denial)

        tool_calls = [
            _make_tool_call("call_1", "get_weather"),
            _make_tool_call("call_2", "get_time"),
        ]
        response = _make_response(tool_calls)
        messages = ["system_msg", "user_msg"]

        _, _, approvals, result_messages, _ = orch._separate_tool_calls(response, messages)

        assert len(approvals) == 0
        assert len(result_messages) == 2
        assert result_messages == ["system_msg", "user_msg"]


class TestMixedApproval:
    """When some tool calls are executed and some deferred/denied, the assistant
    message should be replaced with one containing only the executed tool calls."""

    def test_mix_replaces_assistant_message_with_executed_only(self):
        mcp_server = _make_mcp_server(require_approval="always")
        tool_map = {"get_weather": mcp_server, "get_time": mcp_server}
        orch = _build_orchestrator(tool_map)

        approval = MagicMock()
        approval.approve = True

        def side_effect(name, args):
            if name == "get_weather":
                return approval
            return None

        orch.ctx.approval_response = MagicMock(side_effect=side_effect)

        tc_weather = _make_tool_call("call_1", "get_weather")
        tc_time = _make_tool_call("call_2", "get_time")
        response = _make_response([tc_weather, tc_time])
        messages = ["system_msg", "user_msg"]

        _, non_function, approvals, result_messages, _ = orch._separate_tool_calls(response, messages)

        assert len(non_function) == 1
        assert non_function[0].id == "call_1"
        assert len(approvals) == 1
        assert approvals[0].id == "call_2"

        assert len(result_messages) == 3
        assert result_messages[0] == "system_msg"
        assert result_messages[1] == "user_msg"

        replaced_msg = result_messages[2]
        assert isinstance(replaced_msg, OpenAIAssistantMessageParam)
        assert len(replaced_msg.tool_calls) == 1
        assert replaced_msg.tool_calls[0].id == "call_1"

    def test_mix_with_two_executed_one_deferred(self):
        always_server = _make_mcp_server(require_approval="always")
        never_server = _make_mcp_server(require_approval="never")
        tool_map = {"get_weather": never_server, "get_time": never_server, "get_news": always_server}
        orch = _build_orchestrator(tool_map)

        tc_weather = _make_tool_call("call_1", "get_weather")
        tc_time = _make_tool_call("call_2", "get_time")
        tc_news = _make_tool_call("call_3", "get_news")
        response = _make_response([tc_weather, tc_time, tc_news])
        messages = ["system_msg", "user_msg"]

        _, non_function, approvals, result_messages, _ = orch._separate_tool_calls(response, messages)

        assert len(non_function) == 2
        assert len(approvals) == 1
        assert approvals[0].id == "call_3"

        replaced_msg = result_messages[2]
        assert isinstance(replaced_msg, OpenAIAssistantMessageParam)
        assert len(replaced_msg.tool_calls) == 2
        tool_call_ids = {tc.id for tc in replaced_msg.tool_calls}
        assert tool_call_ids == {"call_1", "call_2"}

    def test_mix_denied_and_executed_replaces_correctly(self):
        mcp_server = _make_mcp_server(require_approval="always")
        tool_map = {"get_weather": mcp_server, "get_time": mcp_server}
        orch = _build_orchestrator(tool_map)

        approval = MagicMock()
        approval.approve = True
        denial = MagicMock()
        denial.approve = False

        def side_effect(name, args):
            if name == "get_weather":
                return approval
            return denial

        orch.ctx.approval_response = MagicMock(side_effect=side_effect)

        tc_weather = _make_tool_call("call_1", "get_weather")
        tc_time = _make_tool_call("call_2", "get_time")
        response = _make_response([tc_weather, tc_time])
        messages = ["system_msg", "user_msg"]

        _, non_function, approvals, result_messages, _ = orch._separate_tool_calls(response, messages)

        assert len(non_function) == 1
        assert len(approvals) == 0

        replaced_msg = result_messages[2]
        assert isinstance(replaced_msg, OpenAIAssistantMessageParam)
        assert len(replaced_msg.tool_calls) == 1
        assert replaced_msg.tool_calls[0].id == "call_1"

    def test_original_messages_always_preserved(self):
        mcp_server = _make_mcp_server(require_approval="always")
        tool_map = {"get_weather": mcp_server, "get_time": mcp_server, "get_news": mcp_server}
        orch = _build_orchestrator(tool_map)

        approval = MagicMock()
        approval.approve = True

        def side_effect(name, args):
            if name == "get_weather":
                return approval
            return None

        orch.ctx.approval_response = MagicMock(side_effect=side_effect)

        tool_calls = [
            _make_tool_call("call_1", "get_weather"),
            _make_tool_call("call_2", "get_time"),
            _make_tool_call("call_3", "get_news"),
        ]
        response = _make_response(tool_calls)
        messages = ["system_msg", "user_msg"]

        _, _, _, result_messages, _ = orch._separate_tool_calls(response, messages)

        assert result_messages[0] == "system_msg"
        assert result_messages[1] == "user_msg"


class TestAllExecuted:
    """When all tool calls are executed, the assistant message should remain untouched."""

    def test_no_approvals_needed_keeps_full_assistant_message(self):
        mcp_server = _make_mcp_server(require_approval="never")
        tool_map = {"get_weather": mcp_server, "get_time": mcp_server}
        orch = _build_orchestrator(tool_map)

        tool_calls = [
            _make_tool_call("call_1", "get_weather"),
            _make_tool_call("call_2", "get_time"),
        ]
        response = _make_response(tool_calls)
        messages = ["system_msg", "user_msg"]

        _, non_function, approvals, result_messages, _ = orch._separate_tool_calls(response, messages)

        assert len(non_function) == 2
        assert len(approvals) == 0
        assert len(result_messages) == 3

        assistant_msg = result_messages[2]
        assert isinstance(assistant_msg, OpenAIAssistantMessageParam)
        assert len(assistant_msg.tool_calls) == 2

    def test_all_pre_approved_keeps_full_assistant_message(self):
        mcp_server = _make_mcp_server(require_approval="always")
        tool_map = {"get_weather": mcp_server, "get_time": mcp_server}
        orch = _build_orchestrator(tool_map)

        approval = MagicMock()
        approval.approve = True
        orch.ctx.approval_response = MagicMock(return_value=approval)

        tool_calls = [
            _make_tool_call("call_1", "get_weather"),
            _make_tool_call("call_2", "get_time"),
        ]
        response = _make_response(tool_calls)
        messages = ["system_msg", "user_msg"]

        _, non_function, approvals, result_messages, _ = orch._separate_tool_calls(response, messages)

        assert len(non_function) == 2
        assert len(approvals) == 0
        assert len(result_messages) == 3

        assistant_msg = result_messages[2]
        assert isinstance(assistant_msg, OpenAIAssistantMessageParam)
        assert len(assistant_msg.tool_calls) == 2


# ---------------------------------------------------------------------------
# Reasoning summary tests
# ---------------------------------------------------------------------------


class TestShouldSummarizeReasoning:
    def test_returns_false_when_reasoning_is_none(self):
        assert should_summarize_reasoning(None) is False

    def test_returns_true_for_concise(self):
        reasoning = OpenAIResponseReasoning(summary="concise")
        assert should_summarize_reasoning(reasoning) is True

    def test_returns_true_for_detailed(self):
        reasoning = OpenAIResponseReasoning(summary="detailed")
        assert should_summarize_reasoning(reasoning) is True

    def test_returns_true_for_auto(self):
        reasoning = OpenAIResponseReasoning(summary="auto")
        assert should_summarize_reasoning(reasoning) is True


class TestBuildSummaryPrompt:
    def test_concise_prompt_asks_for_short_summary(self):
        prompt = build_summary_prompt("Some reasoning text", "concise")
        assert "one or two sentences" in prompt
        assert "Some reasoning text" in prompt

    def test_detailed_prompt_preserves_logical_steps(self):
        prompt = build_summary_prompt("Some reasoning text", "detailed")
        assert "Preserve the key logical steps" in prompt
        assert "Some reasoning text" in prompt

    def test_auto_falls_through_to_concise(self):
        prompt_auto = build_summary_prompt("text", "auto")
        prompt_concise = build_summary_prompt("text", "concise")
        assert prompt_auto == prompt_concise


class _ValueRejectionError(Exception):
    """Mock of a provider 4xx rejecting a request parameter value."""

    def __init__(self, message: str, status: int | None = 400):
        super().__init__(message)
        self.status_code = status


def _effort_rejection(value: str) -> _ValueRejectionError:
    return _ValueRejectionError(f"Error code: 400 - Invalid value for 'reasoning_effort': {value}.")


def _make_completion(content: str, usage: OpenAIChatCompletionUsage | None = None) -> OpenAIChatCompletion:
    """Build a mock non-streaming chat completion response."""
    return OpenAIChatCompletion(
        id="comp_1",
        choices=[
            OpenAIChoice(
                index=0,
                finish_reason="stop",
                message=OpenAIChatCompletionResponseMessage(content=content),
            )
        ],
        created=0,
        model="test-model",
        object="chat.completion",
        usage=usage,
    )


class TestSummarizeReasoning:
    async def test_returns_summary_text(self):
        mock_inference = AsyncMock()
        mock_inference.openai_chat_completion.return_value = _make_completion("The answer is 4.")

        result = await summarize_reasoning(
            inference_api=mock_inference,
            model="test-model",
            reasoning_text="Simple math.",
            summary_mode="concise",
        )

        assert result == "The answer is 4."

    async def test_returns_none_for_empty_content(self):
        mock_inference = AsyncMock()
        mock_inference.openai_chat_completion.return_value = _make_completion("")

        result = await summarize_reasoning(
            inference_api=mock_inference,
            model="test-model",
            reasoning_text="reasoning",
            summary_mode="concise",
        )

        assert result is None

    async def test_first_attempt_sends_reasoning_effort_none(self):
        """The summarizer call must prefer no thinking over the model's default."""
        mock_inference = AsyncMock()
        mock_inference.openai_chat_completion.return_value = _make_completion("summary")

        await summarize_reasoning(
            inference_api=mock_inference,
            model="test-model",
            reasoning_text="reasoning",
            summary_mode="concise",
        )

        mock_inference.openai_chat_completion.assert_awaited_once()
        sent = mock_inference.openai_chat_completion.call_args.args[0]
        assert sent.reasoning_effort == "none"

    async def test_steps_down_to_minimal_when_none_rejected(self):
        mock_inference = AsyncMock()
        mock_inference.openai_chat_completion.side_effect = [
            _effort_rejection("none"),
            _make_completion("summary"),
        ]

        result = await summarize_reasoning(
            inference_api=mock_inference,
            model="test-model",
            reasoning_text="reasoning",
            summary_mode="concise",
        )

        assert result == "summary"
        sent = [c.args[0].reasoning_effort for c in mock_inference.openai_chat_completion.call_args_list]
        assert sent == ["none", "minimal"]

    async def test_steps_down_through_minimal_and_low_to_default(self):
        mock_inference = AsyncMock()
        mock_inference.openai_chat_completion.side_effect = [
            _effort_rejection("none"),
            _effort_rejection("minimal"),
            _effort_rejection("low"),
            _make_completion("summary"),
        ]

        result = await summarize_reasoning(
            inference_api=mock_inference,
            model="test-model",
            reasoning_text="reasoning",
            summary_mode="concise",
        )

        assert result == "summary"
        sent = [c.args[0].reasoning_effort for c in mock_inference.openai_chat_completion.call_args_list]
        assert sent == ["none", "minimal", "low", None]

    async def test_non_rejection_error_propagates_without_retry(self):
        mock_inference = AsyncMock()
        mock_inference.openai_chat_completion.side_effect = RuntimeError("connection reset")

        with pytest.raises(RuntimeError, match="connection reset"):
            await summarize_reasoning(
                inference_api=mock_inference,
                model="test-model",
                reasoning_text="reasoning",
                summary_mode="concise",
            )

        mock_inference.openai_chat_completion.assert_awaited_once()

    async def test_rejection_not_naming_the_parameter_propagates(self):
        mock_inference = AsyncMock()
        mock_inference.openai_chat_completion.side_effect = _ValueRejectionError(
            "Error code: 400 - unknown parameter 'max_tokens' rejected"
        )

        with pytest.raises(_ValueRejectionError):
            await summarize_reasoning(
                inference_api=mock_inference,
                model="test-model",
                reasoning_text="reasoning",
                summary_mode="concise",
            )

        mock_inference.openai_chat_completion.assert_awaited_once()

    async def test_rejection_on_final_attempt_propagates(self):
        """The final ladder rung sends no reasoning_effort, so a rejection-like
        error there is a real failure, not a value to step down from."""
        mock_inference = AsyncMock()
        mock_inference.openai_chat_completion.side_effect = [
            _effort_rejection("none"),
            _effort_rejection("minimal"),
            _effort_rejection("low"),
            _ValueRejectionError("Error code: 400 - reasoning_effort not accepted"),
        ]

        with pytest.raises(_ValueRejectionError):
            await summarize_reasoning(
                inference_api=mock_inference,
                model="test-model",
                reasoning_text="reasoning",
                summary_mode="concise",
            )

        assert len(mock_inference.openai_chat_completion.call_args_list) == 4

    async def test_collects_usage(self):
        usage_data = OpenAIChatCompletionUsage(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
        )
        mock_inference = AsyncMock()
        mock_inference.openai_chat_completion.return_value = _make_completion("summary", usage=usage_data)

        summary_usage: list[OpenAIChatCompletionUsage] = []
        result = await summarize_reasoning(
            inference_api=mock_inference,
            model="test-model",
            reasoning_text="reasoning",
            summary_mode="concise",
            summary_usage=summary_usage,
        )

        assert result == "summary"
        assert len(summary_usage) == 1
        assert summary_usage[0].prompt_tokens == 10
        assert summary_usage[0].completion_tokens == 5

    async def test_preserves_multiline_content(self):
        full_content = "First paragraph.\n\nSecond paragraph."
        mock_inference = AsyncMock()
        mock_inference.openai_chat_completion.return_value = _make_completion(full_content)

        result = await summarize_reasoning(
            inference_api=mock_inference,
            model="test-model",
            reasoning_text="complex reasoning",
            summary_mode="detailed",
        )

        assert result == full_content

    async def test_inference_failure_raises(self):
        mock_inference = AsyncMock()
        mock_inference.openai_chat_completion.side_effect = RuntimeError("provider down")

        with pytest.raises(RuntimeError, match="provider down"):
            await summarize_reasoning(
                inference_api=mock_inference,
                model="test-model",
                reasoning_text="reasoning",
                summary_mode="concise",
            )

    async def test_unexpected_streaming_response_raises(self):
        mock_inference = AsyncMock()
        mock_inference.openai_chat_completion.return_value = MagicMock(spec=AsyncIterator)

        with pytest.raises(RuntimeError, match="Expected non-streaming response"):
            await summarize_reasoning(
                inference_api=mock_inference,
                model="test-model",
                reasoning_text="reasoning",
                summary_mode="concise",
            )

    async def test_uses_correct_summary_mode(self):
        mock_inference = AsyncMock()
        mock_inference.openai_chat_completion.return_value = _make_completion("summary")

        await summarize_reasoning(
            inference_api=mock_inference,
            model="test-model",
            reasoning_text="some reasoning",
            summary_mode="detailed",
        )

        call_args = mock_inference.openai_chat_completion.call_args[0][0]
        user_msg = call_args.messages[1].content
        assert "Preserve the key logical steps" in user_msg


# ---------------------------------------------------------------------------
# create_response context-length-retry-exhaustion regression tests
# See: https://github.com/ogx-ai/ogx/issues/6501
# ---------------------------------------------------------------------------


def _make_ctx(messages: list) -> ChatCompletionContext:
    return ChatCompletionContext(
        model="test-model",
        messages=messages,
        response_tools=None,
        temperature=None,
        top_p=None,
        response_format=OpenAIResponseFormatText(),
        tool_context=None,
        inputs="test input",
        tool_choice=None,
    )


def _make_response_orchestrator(ctx: ChatCompletionContext, max_infer_iters: int) -> StreamingResponseOrchestrator:
    return StreamingResponseOrchestrator(
        inference_api=AsyncMock(),
        ctx=ctx,
        response_id="resp_test",
        created_at=0,
        text=OpenAIResponseText(),
        max_infer_iters=max_infer_iters,
        tool_executor=MagicMock(),
        instructions=None,
    )


def _raising_inference_loop(exc: Exception):
    """Build a fake _run_inference_loop that always raises `exc` immediately."""

    async def fake_loop(messages, output_messages, chat_tool_choice, allowed_tool_names, ic):
        if False:  # pragma: no cover - makes this an async generator
            yield
        raise exc

    return fake_loop


class TestContextLengthRetryExhaustion:
    """When truncation="auto" exhausts every retry without succeeding, create_response
    must report status "failed", never the default "completed" (issue #6501)."""

    async def test_no_turns_left_to_drop_reports_failed_not_completed(self):
        # A single system message has no droppable turns (system/developer messages
        # are protected), so the very first context-length error should immediately
        # exhaust truncation.
        ctx = _make_ctx([OpenAISystemMessageParam(content="you are a helpful assistant")])
        orch = _make_response_orchestrator(ctx, max_infer_iters=3)
        orch._run_inference_loop = _raising_inference_loop(_ContextLengthRetryError())

        events = [event async for event in orch.create_response()]

        assert events[-1].type == "response.failed"
        assert events[-1].response.status == "failed"
        assert events[-1].response.error is not None
        assert events[-1].response.error.code == "context_length_exceeded"

    async def test_max_infer_iters_exhausted_reports_failed_not_completed(self):
        # Three droppable turns but only two retry attempts: every attempt still
        # finds a turn to drop, so the outer for-loop runs out of iterations
        # (falls into its `else` clause) without ever breaking out successfully.
        messages = [
            OpenAIUserMessageParam(content="turn one"),
            OpenAIUserMessageParam(content="turn two"),
            OpenAIUserMessageParam(content="turn three"),
        ]
        ctx = _make_ctx(messages)
        orch = _make_response_orchestrator(ctx, max_infer_iters=2)
        orch._run_inference_loop = _raising_inference_loop(_ContextLengthRetryError())

        events = [event async for event in orch.create_response()]

        assert events[-1].type == "response.failed"
        assert events[-1].response.status == "failed"

    async def test_newest_user_turn_is_never_dropped(self):
        # Dropping the only remaining turn would retry with just the system prompt and
        # answer a request whose input was discarded; truncation is exhausted instead.
        ctx = _make_ctx(
            [
                OpenAISystemMessageParam(content="you are a helpful assistant"),
                OpenAIUserMessageParam(content="first turn"),
                OpenAIUserMessageParam(content="current turn"),
            ]
        )
        orch = _make_response_orchestrator(ctx, max_infer_iters=5)

        calls: list[list] = []

        async def fake_loop(messages, output_messages, chat_tool_choice, allowed_tool_names, ic):
            calls.append([m.content for m in messages])
            if any(m.role == "user" for m in messages):
                raise _ContextLengthRetryError()
            ic.final_status = "completed"
            if False:  # pragma: no cover - makes this an async generator
                yield

        orch._run_inference_loop = fake_loop

        events = [event async for event in orch.create_response()]

        assert calls == [
            ["you are a helpful assistant", "first turn", "current turn"],
            ["you are a helpful assistant", "current turn"],
        ]
        assert events[-1].type == "response.failed"
        assert events[-1].response.error.code == "context_length_exceeded"

    async def test_retry_truncates_from_grown_messages_not_stale_outer_copy(self):
        # _run_inference_loop can grow the conversation internally (e.g. across a
        # tool-calling round) via a local reassignment that never propagates back to
        # create_response's own `messages` variable. The retry must truncate from
        # what _run_inference_loop actually sent (ic.messages), not create_response's
        # stale, smaller copy -- otherwise it either truncates the wrong turn or (as
        # in this case) drops everything when only the stale copy has droppable turns.
        stale_outer_messages = [OpenAIUserMessageParam(content="second turn")]
        grown_messages = [
            OpenAIUserMessageParam(content="first turn"),
            OpenAIUserMessageParam(content="second turn"),
        ]
        ctx = _make_ctx(stale_outer_messages)
        orch = _make_response_orchestrator(ctx, max_infer_iters=3)

        calls: list[list] = []

        async def fake_loop(messages, output_messages, chat_tool_choice, allowed_tool_names, ic):
            calls.append(list(messages))
            if len(calls) == 1:
                ic.messages = grown_messages
                raise _ContextLengthRetryError()
            ic.final_status = "completed"
            if False:  # pragma: no cover - makes this an async generator
                yield

        orch._run_inference_loop = fake_loop

        events = [event async for event in orch.create_response()]

        assert len(calls) == 2
        # Retry drops only the oldest of the two turns _run_inference_loop actually
        # saw, leaving "second turn" -- not the stale outer list truncated to nothing.
        assert len(calls[1]) == 1
        assert calls[1][0].content == "second turn"
        assert events[-1].type == "response.completed"


# ---------------------------------------------------------------------------
# _accumulate_usage regression tests
# See: https://github.com/ogx-ai/ogx/issues/6699
# ---------------------------------------------------------------------------


def _make_usage(
    prompt_tokens: int,
    completion_tokens: int,
    cached_tokens: int | None = None,
    reasoning_tokens: int | None = None,
) -> OpenAIChatCompletionUsage:
    return OpenAIChatCompletionUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        prompt_tokens_details=OpenAIChatCompletionUsagePromptTokensDetails(cached_tokens=cached_tokens)
        if cached_tokens is not None
        else None,
        completion_tokens_details=OpenAIChatCompletionUsageCompletionTokensDetails(reasoning_tokens=reasoning_tokens)
        if reasoning_tokens is not None
        else None,
    )


class TestAccumulateUsage:
    """cached_tokens and reasoning_tokens must sum across inference calls like the other
    usage counters, not get overwritten by the latest call's value."""

    def test_cached_and_reasoning_tokens_sum_across_calls(self):
        orch = _build_orchestrator({})

        orch._accumulate_usage(_make_usage(100, 20, cached_tokens=80, reasoning_tokens=10))
        orch._accumulate_usage(_make_usage(150, 30, cached_tokens=120, reasoning_tokens=15))

        usage = orch.accumulated_usage
        assert usage.input_tokens == 250
        assert usage.output_tokens == 50
        assert usage.input_tokens_details.cached_tokens == 200
        assert usage.output_tokens_details.reasoning_tokens == 25

    def test_a_call_with_no_details_contributes_zero_not_a_reset(self):
        orch = _build_orchestrator({})

        orch._accumulate_usage(_make_usage(100, 20, cached_tokens=80, reasoning_tokens=10))
        orch._accumulate_usage(_make_usage(50, 10))  # no prompt/completion_tokens_details at all

        usage = orch.accumulated_usage
        assert usage.input_tokens_details.cached_tokens == 80
        assert usage.output_tokens_details.reasoning_tokens == 10

    def test_first_call_with_no_details_starts_at_zero(self):
        orch = _build_orchestrator({})

        orch._accumulate_usage(_make_usage(50, 10))
        orch._accumulate_usage(_make_usage(100, 20, cached_tokens=80, reasoning_tokens=10))

        usage = orch.accumulated_usage
        assert usage.input_tokens_details.cached_tokens == 80
        assert usage.output_tokens_details.reasoning_tokens == 10
