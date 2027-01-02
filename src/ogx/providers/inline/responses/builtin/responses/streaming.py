# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

from openai import APIStatusError
from openai.types.chat import ChatCompletionToolParam
from openai.types.shared_params import FunctionDefinition
from opentelemetry import trace

from ogx.log import get_logger
from ogx.providers.utils.inference.openai_compat import convert_tooldef_to_openai_tool
from ogx.providers.utils.inference.prompt_adapter import interleaved_content_as_str
from ogx.providers.utils.tools.mcp import list_mcp_tools, validate_mcp_endpoint
from ogx_api import (
    AllowedToolsFilter,
    ApprovalFilter,
    Connectors,
    GetConnectorRequest,
    Inference,
    InvalidParameterError,
    MCPListToolsTool,
    ModelNotFoundError,
    OpenAIAssistantMessageParam,
    OpenAIChatCompletion,
    OpenAIChatCompletionChunk,
    OpenAIChatCompletionChunkWithReasoning,
    OpenAIChatCompletionCustomToolCall,
    OpenAIChatCompletionRequestWithExtraBody,
    OpenAIChatCompletionResponseMessage,
    OpenAIChatCompletionToolCall,
    OpenAIChatCompletionToolChoice,
    OpenAIChatCompletionToolChoiceAllowedTools,
    OpenAIChatCompletionToolChoiceCustomTool,
    OpenAIChatCompletionToolChoiceFunctionTool,
    OpenAIChatCompletionUsage,
    OpenAIChatCompletionWithReasoning,
    OpenAIChoice,
    OpenAIChoiceLogprobs,
    OpenAIFinishReason,
    OpenAIMessageParam,
    OpenAIResponseContentPartOutputText,
    OpenAIResponseContentPartReasoningText,
    OpenAIResponseContentPartRefusal,
    OpenAIResponseError,
    OpenAIResponseIncompleteDetails,
    OpenAIResponseInputTool,
    OpenAIResponseInputToolChoice,
    OpenAIResponseInputToolChoiceAllowedTools,
    OpenAIResponseInputToolChoiceCustomTool,
    OpenAIResponseInputToolChoiceFileSearch,
    OpenAIResponseInputToolChoiceFunctionTool,
    OpenAIResponseInputToolChoiceMCPTool,
    OpenAIResponseInputToolChoiceMode,
    OpenAIResponseInputToolChoiceWebSearch,
    OpenAIResponseInputToolFunction,
    OpenAIResponseInputToolMCP,
    OpenAIResponseMCPApprovalRequest,
    OpenAIResponseMessage,
    OpenAIResponseObject,
    OpenAIResponseObjectStream,
    OpenAIResponseObjectStreamResponseCompleted,
    OpenAIResponseObjectStreamResponseContentPartAdded,
    OpenAIResponseObjectStreamResponseContentPartDone,
    OpenAIResponseObjectStreamResponseCreated,
    OpenAIResponseObjectStreamResponseFailed,
    OpenAIResponseObjectStreamResponseFunctionCallArgumentsDelta,
    OpenAIResponseObjectStreamResponseFunctionCallArgumentsDone,
    OpenAIResponseObjectStreamResponseIncomplete,
    OpenAIResponseObjectStreamResponseInProgress,
    OpenAIResponseObjectStreamResponseMcpCallArgumentsDelta,
    OpenAIResponseObjectStreamResponseMcpCallArgumentsDone,
    OpenAIResponseObjectStreamResponseMcpListToolsCompleted,
    OpenAIResponseObjectStreamResponseMcpListToolsInProgress,
    OpenAIResponseObjectStreamResponseOutputItemAdded,
    OpenAIResponseObjectStreamResponseOutputItemDone,
    OpenAIResponseObjectStreamResponseOutputTextDelta,
    OpenAIResponseObjectStreamResponseReasoningTextDelta,
    OpenAIResponseObjectStreamResponseReasoningTextDone,
    OpenAIResponseObjectStreamResponseRefusalDelta,
    OpenAIResponseObjectStreamResponseRefusalDone,
    OpenAIResponseOutput,
    OpenAIResponseOutputMessageContentOutputText,
    OpenAIResponseOutputMessageFileSearchToolCall,
    OpenAIResponseOutputMessageFunctionToolCall,
    OpenAIResponseOutputMessageMCPCall,
    OpenAIResponseOutputMessageMCPListTools,
    OpenAIResponseOutputMessageReasoningContent,
    OpenAIResponseOutputMessageReasoningItem,
    OpenAIResponseOutputMessageReasoningSummary,
    OpenAIResponseOutputMessageWebSearchToolCall,
    OpenAIResponsePrompt,
    OpenAIResponseReasoning,
    OpenAIResponseText,
    OpenAIResponseUsage,
    OpenAIResponseUsageInputTokensDetails,
    OpenAIResponseUsageOutputTokensDetails,
    OpenAIToolMessageParam,
    ResponseItemInclude,
    ResponseStreamOptions,
    ResponseTruncation,
    ToolDef,
    WebSearchToolTypes,
)
from ogx_api.common.errors import OGXError
from ogx_api.inference import ServiceTier

from .truncation import build_turn_groups as _build_turn_groups
from .truncation import drop_oldest_turn
from .truncation import is_context_length_error as _is_context_length_error
from .types import (
    AssistantMessageWithReasoning,
    ChatCompletionContext,
    ChatCompletionResult,
)
from .utils import (
    StreamingCitationCleaner,
    convert_chat_choice_to_response_message,
    convert_mcp_tool_choice,
    extract_citations_from_text,
    is_function_tool_call,
    merge_namespace_tool_description,
    qualified_namespace_tool_name,
    run_guardrails,
    should_summarize_reasoning,
    split_qualified_tool_name,
    summarize_reasoning,
)

logger = get_logger(name=__name__, category="agents::builtin")
tracer = trace.get_tracer(__name__)


class _InferenceResult:
    """Mutable result container for _run_inference_loop."""

    completion_result: ChatCompletionResult | None
    final_status: str
    incomplete_reason: str | None
    messages: list[OpenAIMessageParam] | None

    def __init__(self) -> None:
        self.completion_result: ChatCompletionResult | None = None
        self.final_status: str = "completed"
        self.incomplete_reason: str | None = None
        # Snapshot of the messages _run_inference_loop was operating on for its
        # current attempt. _run_inference_loop grows this list locally (e.g. across
        # tool-calling rounds) via reassignment, which never propagates back to the
        # caller's own `messages` variable -- so the caller reads this instead of its
        # own (potentially stale) copy when it needs to know what was actually sent.
        self.messages: list[OpenAIMessageParam] | None = None


class _ContextLengthRetryError(Exception):
    """Raised by _run_inference_loop to request a context-length truncation retry."""


# Built-in tool names that the server knows how to execute itself.
# Anything else is either a registered function tool (client-side) or a hallucinated name.
_SERVER_SIDE_BUILTIN_TOOL_NAMES = frozenset({"web_search", "file_search"})

_MAX_HALLUCINATED_TOOL_RETRIES = 3

_GUARDRAIL_BATCH_CHARS = 200

# Maps OpenAI Chat Completions error codes to Responses API error codes
_RESPONSES_API_ERROR_CODES = {
    "invalid_base64": "invalid_base64_image",
    "context_length_exceeded": "invalid_prompt",
}

_VALID_RESPONSE_ERROR_CODES = frozenset(
    {
        "server_error",
        "rate_limit_exceeded",
        "invalid_prompt",
        "vector_store_timeout",
        "invalid_image",
        "invalid_image_format",
        "invalid_base64_image",
        "invalid_image_url",
        "image_too_large",
        "image_too_small",
        "image_parse_error",
        "image_content_policy_violation",
        "invalid_image_mode",
        "image_file_too_large",
        "unsupported_image_media_type",
        "empty_image_file",
        "failed_to_download_image",
        "image_file_not_found",
    }
)


def extract_openai_error(exc: Exception) -> tuple[str, str]:
    """Extract error code and message from a provider SDK exception.

    The exception should have a `body` attribute containing error details in one of two formats:
        1. Nested: {"error": {"code": "...", "message": "...", ...}}
        2. Direct: {"code": "...", "message": "...", ...}

    Args:
        exc: An exception with a `body` attribute containing error details

    Returns:
        Tuple of (error_code, error_message). Falls back to ("server_error", str(exc))
        if the body doesn't contain a valid code. The message is always preserved.
    """
    body = getattr(exc, "body", None)
    fallback_message = str(exc)

    if not isinstance(body, dict):
        logger.warning("Unexpected body type, expected dict", body_type=type(body), exc=exc)
        return ("server_error", fallback_message)

    # Try nested format first: {"error": {"code": "...", ...}}
    error_obj = body.get("error")
    if isinstance(error_obj, dict):
        raw_code = error_obj.get("code")
        raw_message = error_obj.get("message")
    else:
        raw_code = body.get("code")
        raw_message = body.get("message")

    if raw_code and isinstance(raw_code, str):
        final_code: str = _RESPONSES_API_ERROR_CODES[raw_code] if raw_code in _RESPONSES_API_ERROR_CODES else raw_code
    elif isinstance(raw_code, int) and 400 <= raw_code < 500:
        final_code = "invalid_prompt"
    else:
        final_code = "server_error"

    if final_code not in _VALID_RESPONSE_ERROR_CODES:
        logger.info("Unmapped provider error code, falling back to server_error", final_code=final_code)
        final_code = "server_error"

    message: str = raw_message if isinstance(raw_message, str) else fallback_message

    return final_code, message


def convert_input_tool_to_chat_tool(input_tool: OpenAIResponseInputToolFunction) -> ChatCompletionToolParam:
    """Convert an OpenAIResponseInputToolFunction to a ChatCompletionToolParam.

    Explicitly maps only the fields that belong inside FunctionDefinition, avoiding
    leaking OpenAIResponseInputToolFunction.type into the inner function dict.
    """
    function_def: FunctionDefinition = {"name": input_tool.name}
    if input_tool.description is not None:
        function_def["description"] = input_tool.description
    if input_tool.parameters is not None:
        function_def["parameters"] = input_tool.parameters
    if input_tool.strict is not None:
        function_def["strict"] = input_tool.strict
    return ChatCompletionToolParam(type="function", function=function_def)


def convert_tooldef_to_chat_tool(tool_def):
    """Convert a ToolDef to OpenAI ChatCompletionToolParam format.

    Args:
        tool_def: ToolDef from the tools API

    Returns:
        ChatCompletionToolParam suitable for OpenAI chat completion
    """
    return convert_tooldef_to_openai_tool(
        tool_name=tool_def.name,
        description=tool_def.description,
        input_schema=tool_def.input_schema,
    )


class StreamingResponseOrchestrator:
    """Orchestrates streaming response generation with iterative tool calling and safety checks."""

    def __init__(
        self,
        inference_api: Inference,
        ctx: ChatCompletionContext,
        response_id: str,
        created_at: int,
        text: OpenAIResponseText,
        max_infer_iters: int,
        tool_executor,  # Will be the tool execution logic from the main class
        instructions: str | None,
        skills: list[str] | None = None,
        moderation_endpoint: str | None = None,
        moderation_headers: dict[str, str] | None = None,
        enable_guardrails: bool = False,
        connectors_api: Connectors | None = None,
        prompt: OpenAIResponsePrompt | None = None,
        prompt_cache_key: str | None = None,
        previous_response_id: str | None = None,
        parallel_tool_calls: bool | None = None,
        max_tool_calls: int | None = None,
        reasoning: OpenAIResponseReasoning | None = None,
        max_output_tokens: int | None = None,
        service_tier: ServiceTier | None = None,
        metadata: dict[str, str] | None = None,
        safety_identifier: str | None = None,
        include: list[ResponseItemInclude] | None = None,
        store: bool | None = True,
        truncation: ResponseTruncation | None = None,
        top_logprobs: int | None = None,
        presence_penalty: float | None = None,
        extra_body: dict | None = None,
        stream_options: ResponseStreamOptions | None = None,
    ):
        self.inference_api = inference_api
        self.ctx = ctx
        self.response_id = response_id
        self.created_at = created_at
        self.text = text
        self.max_infer_iters = max_infer_iters
        self.tool_executor = tool_executor
        self.moderation_endpoint = moderation_endpoint
        self.moderation_headers = moderation_headers
        self.connectors_api = connectors_api
        self.enable_guardrails = enable_guardrails
        self.prompt = prompt
        self.prompt_cache_key = prompt_cache_key
        self.previous_response_id = previous_response_id
        # System message that is inserted into the model's context
        self.instructions = instructions
        self.skills = skills
        # Whether to allow more than one function tool call generated per turn.
        self.parallel_tool_calls = parallel_tool_calls
        # Max number of total calls to built-in tools that can be processed in a response
        self.max_tool_calls = max_tool_calls
        self.reasoning = reasoning
        # An upper bound for the number of tokens that can be generated for a response
        self.max_output_tokens = max_output_tokens
        # Convert ServiceTier enum to string for internal storage
        # This allows us to update it with the actual tier returned by the provider
        self.service_tier = service_tier.value if service_tier is not None else None
        self.metadata = metadata
        self.safety_identifier = safety_identifier
        self.truncation = truncation
        self.top_logprobs = top_logprobs
        self.stream_options = stream_options
        self.include = include
        self.extra_body = extra_body
        self.store = bool(store) if store is not None else True
        self.presence_penalty = presence_penalty
        self.sequence_number = 0
        # Store MCP tool mapping that gets built during tool processing
        self.mcp_tool_to_server: dict[str, OpenAIResponseInputToolMCP] = (
            ctx.tool_context.previous_tools if ctx.tool_context else {}
        )
        # Reverse mapping: server_label -> list of tool names for efficient lookup
        self.server_label_to_tools: dict[str, list[str]] = {}
        # Build initial reverse mapping from previous_tools
        for tool_name, mcp_server in self.mcp_tool_to_server.items():
            if mcp_server.server_label not in self.server_label_to_tools:
                self.server_label_to_tools[mcp_server.server_label] = []
            self.server_label_to_tools[mcp_server.server_label].append(tool_name)
            # Note: endpoints are only trusted when they were actually resolved from a
            # connector (_process_mcp_tool / _process_tools). A server_url supplied
            # alongside a connector_id is still caller-controlled and stays untrusted.
        # Track final messages after all tool executions
        self.final_messages: list[OpenAIMessageParam] = []
        # mapping for annotations
        self.citation_files: dict[str, str] = {}
        # Track accumulated usage across all inference calls
        self.accumulated_usage: OpenAIResponseUsage | None = None
        # Track if we've sent a refusal response
        self.violation_detected = False
        # Track total calls made to built-in tools
        self.accumulated_builtin_tool_calls = 0
        # Track total output tokens generated across inference calls
        self.accumulated_builtin_output_tokens = 0

    async def _create_refusal_response(self, violation_message: str) -> OpenAIResponseObjectStream:
        """Create a refusal response to replace streaming content."""
        refusal_content = OpenAIResponseContentPartRefusal(refusal=violation_message)

        # Create a completed refusal response
        refusal_response = OpenAIResponseObject(
            background=False,
            id=self.response_id,
            created_at=self.created_at,
            frequency_penalty=self.ctx.frequency_penalty if self.ctx.frequency_penalty is not None else 0.0,
            model=self.ctx.model,
            status="completed",
            output=[OpenAIResponseMessage(role="assistant", content=[refusal_content], type="message")],
            temperature=self.ctx.temperature if self.ctx.temperature is not None else 1.0,
            top_p=self.ctx.top_p if self.ctx.top_p is not None else 1.0,
            top_logprobs=self.top_logprobs if self.top_logprobs is not None else 0,
            tools=self.ctx.available_tools(),
            tool_choice=self.ctx.tool_choice or OpenAIResponseInputToolChoiceMode.auto,
            truncation=self.truncation or ResponseTruncation.disabled,
            max_output_tokens=self.max_output_tokens,
            service_tier=self.service_tier or "default",
            metadata=self.metadata,
            safety_identifier=self.safety_identifier,
            presence_penalty=self.presence_penalty if self.presence_penalty is not None else 0.0,
            store=self.store,
            prompt_cache_key=self.prompt_cache_key,
            previous_response_id=self.previous_response_id,
        )

        self.sequence_number += 1
        return OpenAIResponseObjectStreamResponseCompleted(
            response=refusal_response, sequence_number=self.sequence_number
        )

    def _clone_outputs(self, outputs: list[OpenAIResponseOutput]) -> list[OpenAIResponseOutput]:
        cloned: list[OpenAIResponseOutput] = []
        for item in outputs:
            if hasattr(item, "model_copy"):
                cloned.append(item.model_copy(deep=True))
            else:
                cloned.append(item)
        return cloned

    def _snapshot_response(
        self,
        status: str,
        outputs: list[OpenAIResponseOutput],
        *,
        error: OpenAIResponseError | None = None,
        incomplete_details: OpenAIResponseIncompleteDetails | None = None,
    ) -> OpenAIResponseObject:
        completed_at = int(time.time()) if status == "completed" else None
        return OpenAIResponseObject(
            background=False,
            created_at=self.created_at,
            completed_at=completed_at,
            frequency_penalty=self.ctx.frequency_penalty if self.ctx.frequency_penalty is not None else 0.0,
            id=self.response_id,
            model=self.ctx.model,
            object="response",
            status=status,
            output=self._clone_outputs(outputs),
            text=self.text,
            temperature=self.ctx.temperature if self.ctx.temperature is not None else 1.0,
            top_p=self.ctx.top_p if self.ctx.top_p is not None else 1.0,
            top_logprobs=self.top_logprobs if self.top_logprobs is not None else 0,
            tools=self.ctx.available_tools(),
            tool_choice=self.ctx.tool_choice or OpenAIResponseInputToolChoiceMode.auto,
            error=error,
            incomplete_details=incomplete_details,
            usage=self.accumulated_usage,
            instructions=self.instructions,
            skills=self.skills,
            prompt=self.prompt,
            parallel_tool_calls=self.parallel_tool_calls if self.parallel_tool_calls is not None else True,
            max_tool_calls=self.max_tool_calls,
            reasoning=self.reasoning,
            max_output_tokens=self.max_output_tokens,
            service_tier=self.service_tier or "default",
            metadata=self.metadata,
            safety_identifier=self.safety_identifier,
            truncation=self.truncation or ResponseTruncation.disabled,
            presence_penalty=self.presence_penalty if self.presence_penalty is not None else 0.0,
            store=self.store,
            prompt_cache_key=self.prompt_cache_key,
            previous_response_id=self.previous_response_id,
        )

    async def create_response(self) -> AsyncIterator[OpenAIResponseObjectStream]:
        output_messages: list[OpenAIResponseOutput] = []

        # Emit response.created followed by response.in_progress to align with OpenAI streaming
        yield OpenAIResponseObjectStreamResponseCreated(
            response=self._snapshot_response("in_progress", output_messages),
            sequence_number=self.sequence_number,
        )

        self.sequence_number += 1
        yield OpenAIResponseObjectStreamResponseInProgress(
            response=self._snapshot_response("in_progress", output_messages),
            sequence_number=self.sequence_number,
        )

        # Input safety validation - check messages before processing
        if self.enable_guardrails:
            combined_text = interleaved_content_as_str([msg.content for msg in self.ctx.messages])
            input_violation_message = await run_guardrails(
                self.moderation_endpoint,
                combined_text,
                headers=self.moderation_headers,
            )
            if input_violation_message:
                yield await self._create_refusal_response(input_violation_message)
                return

        # Pass through: truncation=auto is handled reactively below by catching
        # context-length errors, dropping the oldest semantic turn, and retrying.

        async for stream_event in self._process_tools(output_messages):
            yield stream_event

        chat_tool_choice: str | dict[str, Any] | None = None
        # Track allowed tools for filtering (persists across iterations)
        allowed_tool_names: set[str] | None = None
        # check truthiness of self.ctx.chat_tools to avoid len(None)
        if self.ctx.tool_choice and self.ctx.chat_tools:
            processed_tool_choice = await _process_tool_choice(
                self.ctx.chat_tools,
                self.ctx.tool_choice,
                self.server_label_to_tools,
                self.ctx.response_tools,
            )
            # chat_tool_choice can be str, dict-like object, or None
            if isinstance(processed_tool_choice, str | type(None)):
                chat_tool_choice = processed_tool_choice
            elif isinstance(processed_tool_choice, OpenAIChatCompletionToolChoiceAllowedTools):
                # For allowed_tools: filter the tools list instead of using tool_choice
                # This maintains the constraint across all iterations while letting model
                # decide freely whether to call a tool or respond
                allowed_tool_names = {
                    tool["function"]["name"]
                    for tool in processed_tool_choice.allowed_tools.tools
                    if tool.get("type") == "function" and "function" in tool
                }
                # Use the mode (e.g., "required") for first iteration, then "auto"
                chat_tool_choice = (
                    processed_tool_choice.allowed_tools.mode if processed_tool_choice.allowed_tools.mode else "auto"
                )
            else:
                chat_tool_choice = processed_tool_choice.model_dump()

        messages: list[OpenAIMessageParam] = self.ctx.messages.copy()
        inference_succeeded = False
        context_length_exhausted = False
        for _ in range(self.max_infer_iters):
            ic = _InferenceResult()
            try:
                async for event in self._run_inference_loop(
                    messages,
                    output_messages,
                    chat_tool_choice,
                    allowed_tool_names,
                    ic,
                ):
                    yield event
                inference_succeeded = True
            except ModelNotFoundError:
                raise
            except _ContextLengthRetryError:
                # Context-length from provider - truncate oldest turn and retry.
                # Use ic.messages (what _run_inference_loop actually sent) rather than
                # our own `messages`: _run_inference_loop grows the conversation across
                # tool-calling rounds via a local reassignment that never propagates
                # back to this scope, so our `messages` can be stale by the time a
                # context-length error surfaces here.
                current_messages = ic.messages if ic.messages is not None else messages
                groups = _build_turn_groups(current_messages)
                if groups.turns_turns:
                    new_messages = drop_oldest_turn(current_messages, groups)
                    if new_messages:
                        messages = new_messages
                        continue
                # No more turns to drop - truncation is exhausted.
                messages = current_messages
                context_length_exhausted = True
                break

            break  # success; exit retry loop
        else:
            # Hit max_infer_iters while still getting context-length errors on every
            # attempt (e.g. many small turns, each retry only dropping one).
            context_length_exhausted = True

        # _run_inference_loop sets self.final_messages on success (includes assistant response).
        # For context-length retry where no more turns to drop, set from truncated messages.
        if not inference_succeeded:
            self.final_messages = messages.copy()

        if context_length_exhausted:
            # ic here is either fresh (default final_status="completed") or from an
            # unrelated earlier iteration -- neither reflects reality. Report the
            # truncation exhaustion explicitly instead of falling through to the
            # completed/incomplete checks below, which would otherwise report false
            # success (see issue #6501).
            self.sequence_number += 1
            error = OpenAIResponseError(
                code="context_length_exceeded",
                message="The conversation exceeds the model's context window and could not be reduced "
                "further by truncation.",
            )
            failure_response = self._snapshot_response("failed", output_messages, error=error)
            yield OpenAIResponseObjectStreamResponseFailed(
                response=failure_response,
                sequence_number=self.sequence_number,
            )
            return

        if ic.final_status == "incomplete":
            self.sequence_number += 1
            incomplete_details = (
                OpenAIResponseIncompleteDetails(reason=ic.incomplete_reason) if ic.incomplete_reason else None
            )
            final_response = self._snapshot_response(
                "incomplete", output_messages, incomplete_details=incomplete_details
            )
            yield OpenAIResponseObjectStreamResponseIncomplete(
                response=final_response,
                sequence_number=self.sequence_number,
            )
        if ic.final_status == "completed":
            self.sequence_number += 1
            final_response = self._snapshot_response("completed", output_messages)
            yield OpenAIResponseObjectStreamResponseCompleted(
                response=final_response, sequence_number=self.sequence_number
            )

    async def _run_inference_loop(
        self,
        messages: list[OpenAIMessageParam],
        output_messages: list,
        chat_tool_choice: str | dict[str, Any] | None,
        allowed_tool_names: set[str] | None,
        ic: _InferenceResult,
    ) -> AsyncIterator[OpenAIResponseObjectStream]:
        """Run the streaming inference while-True loop, yielding events as we go.

        Populates ``ic`` with the final result for inspection by the caller.
        May raise ``ModelNotFoundError`` or ``InvalidParameterError`` to propagate to the caller.
        """

        n_iter = 0
        n_hallucinated_retries = 0
        last_completion_result: ChatCompletionResult | None = None

        try:
            while True:
                # Keep ic.messages current so a caller catching an exception raised
                # below (e.g. _ContextLengthRetryError) sees the messages this
                # iteration was actually operating on, including any growth from
                # earlier tool-calling rounds in this same call.
                ic.messages = messages

                if (
                    self.max_output_tokens is not None
                    and self.accumulated_builtin_output_tokens >= self.max_output_tokens
                ):
                    logger.info(
                        "Skipping inference call since max_output_tokens reached: /",
                        accumulated_builtin_output_tokens=self.accumulated_builtin_output_tokens,
                        max_output_tokens=self.max_output_tokens,
                    )
                    ic.final_status = "incomplete"
                    ic.incomplete_reason = "max_output_tokens"
                    break

                remaining_output_tokens = (
                    self.max_output_tokens - self.accumulated_builtin_output_tokens
                    if self.max_output_tokens is not None
                    else None
                )
                # Text is the default response format for chat completion so don't need to pass it
                # (some providers don't support non-empty response_format when tools are present)
                response_format = (
                    None if getattr(self.ctx.response_format, "type", None) == "text" else self.ctx.response_format
                )
                # Filter tools to only allowed ones if tool_choice specified an allowed list
                effective_tools = self.ctx.chat_tools
                if allowed_tool_names is not None and self.ctx.chat_tools is not None:
                    effective_tools = [
                        tool
                        for tool in self.ctx.chat_tools
                        if tool.get("function", {}).get("name") in allowed_tool_names
                    ]

                logprobs = (
                    True
                    if (self.include and ResponseItemInclude.message_output_text_logprobs in self.include)
                    or self.top_logprobs
                    else None
                )

                # In OpenAI, parallel_tool_calls is only allowed when 'tools' are specified.
                effective_parallel_tool_calls = (
                    self.parallel_tool_calls if effective_tools is not None and len(effective_tools) > 0 else None
                )

                # Merge user stream_options with default include_usage
                effective_stream_options = {"include_usage": True}
                if self.stream_options:
                    effective_stream_options.update({k: v for k, v in self.stream_options if v is not None})

                params = OpenAIChatCompletionRequestWithExtraBody(
                    model=self.ctx.model,
                    messages=messages,
                    # Pydantic models are dict-compatible but mypy treats them as distinct types
                    tools=effective_tools,  # type: ignore[arg-type]
                    tool_choice=chat_tool_choice,
                    stream=True,
                    temperature=self.ctx.temperature,
                    top_p=self.ctx.top_p,
                    frequency_penalty=self.ctx.frequency_penalty,
                    response_format=response_format,
                    stream_options=effective_stream_options,
                    logprobs=logprobs,
                    parallel_tool_calls=effective_parallel_tool_calls,
                    reasoning_effort=self.reasoning.effort if self.reasoning else None,
                    service_tier=ServiceTier(self.service_tier) if self.service_tier else None,
                    max_completion_tokens=remaining_output_tokens,
                    prompt_cache_key=self.prompt_cache_key,
                    top_logprobs=self.top_logprobs,
                    presence_penalty=self.presence_penalty,
                    **(self.extra_body or {}),
                )
                # Use reasoning-aware method when reasoning is explicitly requested
                completion_result: (
                    OpenAIChatCompletionWithReasoning
                    | OpenAIChatCompletion
                    | AsyncIterator[OpenAIChatCompletionChunkWithReasoning]
                    | AsyncIterator[OpenAIChatCompletionChunk]
                    | None
                ) = None
                if self.reasoning and self.reasoning.effort and self.reasoning.effort != "none":
                    try:
                        # Pass a copy — the router mutates params.model (strips provider prefix).
                        # Keep original params intact in-case of fallback to regular CC.
                        # NOTE : Is a deep-copy necessary ?
                        completion_result = await self.inference_api.openai_chat_completions_with_reasoning(
                            params.model_copy()
                        )
                    except (NotImplementedError, AttributeError, ValueError):
                        logger.critical(
                            "Provider does not support reasoning in chat completions. "
                            "Falling back to regular chat completion."
                        )
                        completion_result = await self.inference_api.openai_chat_completion(params)
                else:
                    completion_result = await self.inference_api.openai_chat_completion(params)

                # Process streaming chunks and build complete response
                completion_result_data = None
                async for stream_event_or_result in self._process_streaming_chunks(completion_result, output_messages):
                    if isinstance(stream_event_or_result, ChatCompletionResult):
                        completion_result_data = stream_event_or_result
                    else:
                        yield stream_event_or_result

                # If violation detected, skip the rest of processing since we already sent refusal
                if self.violation_detected:
                    return

                if not completion_result_data:
                    raise ValueError("Streaming chunk processor failed to return completion data")
                last_completion_result = completion_result_data

                if completion_result_data.service_tier is None:
                    # Since the default service_tier is "auto" and the returned service_tier is the
                    # "mode actually used, here we are setting output value for service_tier as "default"
                    # when service_tier is not supported.
                    logger.warning("Service tier is None, setting to default")
                    self.service_tier = "default"
                else:
                    # Update service_tier with actual value from provider response
                    # This is especially important when "auto" was used as input
                    self.service_tier = completion_result_data.service_tier
                current_response = self._build_chat_completion(completion_result_data)
                (
                    function_tool_calls,
                    non_function_tool_calls,
                    approvals,
                    next_turn_messages,
                    has_hallucinated_retries,
                ) = self._separate_tool_calls(current_response, messages, completion_result_data.reasoning_content)
                # Finalize items that were already announced in-stream (reasoning, message,
                # and client-side function calls) in the exact output_index order they were
                # announced, before appending post-stream items such as MCP approval requests
                # or server-side tool calls.
                used_tool_call_indices: set[int] = set()
                announced_turn_items: list[tuple[int, str, Any]] = []
                unannounced_reasoning_item: OpenAIResponseOutputMessageReasoningItem | None = None
                unannounced_messages: list[OpenAIResponseMessage] = []
                unannounced_function_calls: list[tuple[OpenAIChatCompletionToolCall, str | None]] = []

                if completion_result_data.reasoning_content:
                    reasoning_item = OpenAIResponseOutputMessageReasoningItem(
                        id=completion_result_data.reasoning_item_id or f"rs_{uuid.uuid4().hex}",
                        summary=[],
                        content=[
                            OpenAIResponseOutputMessageReasoningContent(text=completion_result_data.reasoning_content)
                        ],
                        status="in_progress",
                    )
                    if should_summarize_reasoning(self.reasoning):
                        summary_mode = (
                            self.reasoning.summary if self.reasoning and self.reasoning.summary else "concise"
                        )
                        summary_usage_list: list[OpenAIChatCompletionUsage] = []
                        summary_text = await summarize_reasoning(
                            inference_api=self.inference_api,
                            model=self.ctx.model,
                            reasoning_text=completion_result_data.reasoning_content,
                            summary_mode=summary_mode,
                            summary_usage=summary_usage_list,
                        )
                        if summary_text:
                            reasoning_item.summary = [OpenAIResponseOutputMessageReasoningSummary(text=summary_text)]
                        for usage in summary_usage_list:
                            self._accumulate_usage(usage)

                    if completion_result_data.reasoning_output_index is not None:
                        announced_turn_items.append(
                            (completion_result_data.reasoning_output_index, "reasoning", reasoning_item)
                        )
                    else:
                        unannounced_reasoning_item = reasoning_item

                assigned_message_slot_used = False
                for choice in current_response.choices:
                    has_tool_calls = choice.message.tool_calls and self.ctx.response_tools
                    if (
                        not has_tool_calls
                        or choice.message.content
                        or (not assigned_message_slot_used and completion_result_data.message_output_index is not None)
                    ):
                        response_message = await convert_chat_choice_to_response_message(
                            choice,
                            self.citation_files,
                            message_id=completion_result_data.message_item_id,
                        )
                        if not assigned_message_slot_used and completion_result_data.message_output_index is not None:
                            assigned_message_slot_used = True
                            announced_turn_items.append(
                                (completion_result_data.message_output_index, "message", response_message)
                            )
                        else:
                            unannounced_messages.append(response_message)

                for tool_call in function_tool_calls:
                    tc_index, matching_item_id = self._match_tool_call_index(
                        tool_call, completion_result_data, used_tool_call_indices
                    )
                    if tc_index is not None and tc_index in completion_result_data.tool_call_output_indices:
                        announced_turn_items.append(
                            (
                                completion_result_data.tool_call_output_indices[tc_index],
                                "function_call",
                                (tool_call, matching_item_id),
                            )
                        )
                    else:
                        unannounced_function_calls.append((tool_call, matching_item_id))

                for _, item_kind, payload in sorted(announced_turn_items, key=lambda entry: entry[0]):
                    if item_kind == "reasoning":
                        reasoning_item = payload
                        reasoning_item.status = "completed"
                        output_messages.append(reasoning_item)
                        self.sequence_number += 1
                        yield OpenAIResponseObjectStreamResponseOutputItemDone(
                            response_id=self.response_id,
                            item=reasoning_item,
                            output_index=len(output_messages) - 1,
                            sequence_number=self.sequence_number,
                        )
                    elif item_kind == "message":
                        output_messages.append(payload)
                    elif item_kind == "function_call":
                        tool_call, matching_item_id = payload
                        final_item_id = matching_item_id or f"fc_{uuid.uuid4()}"
                        call_name, call_namespace = self._function_call_identity(tool_call.function.name)
                        function_call_item = OpenAIResponseOutputMessageFunctionToolCall(
                            arguments=tool_call.function.arguments or "",
                            call_id=tool_call.id,
                            name=call_name,
                            id=final_item_id,
                            status="completed",
                            namespace=call_namespace,
                        )
                        output_messages.append(function_call_item)
                        self.sequence_number += 1
                        yield OpenAIResponseObjectStreamResponseOutputItemDone(
                            response_id=self.response_id,
                            item=function_call_item,
                            output_index=len(output_messages) - 1,
                            sequence_number=self.sequence_number,
                        )

                if unannounced_reasoning_item is not None:
                    reasoning_output_index = len(output_messages)
                    output_messages.append(unannounced_reasoning_item)
                    if completion_result_data.reasoning_item_id is None:
                        self.sequence_number += 1
                        yield OpenAIResponseObjectStreamResponseOutputItemAdded(
                            response_id=self.response_id,
                            item=unannounced_reasoning_item,
                            output_index=reasoning_output_index,
                            sequence_number=self.sequence_number,
                        )
                    unannounced_reasoning_item.status = "completed"
                    self.sequence_number += 1
                    yield OpenAIResponseObjectStreamResponseOutputItemDone(
                        response_id=self.response_id,
                        item=unannounced_reasoning_item,
                        output_index=reasoning_output_index,
                        sequence_number=self.sequence_number,
                    )

                output_messages.extend(unannounced_messages)

                # Approval requests follow all items announced in-stream for this turn.
                for tool_call in approvals:
                    async for evt in self._add_mcp_approval_request(
                        tool_call.function.name, tool_call.function.arguments, output_messages
                    ):
                        yield evt

                # Execute server-side tool calls (and emit fallback events for any
                # unannounced client function calls).
                async for stream_event in self._coordinate_tool_execution(
                    [tc for tc, _ in unannounced_function_calls],
                    non_function_tool_calls,
                    completion_result_data,
                    output_messages,
                    next_turn_messages,
                    used_tool_call_indices=used_tool_call_indices,
                ):
                    yield stream_event
                messages = next_turn_messages
                if not function_tool_calls and not non_function_tool_calls and not has_hallucinated_retries:
                    break

                if has_hallucinated_retries:
                    n_hallucinated_retries += 1
                    if n_hallucinated_retries >= _MAX_HALLUCINATED_TOOL_RETRIES:
                        logger.warning(
                            "Exiting inference loop; model keeps hallucinating tool names",
                            retries=n_hallucinated_retries,
                        )
                        ic.final_status = "incomplete"
                        ic.incomplete_reason = "max_iterations_exceeded"
                        break
                else:
                    n_hallucinated_retries = 0

                if function_tool_calls:
                    logger.info("Exiting inference loop since there is a function (client-side) tool call")
                    break

                n_iter += 1
                # After first iteration, reset tool_choice to "auto" to let model decide freely
                # based on tool results (prevents infinite loops when forcing specific tools)
                # Note: When allowed_tool_names is set, tools are already filtered so model
                # can only call allowed tools - we just need to let it decide whether to call
                # a tool or respond (hence "auto" mode)
                if n_iter == 1 and chat_tool_choice and chat_tool_choice != "auto":
                    chat_tool_choice = "auto"

                if n_iter >= self.max_infer_iters:
                    logger.info(
                        "Exiting inference loop since iteration count() exceeds",
                        n_iter=n_iter,
                        max_infer_iters=self.max_infer_iters,
                    )
                    ic.final_status = "incomplete"
                    ic.incomplete_reason = "max_iterations_exceeded"
                    break

            if last_completion_result and last_completion_result.finish_reason == "length":
                ic.final_status = "incomplete"
                ic.incomplete_reason = "length"

            # Store final messages (includes assistant response from last turn)
            self.final_messages = messages.copy()

        except ModelNotFoundError:
            raise
        except InvalidParameterError:
            # A rejected client parameter (e.g. ranking_options.hybrid_search on a vector store whose
            # provider cannot apply the weights) is a 400, not a generated response that failed. Let it
            # propagate so responses.create raises it instead of reporting a "server_error" failure.
            raise
        except Exception as exc:  # noqa: BLE001
            if self.truncation == ResponseTruncation.auto and _is_context_length_error(exc):
                # Context-length exceeded from provider - signal retry with truncation
                logger.warning(
                    "Context length exceeded during response generation - will retry with truncated history",
                    error_type=type(exc).__name__,
                )
                raise _ContextLengthRetryError() from exc
            self.final_messages = messages.copy()
            self.sequence_number += 1
            ic.final_status = "failed"

            if isinstance(exc, APIStatusError) or (hasattr(exc, "status_code") and hasattr(exc, "body")):
                logger.warning("Provider SDK error during response generation", exc=exc)
                error_code, error_message = extract_openai_error(exc)
            elif isinstance(exc, OGXError) and exc.code:
                # A typed OGX error (e.g. the test recorder's RecordingNotFoundError)
                # already carries a machine-readable code and an operator-facing message.
                logger.warning(
                    "OGX error during response generation", error_code=exc.code, error_type=type(exc).__name__
                )
                error_code, error_message = exc.code, str(exc)
            else:
                logger.exception(
                    "Unexpected error during response generation", error_type=type(exc).__name__, exc_info=exc
                )
                error_code, error_message = (
                    "server_error",
                    "An unexpected error occurred while generating the response.",
                )
            error = OpenAIResponseError(code=error_code, message=error_message)
            failure_response = self._snapshot_response("failed", output_messages, error=error)
            yield OpenAIResponseObjectStreamResponseFailed(
                response=failure_response,
                sequence_number=self.sequence_number,
            )
            return

    def _separate_tool_calls(
        self, current_response, messages, reasoning_content: str | None = None
    ) -> tuple[list, list, list, list, bool]:
        """Separate tool calls into function and non-function categories.

        Returns (function_tool_calls, non_function_tool_calls, approvals,
        next_turn_messages, has_hallucinated_retries).  The last flag is True
        when the model hallucinated a tool name in a server-only loop and an
        error was fed back — the caller should re-enter the inference loop.
        """
        function_tool_calls = []
        non_function_tool_calls = []
        approvals = []
        next_turn_messages = messages.copy()
        has_hallucinated_retries = False

        for choice in current_response.choices:
            # Convert response message to input message format for multi-turn.
            # Assign base type first, then narrow to AssistantMessageWithReasoning
            # if reasoning was present in the CC response.
            message: OpenAIAssistantMessageParam | AssistantMessageWithReasoning = OpenAIAssistantMessageParam(
                content=choice.message.content,
                tool_calls=choice.message.tool_calls,
            )
            if reasoning_content:
                message = AssistantMessageWithReasoning(
                    content=choice.message.content,
                    tool_calls=choice.message.tool_calls,
                    reasoning_content=reasoning_content,
                )
            next_turn_messages.append(message)

            if choice.message.tool_calls and self.ctx.response_tools:
                executed_tool_calls: list = []
                has_deferred_or_denied = False
                for tool_call in choice.message.tool_calls:
                    if is_function_tool_call(tool_call, self.ctx.response_tools):
                        function_tool_calls.append(tool_call)
                        executed_tool_calls.append(tool_call)
                    elif (
                        tool_call.function
                        and tool_call.function.name not in _SERVER_SIDE_BUILTIN_TOOL_NAMES
                        and tool_call.function.name not in self.mcp_tool_to_server
                    ):
                        # The model hallucinated a tool name — it doesn't match
                        # any registered function tool, server-side built-in, or
                        # MCP tool.
                        has_client_tools = any(
                            t.type == "function" or (t.type == "namespace" and t.tools) for t in self.ctx.response_tools
                        )
                        if has_client_tools:
                            # A client is expected to handle function calls, so
                            # surface the hallucinated name as a client-side
                            # function call to avoid a server 500.
                            logger.warning(
                                "Model called unrecognized tool; treating as a client-side function call",
                                name=tool_call.function.name,
                            )
                            function_tool_calls.append(tool_call)
                            executed_tool_calls.append(tool_call)
                        else:
                            # Server-only loop — no client will ever supply a
                            # result for this call. Feed an error back to the
                            # model so it can self-correct on the next iteration.
                            logger.warning(
                                "Model called unrecognized tool; returning error to model",
                                name=tool_call.function.name,
                            )
                            available = sorted(self.mcp_tool_to_server.keys())
                            next_turn_messages.append(
                                OpenAIToolMessageParam(
                                    tool_call_id=tool_call.id,
                                    content=(
                                        f"Error: tool '{tool_call.function.name}' is not available. "
                                        f"Available tools are: {', '.join(available)}. "
                                        "Please use one of these tools instead."
                                    ),
                                )
                            )
                            has_hallucinated_retries = True
                    else:
                        if self._approval_required(tool_call.function.name):
                            approval_response = self.ctx.approval_response(
                                tool_call.function.name, tool_call.function.arguments
                            )
                            if approval_response:
                                if approval_response.approve:
                                    logger.info(
                                        "Approval granted for on", id=tool_call.id, name=tool_call.function.name
                                    )
                                    non_function_tool_calls.append(tool_call)
                                    executed_tool_calls.append(tool_call)
                                else:
                                    logger.info("Approval denied", id=tool_call.id, name=tool_call.function.name)
                                    has_deferred_or_denied = True
                            else:
                                logger.info("Requesting approval for on", id=tool_call.id, name=tool_call.function.name)
                                approvals.append(tool_call)
                                has_deferred_or_denied = True
                        else:
                            non_function_tool_calls.append(tool_call)
                            executed_tool_calls.append(tool_call)
                if has_deferred_or_denied:
                    if executed_tool_calls:
                        next_turn_messages[-1] = OpenAIAssistantMessageParam(
                            content=choice.message.content,
                            tool_calls=executed_tool_calls,
                        )
                    else:
                        next_turn_messages.pop()

        return function_tool_calls, non_function_tool_calls, approvals, next_turn_messages, has_hallucinated_retries

    def _accumulate_chunk_usage(self, chunk: OpenAIChatCompletionChunk) -> None:
        """Accumulate usage from a streaming chunk into the response usage format."""
        if not chunk.usage:
            return
        self._accumulate_usage(chunk.usage)

    def _accumulate_usage(self, usage: OpenAIChatCompletionUsage) -> None:
        """Accumulate chat completion usage into the response usage format."""
        self.accumulated_builtin_output_tokens += usage.completion_tokens

        if self.accumulated_usage is None:
            # Convert from chat completion format to response format
            self.accumulated_usage = OpenAIResponseUsage(
                input_tokens=usage.prompt_tokens,
                output_tokens=usage.completion_tokens,
                total_tokens=usage.total_tokens,
                input_tokens_details=OpenAIResponseUsageInputTokensDetails(
                    cached_tokens=usage.prompt_tokens_details.cached_tokens
                    if usage.prompt_tokens_details and usage.prompt_tokens_details.cached_tokens is not None
                    else 0
                ),
                output_tokens_details=OpenAIResponseUsageOutputTokensDetails(
                    reasoning_tokens=usage.completion_tokens_details.reasoning_tokens
                    if usage.completion_tokens_details and usage.completion_tokens_details.reasoning_tokens is not None
                    else 0
                ),
            )
        else:
            # Accumulate across multiple inference calls
            self.accumulated_usage = OpenAIResponseUsage(
                input_tokens=self.accumulated_usage.input_tokens + usage.prompt_tokens,
                output_tokens=self.accumulated_usage.output_tokens + usage.completion_tokens,
                total_tokens=self.accumulated_usage.total_tokens + usage.total_tokens,
                input_tokens_details=OpenAIResponseUsageInputTokensDetails(
                    cached_tokens=self.accumulated_usage.input_tokens_details.cached_tokens
                    + (
                        usage.prompt_tokens_details.cached_tokens
                        if usage.prompt_tokens_details and usage.prompt_tokens_details.cached_tokens is not None
                        else 0
                    )
                ),
                output_tokens_details=OpenAIResponseUsageOutputTokensDetails(
                    reasoning_tokens=self.accumulated_usage.output_tokens_details.reasoning_tokens
                    + (
                        usage.completion_tokens_details.reasoning_tokens
                        if usage.completion_tokens_details
                        and usage.completion_tokens_details.reasoning_tokens is not None
                        else 0
                    )
                ),
            )

    async def _handle_reasoning_content_chunk(
        self,
        reasoning_content: str,
        reasoning_part_emitted: bool,
        reasoning_content_index: int,
        reasoning_item_id: str,
        reasoning_output_index: int,
    ) -> AsyncIterator[OpenAIResponseObjectStream]:
        # Emit content_part.added event for first reasoning chunk
        if not reasoning_part_emitted:
            self.sequence_number += 1
            yield OpenAIResponseObjectStreamResponseContentPartAdded(
                content_index=reasoning_content_index,
                response_id=self.response_id,
                item_id=reasoning_item_id,
                output_index=reasoning_output_index,
                part=OpenAIResponseContentPartReasoningText(
                    text="",  # Will be filled incrementally via reasoning deltas
                ),
                sequence_number=self.sequence_number,
            )
        # Emit reasoning_text.delta event
        self.sequence_number += 1
        yield OpenAIResponseObjectStreamResponseReasoningTextDelta(
            content_index=reasoning_content_index,
            delta=reasoning_content,
            item_id=reasoning_item_id,
            output_index=reasoning_output_index,
            sequence_number=self.sequence_number,
        )

    async def _handle_refusal_content_chunk(
        self,
        refusal_content: str,
        refusal_part_emitted: bool,
        refusal_content_index: int,
        message_item_id: str,
        message_output_index: int,
    ) -> AsyncIterator[OpenAIResponseObjectStream]:
        # Emit content_part.added event for first refusal chunk
        if not refusal_part_emitted:
            self.sequence_number += 1
            yield OpenAIResponseObjectStreamResponseContentPartAdded(
                content_index=refusal_content_index,
                response_id=self.response_id,
                item_id=message_item_id,
                output_index=message_output_index,
                part=OpenAIResponseContentPartRefusal(
                    refusal="",  # Will be filled incrementally via refusal deltas
                ),
                sequence_number=self.sequence_number,
            )
        # Emit refusal.delta event
        self.sequence_number += 1
        yield OpenAIResponseObjectStreamResponseRefusalDelta(
            content_index=refusal_content_index,
            delta=refusal_content,
            item_id=message_item_id,
            output_index=message_output_index,
            sequence_number=self.sequence_number,
        )

    async def _emit_reasoning_done_events(
        self,
        reasoning_text_accumulated: list[str],
        reasoning_content_index: int,
        reasoning_item_id: str,
        reasoning_output_index: int,
    ) -> AsyncIterator[OpenAIResponseObjectStream]:
        final_reasoning_text = "".join(reasoning_text_accumulated)
        # Emit reasoning_text.done event
        self.sequence_number += 1
        yield OpenAIResponseObjectStreamResponseReasoningTextDone(
            content_index=reasoning_content_index,
            text=final_reasoning_text,
            item_id=reasoning_item_id,
            output_index=reasoning_output_index,
            sequence_number=self.sequence_number,
        )
        # Emit content_part.done for reasoning
        self.sequence_number += 1
        yield OpenAIResponseObjectStreamResponseContentPartDone(
            content_index=reasoning_content_index,
            response_id=self.response_id,
            item_id=reasoning_item_id,
            output_index=reasoning_output_index,
            part=OpenAIResponseContentPartReasoningText(
                text=final_reasoning_text,
            ),
            sequence_number=self.sequence_number,
        )

    async def _emit_refusal_done_events(
        self,
        refusal_text_accumulated: list[str],
        refusal_content_index: int,
        message_item_id: str,
        message_output_index: int,
    ) -> AsyncIterator[OpenAIResponseObjectStream]:
        final_refusal_text = "".join(refusal_text_accumulated)
        # Emit refusal.done event
        self.sequence_number += 1
        yield OpenAIResponseObjectStreamResponseRefusalDone(
            content_index=refusal_content_index,
            refusal=final_refusal_text,
            item_id=message_item_id,
            output_index=message_output_index,
            sequence_number=self.sequence_number,
        )
        # Emit content_part.done for refusal
        self.sequence_number += 1
        yield OpenAIResponseObjectStreamResponseContentPartDone(
            content_index=refusal_content_index,
            response_id=self.response_id,
            item_id=message_item_id,
            output_index=message_output_index,
            part=OpenAIResponseContentPartRefusal(
                refusal=final_refusal_text,
            ),
            sequence_number=self.sequence_number,
        )

    async def _process_streaming_chunks(
        self, completion_result, output_messages: list[OpenAIResponseOutput]
    ) -> AsyncIterator[OpenAIResponseObjectStream | ChatCompletionResult]:
        """Process streaming chunks and emit events, returning completion data."""
        # Initialize result tracking
        chat_response_id = ""
        chat_response_content = []
        chat_response_tool_calls: dict[int, OpenAIChatCompletionToolCall] = {}
        chunk_created = 0
        chunk_model = ""
        chunk_finish_reason: OpenAIFinishReason = "stop"
        chat_response_logprobs = []
        chunk_service_tier: str | None = None

        # Create a placeholder message item for delta events
        message_item_id = f"msg_{uuid.uuid4()}"
        # Track tool call items for streaming events
        tool_call_item_ids: dict[int, str] = {}
        # Track content parts for streaming events
        message_item_added_emitted = False
        content_part_emitted = False
        reasoning_part_emitted = False
        refusal_part_emitted = False
        content_index = 0
        reasoning_content_index = 0  # first content part of the separate reasoning item
        refusal_content_index = 2  # refusal is a separate content part
        # Items are appended to output_messages only after the stream ends, so
        # len(output_messages) is the same for every item of this turn. Hand out
        # output indexes in the order items first appear instead; it matches the
        # order they are appended later (reasoning, then the message or the
        # function calls).
        next_output_index = len(output_messages)
        message_output_index = next_output_index
        message_index_assigned = False
        reasoning_item_id = f"rs_{uuid.uuid4().hex}"
        reasoning_output_index: int | None = None
        tool_call_output_indices: dict[int, int] = {}
        tool_call_argument_deltas: dict[int, list[str]] = {}
        reasoning_text_accumulated = []
        refusal_text_accumulated = []
        pending_guardrail_events: list[OpenAIResponseObjectStream] = []
        chars_since_last_check = 0
        # Cleans citation markers out of delta text as it streams, so a client
        # reconstructing output from deltas sees the same text as content_part.done /
        # output_item.done (which clean the fully accumulated text once streaming ends).
        citation_cleaner = StreamingCitationCleaner(self.citation_files)

        async for raw_chunk in completion_result:
            # Providers returning OpenAIChatCompletionChunkWithReasoning wrap
            # the chunk with a typed reasoning_content field. Unwrap here.
            if isinstance(raw_chunk, OpenAIChatCompletionChunkWithReasoning):
                chunk = raw_chunk.chunk
                reasoning_content = raw_chunk.reasoning_content
            else:
                chunk = raw_chunk
                reasoning_content = None

            chat_response_id = chunk.id
            chunk_created = chunk.created
            chunk_model = chunk.model
            # Extract service_tier from chunk if available (may be in final chunk)
            if chunk.service_tier is not None:
                chunk_service_tier = chunk.service_tier

            # Accumulate usage from chunks (typically in final chunk with stream_options)
            self._accumulate_chunk_usage(chunk)

            for chunk_choice in chunk.choices:
                # Collect logprobs if present
                chunk_logprobs = None
                if chunk_choice.logprobs and chunk_choice.logprobs.content:
                    chunk_logprobs = chunk_choice.logprobs.content
                    chat_response_logprobs.extend(chunk_logprobs)

                # Handle reasoning content if present.
                # reasoning_content comes from the typed wrapper
                # (OpenAIChatCompletionChunkWithReasoning) unwrapped above.
                if reasoning_content:
                    if reasoning_output_index is None:
                        reasoning_output_index = next_output_index
                        next_output_index += 1
                        self.sequence_number += 1
                        reasoning_added_event = OpenAIResponseObjectStreamResponseOutputItemAdded(
                            response_id=self.response_id,
                            item=OpenAIResponseOutputMessageReasoningItem(
                                id=reasoning_item_id, summary=[], content=[], status="in_progress"
                            ),
                            output_index=reasoning_output_index,
                            sequence_number=self.sequence_number,
                        )
                        if self.enable_guardrails:
                            pending_guardrail_events.append(reasoning_added_event)
                        else:
                            yield reasoning_added_event
                    async for event in self._handle_reasoning_content_chunk(
                        reasoning_content=reasoning_content,
                        reasoning_part_emitted=reasoning_part_emitted,
                        reasoning_content_index=reasoning_content_index,
                        reasoning_item_id=reasoning_item_id,
                        reasoning_output_index=reasoning_output_index,
                    ):
                        # Buffer reasoning events for guardrail check
                        if self.enable_guardrails:
                            pending_guardrail_events.append(event)
                        else:
                            yield event
                    reasoning_part_emitted = True
                    reasoning_text_accumulated.append(reasoning_content)
                    chars_since_last_check += len(reasoning_content)

                # Emit incremental text content as delta events
                if (chunk_choice.delta.content or chunk_choice.delta.refusal) and not message_index_assigned:
                    message_index_assigned = True
                    message_output_index = next_output_index
                    next_output_index += 1

                if chunk_choice.delta.content:
                    # Emit output_item.added for the message on first content
                    if not message_item_added_emitted:
                        message_item_added_emitted = True
                        self.sequence_number += 1
                        message_item = OpenAIResponseMessage(
                            id=message_item_id,
                            content=[],
                            role="assistant",
                            status="in_progress",
                        )
                        yield OpenAIResponseObjectStreamResponseOutputItemAdded(
                            response_id=self.response_id,
                            item=message_item,
                            output_index=message_output_index,
                            sequence_number=self.sequence_number,
                        )

                    # Emit content_part.added event for first text chunk
                    if not content_part_emitted:
                        content_part_emitted = True
                        self.sequence_number += 1
                        yield OpenAIResponseObjectStreamResponseContentPartAdded(
                            content_index=content_index,
                            response_id=self.response_id,
                            item_id=message_item_id,
                            output_index=message_output_index,
                            part=OpenAIResponseContentPartOutputText(
                                text="",  # Will be filled incrementally via text deltas
                                logprobs=[],
                            ),
                            sequence_number=self.sequence_number,
                        )
                    # Withhold citation markers (and any text that might still turn into
                    # one) from the delta stream, so it stays consistent with the cleaned
                    # text in content_part.done / output_item.done below. A marker split
                    # across chunk boundaries can cause this to yield nothing for a chunk.
                    cleaned_delta = citation_cleaner.feed(chunk_choice.delta.content)
                    if cleaned_delta:
                        self.sequence_number += 1

                        text_delta_event = OpenAIResponseObjectStreamResponseOutputTextDelta(
                            content_index=content_index,
                            delta=cleaned_delta,
                            item_id=message_item_id,
                            logprobs=chunk_logprobs if chunk_logprobs is not None else [],
                            output_index=message_output_index,
                            sequence_number=self.sequence_number,
                        )
                        # Buffer text delta events for guardrail check
                        if self.enable_guardrails:
                            pending_guardrail_events.append(text_delta_event)
                        else:
                            yield text_delta_event

                # Collect content for final response
                content_delta = chunk_choice.delta.content or ""
                chat_response_content.append(content_delta)
                chars_since_last_check += len(content_delta)
                if chunk_choice.finish_reason:
                    chunk_finish_reason = chunk_choice.finish_reason

                # Handle refusal content if present
                if chunk_choice.delta.refusal:
                    async for event in self._handle_refusal_content_chunk(
                        refusal_content=chunk_choice.delta.refusal,
                        refusal_part_emitted=refusal_part_emitted,
                        refusal_content_index=refusal_content_index,
                        message_item_id=message_item_id,
                        message_output_index=message_output_index,
                    ):
                        yield event
                    refusal_part_emitted = True
                    refusal_text_accumulated.append(chunk_choice.delta.refusal)

                # Aggregate tool call arguments across chunks
                if chunk_choice.delta.tool_calls:
                    for tool_call in chunk_choice.delta.tool_calls:
                        response_tool_call = chat_response_tool_calls.get(tool_call.index, None)
                        # Create new tool call entry if this is the first chunk for this index
                        if response_tool_call is None:
                            tool_call_dict: dict[str, Any] = tool_call.model_dump()
                            tool_call_dict.pop("type", None)
                            # Always start with empty arguments and accumulate non-empty deltas below.
                            # The final "{}" fallback is applied at the end of streaming.
                            if tool_call_dict.get("function"):
                                tool_call_dict["function"]["arguments"] = ""
                            response_tool_call = OpenAIChatCompletionToolCall(**tool_call_dict)
                            chat_response_tool_calls[tool_call.index] = response_tool_call
                            tool_call_item_ids[tool_call.index] = f"fc_{uuid.uuid4()}"
                        else:
                            if not response_tool_call.id and tool_call.id:
                                response_tool_call.id = tool_call.id
                            if (
                                response_tool_call.function
                                and not response_tool_call.function.name
                                and tool_call.function
                                and tool_call.function.name
                            ):
                                response_tool_call.function.name = tool_call.function.name

                        delta_arguments = (
                            tool_call.function.arguments if tool_call.function and tool_call.function.arguments else ""
                        )
                        if delta_arguments and response_tool_call.function is not None:
                            response_tool_call.function.arguments = (
                                response_tool_call.function.arguments or ""
                            ) + delta_arguments

                        # Only client-side function calls are announced during chunk streaming.
                        # Server-executed tools (MCP, web_search, file_search) and unrecognized
                        # calls in server-only loops either emit their own typed item later in
                        # _coordinate_tool_execution, become mcp_approval_request items, or are
                        # retried/skipped without producing a function_call output item.
                        if self._is_client_function_tool_call(response_tool_call):
                            tool_call_item_id = tool_call_item_ids[tool_call.index]
                            newly_announced = tool_call.index not in tool_call_output_indices
                            if newly_announced:
                                assert response_tool_call.function is not None
                                tool_call_output_indices[tool_call.index] = next_output_index
                                next_output_index += 1
                                call_name, call_namespace = self._function_call_identity(
                                    response_tool_call.function.name
                                )
                                function_call_item = OpenAIResponseOutputMessageFunctionToolCall(
                                    arguments="",  # Will be filled incrementally via delta events
                                    call_id=response_tool_call.id or "",
                                    name=call_name,
                                    id=tool_call_item_id,
                                    status="in_progress",
                                    namespace=call_namespace,
                                )
                                self.sequence_number += 1
                                yield OpenAIResponseObjectStreamResponseOutputItemAdded(
                                    response_id=self.response_id,
                                    item=function_call_item,
                                    output_index=tool_call_output_indices[tool_call.index],
                                    sequence_number=self.sequence_number,
                                )
                                for buffered_delta in tool_call_argument_deltas.get(tool_call.index, ()):
                                    self.sequence_number += 1
                                    yield OpenAIResponseObjectStreamResponseFunctionCallArgumentsDelta(
                                        delta=buffered_delta,
                                        item_id=tool_call_item_id,
                                        output_index=tool_call_output_indices[tool_call.index],
                                        sequence_number=self.sequence_number,
                                    )

                            if delta_arguments:
                                tool_call_argument_deltas.setdefault(tool_call.index, []).append(delta_arguments)
                                self.sequence_number += 1
                                yield OpenAIResponseObjectStreamResponseFunctionCallArgumentsDelta(
                                    delta=delta_arguments,
                                    item_id=tool_call_item_id,
                                    output_index=tool_call_output_indices[tool_call.index],
                                    sequence_number=self.sequence_number,
                                )
                        elif delta_arguments:
                            tool_call_argument_deltas.setdefault(tool_call.index, []).append(delta_arguments)

            # Batched output safety validation — reasoning text is included in moderation
            # checks because reasoning events are user-visible in the stream.
            guardrail_check_due = chars_since_last_check >= _GUARDRAIL_BATCH_CHARS
            if pending_guardrail_events and not any(chat_response_content):
                guardrail_check_due = True

            if self.enable_guardrails and guardrail_check_due:
                accumulated_text = "".join(chat_response_content + reasoning_text_accumulated)
                violation_message = await run_guardrails(
                    self.moderation_endpoint,
                    accumulated_text,
                    headers=self.moderation_headers,
                )
                if violation_message:
                    pending_guardrail_events.clear()
                    yield await self._create_refusal_response(violation_message)
                    self.violation_detected = True
                    return
                for event in pending_guardrail_events:
                    yield event
                pending_guardrail_events.clear()
                chars_since_last_check = 0

        # Final guardrail check on remaining buffered content
        if self.enable_guardrails and pending_guardrail_events:
            accumulated_text = "".join(chat_response_content + reasoning_text_accumulated)
            violation_message = await run_guardrails(
                self.moderation_endpoint,
                accumulated_text,
                headers=self.moderation_headers,
            )
            if violation_message:
                pending_guardrail_events.clear()
                yield await self._create_refusal_response(violation_message)
                self.violation_detected = True
                return
            for event in pending_guardrail_events:
                yield event
            pending_guardrail_events.clear()

        # Normalize empty tool call arguments and emit arguments.done for announced client function calls.
        for tool_call_index in sorted(chat_response_tool_calls.keys()):
            tool_call = chat_response_tool_calls[tool_call_index]
            # Ensure that arguments, if sent back to the inference provider, are not None
            if tool_call.function:
                tool_call.function.arguments = tool_call.function.arguments or "{}"

        for tool_call_index, output_index in sorted(tool_call_output_indices.items(), key=lambda entry: entry[1]):
            tool_call = chat_response_tool_calls[tool_call_index]
            tool_call_item_id = tool_call_item_ids[tool_call_index]
            final_arguments = tool_call.function.arguments or "{}" if tool_call.function else "{}"
            self.sequence_number += 1
            yield OpenAIResponseObjectStreamResponseFunctionCallArgumentsDone(
                arguments=final_arguments,
                item_id=tool_call_item_id,
                output_index=output_index,
                sequence_number=self.sequence_number,
            )

        # Emit content_part.done event if text content was streamed (before content gets cleared)
        if content_part_emitted:
            # Flush any text the citation cleaner was still withholding (e.g. a marker-like
            # sequence that never completed) so delta-reconstructed text catches up with
            # the cleaned text below before the round closes out. Guardrail buffering
            # doesn't apply here: the moderation check above already ran over the full raw
            # accumulated text, which includes whatever this flush contains.
            flushed_delta = citation_cleaner.flush()
            if flushed_delta:
                self.sequence_number += 1
                yield OpenAIResponseObjectStreamResponseOutputTextDelta(
                    content_index=content_index,
                    delta=flushed_delta,
                    item_id=message_item_id,
                    logprobs=[],
                    output_index=message_output_index,
                    sequence_number=self.sequence_number,
                )

            final_text = "".join(chat_response_content)
            part_annotations, part_clean_text = extract_citations_from_text(final_text, self.citation_files)
            self.sequence_number += 1
            yield OpenAIResponseObjectStreamResponseContentPartDone(
                content_index=content_index,
                response_id=self.response_id,
                item_id=message_item_id,
                output_index=message_output_index,
                part=OpenAIResponseContentPartOutputText(
                    text=part_clean_text,
                    annotations=list(part_annotations),
                    logprobs=[],
                ),
                sequence_number=self.sequence_number,
            )

        # Emit reasoning done events if reasoning content was streamed
        if reasoning_part_emitted:
            assert reasoning_output_index is not None
            async for event in self._emit_reasoning_done_events(
                reasoning_text_accumulated=reasoning_text_accumulated,
                reasoning_content_index=reasoning_content_index,
                reasoning_item_id=reasoning_item_id,
                reasoning_output_index=reasoning_output_index,
            ):
                yield event

        # Emit refusal done events if refusal content was streamed
        if refusal_part_emitted:
            async for event in self._emit_refusal_done_events(
                refusal_text_accumulated=refusal_text_accumulated,
                refusal_content_index=refusal_content_index,
                message_item_id=message_item_id,
                message_output_index=message_output_index,
            ):
                yield event

        # Text streamed before tool calls (a preamble such as "Let me check that.") stays a
        # message item, as in OpenAI's Responses API: its output_item.added was already sent,
        # so dropping it here would leave clients with an item that never completes.
        if message_item_added_emitted:
            content_parts = []
            if content_part_emitted:
                final_text = "".join(chat_response_content)
                final_annotations, final_clean_text = extract_citations_from_text(final_text, self.citation_files)
                content_parts.append(
                    OpenAIResponseOutputMessageContentOutputText(
                        text=final_clean_text,
                        annotations=list(final_annotations),
                        logprobs=chat_response_logprobs if chat_response_logprobs else [],
                    )
                )

            self.sequence_number += 1
            message_item = OpenAIResponseMessage(
                id=message_item_id,
                content=content_parts,
                role="assistant",
                status="completed",
            )
            yield OpenAIResponseObjectStreamResponseOutputItemDone(
                response_id=self.response_id,
                item=message_item,
                output_index=message_output_index,
                sequence_number=self.sequence_number,
            )

        yield ChatCompletionResult(
            response_id=chat_response_id,
            content=chat_response_content,
            tool_calls=chat_response_tool_calls,
            created=chunk_created,
            model=chunk_model,
            finish_reason=chunk_finish_reason,
            message_item_id=message_item_id,
            tool_call_item_ids=tool_call_item_ids,
            content_part_emitted=content_part_emitted,
            logprobs=chat_response_logprobs if chat_response_logprobs else None,
            service_tier=chunk_service_tier,
            reasoning_content="".join(reasoning_text_accumulated) if reasoning_text_accumulated else None,
            reasoning_item_id=reasoning_item_id if reasoning_output_index is not None else None,
            reasoning_output_index=reasoning_output_index,
            message_output_index=message_output_index if message_index_assigned else None,
            tool_call_output_indices=tool_call_output_indices,
            tool_call_argument_deltas=tool_call_argument_deltas,
        )

    def _is_client_function_tool_call(self, tool_call: OpenAIChatCompletionToolCall) -> bool:
        """Return True when a streamed tool call will surface as a client-side function_call output item."""
        if not self.ctx.response_tools or not tool_call.function or not tool_call.function.name:
            return False
        if is_function_tool_call(tool_call, self.ctx.response_tools):
            return True
        name = tool_call.function.name
        if name in _SERVER_SIDE_BUILTIN_TOOL_NAMES or name in self.mcp_tool_to_server:
            return False
        return any(t.type == "function" or (t.type == "namespace" and t.tools) for t in self.ctx.response_tools)

    def _match_tool_call_index(
        self,
        tool_call: OpenAIChatCompletionToolCall,
        completion_result_data: ChatCompletionResult,
        used_indices: set[int],
    ) -> tuple[int | None, str | None]:
        """Resolve a tool call back to its streamed chunk index and item_id."""
        for index in sorted(completion_result_data.tool_calls.keys()):
            if index in used_indices:
                continue
            response_tool_call = completion_result_data.tool_calls.get(index)
            if response_tool_call is None:
                continue
            same_name = (
                not response_tool_call.function
                or not tool_call.function
                or response_tool_call.function.name == tool_call.function.name
            )
            if response_tool_call.id == tool_call.id and same_name:
                used_indices.add(index)
                return index, completion_result_data.tool_call_item_ids.get(index)
        return None, None

    def _function_call_identity(self, name: str | None) -> tuple[str, str | None]:
        """Map a chat-layer tool name back to the (bare name, namespace) to emit.

        Namespaced tools reach the chat backend under a qualified name
        (namespace + delimiter + function name), so the call the model makes
        identifies the exact tool it picked, even when the same bare name is
        declared in several namespaces or also at the top level. Clients such
        as codex read the namespace back off the function_call output to route
        the call to the handler that owns the group.
        """
        if not name or not self.ctx.response_tools:
            return (name or "", None)
        return split_qualified_tool_name(name, self.ctx.response_tools)

    def _build_chat_completion(self, result: ChatCompletionResult) -> OpenAIChatCompletion:
        """Build OpenAIChatCompletion from ChatCompletionResult."""
        # Convert collected chunks to complete response
        tool_calls: list[OpenAIChatCompletionToolCall | OpenAIChatCompletionCustomToolCall] | None
        if result.tool_calls:
            tool_calls = [result.tool_calls[i] for i in sorted(result.tool_calls.keys())]
        else:
            tool_calls = None

        assistant_message = OpenAIChatCompletionResponseMessage(
            content=result.content_text,
            tool_calls=tool_calls,
        )
        return OpenAIChatCompletion(
            id=result.response_id,
            choices=[
                OpenAIChoice(
                    message=assistant_message,
                    finish_reason=result.finish_reason,
                    index=0,
                    logprobs=OpenAIChoiceLogprobs(content=result.logprobs) if result.logprobs else None,
                )
            ],
            created=result.created,
            model=result.model,
        )

    async def _coordinate_tool_execution(
        self,
        function_tool_calls: list,
        non_function_tool_calls: list,
        completion_result_data: ChatCompletionResult,
        output_messages: list[OpenAIResponseOutput],
        next_turn_messages: list,
        used_tool_call_indices: set[int] | None = None,
    ) -> AsyncIterator[OpenAIResponseObjectStream]:
        """Coordinate execution of both function and non-function tool calls."""
        matched_indices = used_tool_call_indices if used_tool_call_indices is not None else set()

        # Execute non-function tool calls
        for tool_call in non_function_tool_calls:
            # if total calls made to built-in and mcp tools exceed max_tool_calls
            # then create a tool response message indicating the call was skipped
            if self.max_tool_calls is not None and self.accumulated_builtin_tool_calls >= self.max_tool_calls:
                logger.info(
                    "Ignoring built-in and mcp tool call since reached the limit", max_tool_calls=self.max_tool_calls
                )
                skipped_call_message = OpenAIToolMessageParam(
                    content=f"Tool call skipped: maximum tool calls limit ({self.max_tool_calls}) reached.",
                    tool_call_id=tool_call.id,
                )
                next_turn_messages.append(skipped_call_message)
                continue

            tc_index, matching_item_id = self._match_tool_call_index(tool_call, completion_result_data, matched_indices)
            if not matching_item_id:
                matching_item_id = f"tc_{uuid.uuid4()}"

            item_output_index = len(output_messages)
            is_mcp_tool = bool(tool_call.function.name and tool_call.function.name in self.mcp_tool_to_server)
            if is_mcp_tool:
                item: OpenAIResponseOutput = OpenAIResponseOutputMessageMCPCall(
                    arguments="",
                    name=tool_call.function.name,
                    id=matching_item_id,
                    server_label=self.mcp_tool_to_server[tool_call.function.name].server_label,
                )
            elif tool_call.function.name == "web_search":
                item = OpenAIResponseOutputMessageWebSearchToolCall(
                    id=matching_item_id,
                    status="in_progress",
                )
            elif tool_call.function.name == "file_search":
                item = OpenAIResponseOutputMessageFileSearchToolCall(
                    id=matching_item_id,
                    status="in_progress",
                    queries=[tool_call.function.arguments or ""],
                )
            else:
                raise ValueError(f"Unsupported tool call: {tool_call.function.name}")

            self.sequence_number += 1
            yield OpenAIResponseObjectStreamResponseOutputItemAdded(
                response_id=self.response_id,
                item=item,
                output_index=item_output_index,
                sequence_number=self.sequence_number,
            )

            if is_mcp_tool:
                buffered_deltas = (
                    completion_result_data.tool_call_argument_deltas.get(tc_index, ()) if tc_index is not None else ()
                )
                for delta in buffered_deltas:
                    self.sequence_number += 1
                    yield OpenAIResponseObjectStreamResponseMcpCallArgumentsDelta(
                        delta=delta,
                        item_id=matching_item_id,
                        output_index=item_output_index,
                        sequence_number=self.sequence_number,
                    )
                self.sequence_number += 1
                yield OpenAIResponseObjectStreamResponseMcpCallArgumentsDone(
                    arguments=tool_call.function.arguments or "{}",
                    item_id=matching_item_id,
                    output_index=item_output_index,
                    sequence_number=self.sequence_number,
                )

            # Execute tool call with streaming
            tool_call_log = None
            tool_response_message = None
            async for result in self.tool_executor.execute_tool_call(
                tool_call,
                self.ctx,
                self.sequence_number,
                item_output_index,
                matching_item_id,
                self.mcp_tool_to_server,
            ):
                if result.stream_event:
                    # Forward streaming events
                    self.sequence_number = result.sequence_number
                    yield result.stream_event

                if result.final_output_message is not None:
                    tool_call_log = result.final_output_message
                    tool_response_message = result.final_input_message
                    self.sequence_number = result.sequence_number
                    if result.citation_files:
                        self.citation_files.update(result.citation_files)

            if tool_call_log:
                output_messages.append(tool_call_log)

                # Emit output_item.done event for completed non-function tool call
                if matching_item_id:
                    self.sequence_number += 1
                    yield OpenAIResponseObjectStreamResponseOutputItemDone(
                        response_id=self.response_id,
                        item=tool_call_log,
                        output_index=len(output_messages) - 1,
                        sequence_number=self.sequence_number,
                    )

            if tool_response_message:
                next_turn_messages.append(tool_response_message)

            # Track number of calls made to built-in and mcp tools
            self.accumulated_builtin_tool_calls += 1

        # Finalize any unannounced client-side function tool calls (announced calls were
        # already finalized in their in-stream announcement order above).
        for tool_call in function_tool_calls:
            tc_index, matching_item_id = self._match_tool_call_index(tool_call, completion_result_data, matched_indices)
            final_item_id = matching_item_id or f"fc_{uuid.uuid4()}"
            call_name, call_namespace = self._function_call_identity(tool_call.function.name)
            was_announced = tc_index is not None and tc_index in completion_result_data.tool_call_output_indices
            item_output_index = (
                completion_result_data.tool_call_output_indices[tc_index]
                if was_announced and tc_index is not None
                else len(output_messages)
            )
            if not was_announced:
                in_progress_item = OpenAIResponseOutputMessageFunctionToolCall(
                    arguments="",
                    call_id=tool_call.id or "",
                    name=call_name,
                    id=final_item_id,
                    status="in_progress",
                    namespace=call_namespace,
                )
                self.sequence_number += 1
                yield OpenAIResponseObjectStreamResponseOutputItemAdded(
                    response_id=self.response_id,
                    item=in_progress_item,
                    output_index=item_output_index,
                    sequence_number=self.sequence_number,
                )
                self.sequence_number += 1
                yield OpenAIResponseObjectStreamResponseFunctionCallArgumentsDone(
                    arguments=tool_call.function.arguments or "{}",
                    item_id=final_item_id,
                    output_index=item_output_index,
                    sequence_number=self.sequence_number,
                )

            function_call_item = OpenAIResponseOutputMessageFunctionToolCall(
                arguments=tool_call.function.arguments or "",
                call_id=tool_call.id,
                name=call_name,
                id=final_item_id,
                status="completed",
                namespace=call_namespace,
            )
            output_messages.append(function_call_item)

            # Emit output_item.done event for completed function call
            self.sequence_number += 1
            yield OpenAIResponseObjectStreamResponseOutputItemDone(
                response_id=self.response_id,
                item=function_call_item,
                output_index=len(output_messages) - 1,
                sequence_number=self.sequence_number,
            )

    async def _process_new_tools(
        self, tools: list[OpenAIResponseInputTool], output_messages: list[OpenAIResponseOutput]
    ) -> AsyncIterator[OpenAIResponseObjectStream]:
        """Process all tools and emit appropriate streaming events."""

        def make_openai_tool(tool_name: str, tool: ToolDef) -> ChatCompletionToolParam:
            return convert_tooldef_to_openai_tool(
                tool_name=tool_name,
                description=tool.description,
                input_schema=tool.input_schema,
            )  # type: ignore[return-value]  # Returns dict but ChatCompletionToolParam expects TypedDict

        # Initialize chat_tools if not already set
        if self.ctx.chat_tools is None:
            self.ctx.chat_tools = []

        for input_tool in tools:
            if input_tool.type == "function":
                self.ctx.chat_tools.append(convert_input_tool_to_chat_tool(input_tool))
            elif input_tool.type == "namespace":
                # Flatten the namespace's function tools under a qualified
                # name so same-named tools from different namespaces stay
                # distinguishable for the model and on the way back. The
                # namespace's model-facing description is merged into each
                # member's description.
                for function_tool in input_tool.tools:
                    qualified = qualified_namespace_tool_name(input_tool.name, function_tool.name)
                    description = merge_namespace_tool_description(input_tool.description, function_tool.description)
                    chat_tool = convert_input_tool_to_chat_tool(function_tool)
                    chat_tool["function"]["name"] = qualified
                    chat_tool["function"]["description"] = description
                    self.ctx.chat_tools.append(chat_tool)
            elif input_tool.type in WebSearchToolTypes:
                tool_name = "web_search"
                if self.tool_executor.web_search_api is None:
                    raise ValueError(f"Tool {tool_name} not found")
                # The default backend owns the model-facing tool definition
                tool = await self.tool_executor.web_search_api.tool_def(None)
                if not tool:
                    raise ValueError(f"Tool {tool_name} not found")
                self.ctx.chat_tools.append(make_openai_tool(tool_name, tool))
            elif input_tool.type == "file_search":
                tool_name = "file_search"
                file_search_tool_def = ToolDef(
                    name=tool_name,
                    description="Search files for relevant information",
                    input_schema={
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "The search query",
                            },
                        },
                        "required": ["query"],
                    },
                )
                self.ctx.chat_tools.append(make_openai_tool(tool_name, file_search_tool_def))
            elif input_tool.type == "mcp":
                async for stream_event in self._process_mcp_tool(input_tool, output_messages):
                    yield stream_event
            else:
                raise ValueError(f"OGX OpenAI Responses does not yet support tool type: {input_tool.type}")

    async def _process_mcp_tool(
        self, mcp_tool: OpenAIResponseInputToolMCP, output_messages: list[OpenAIResponseOutput]
    ) -> AsyncIterator[OpenAIResponseObjectStream]:
        """Process an MCP tool configuration and emit appropriate streaming events."""
        # Caller-supplied server_url is untrusted (SSRF). Connector-resolved URLs are admin-configured.
        caller_supplied_url = bool(mcp_tool.server_url)
        # Resolve connector_id to server_url if provided
        if self.connectors_api is not None:
            mcp_tool = await resolve_mcp_connector_id(mcp_tool, self.connectors_api)
        endpoint_pins: dict[str, list[str]] | None = None

        # Emit mcp_list_tools.in_progress
        self.sequence_number += 1
        yield OpenAIResponseObjectStreamResponseMcpListToolsInProgress(
            sequence_number=self.sequence_number,
        )
        try:
            # Parse allowed/never allowed tools
            always_allowed = None
            never_allowed = None
            if mcp_tool.allowed_tools:
                if isinstance(mcp_tool.allowed_tools, list):
                    always_allowed = mcp_tool.allowed_tools
                elif isinstance(mcp_tool.allowed_tools, AllowedToolsFilter):
                    # AllowedToolsFilter only has tool_names field (not allowed/disallowed)
                    always_allowed = mcp_tool.allowed_tools.tool_names

            # Call list_mcp_tools
            tool_defs = None
            list_id = f"mcp_list_{uuid.uuid4()}"

            # Get session manager from tool_executor if available (fix for #4452)
            session_manager = getattr(self.tool_executor, "mcp_session_manager", None)

            if not mcp_tool.server_url:
                raise ValueError(
                    f"Failed to list MCP tools for server '{mcp_tool.server_label}': server_url is not set"
                )

            if caller_supplied_url:
                # Validates the endpoint and returns pins routing the connection
                # to the validated address, so a DNS-rebinding swap cannot
                # redirect it (resolution happens right before connecting).
                endpoint_pins = validate_mcp_endpoint(mcp_tool.server_url)
            else:
                self.tool_executor.trusted_mcp_endpoints.add(mcp_tool.server_url)

            attributes = {
                "server_label": mcp_tool.server_label,
                "server_url": mcp_tool.server_url,
                "mcp_list_tools_id": list_id,
            }

            # TODO: follow semantic conventions for Open Telemetry tool spans
            # https://opentelemetry.io/docs/specs/semconv/gen-ai/gen-ai-spans/#execute-tool-span
            with tracer.start_as_current_span("list_mcp_tools", attributes=attributes):
                tool_defs = await list_mcp_tools(
                    endpoint=mcp_tool.server_url,
                    headers=mcp_tool.headers,
                    authorization=mcp_tool.authorization,
                    session_manager=session_manager,
                    endpoint_pins=endpoint_pins,
                )

            # Create the MCP list tools message
            mcp_list_message = OpenAIResponseOutputMessageMCPListTools(
                id=list_id,
                server_label=mcp_tool.server_label,
                tools=[],
            )

            # Process tools and update context
            for t in tool_defs.data:
                if never_allowed and t.name in never_allowed:
                    continue
                if not always_allowed or t.name in always_allowed:
                    # Add to chat tools for inference
                    openai_tool = convert_tooldef_to_chat_tool(t)
                    if self.ctx.chat_tools is None:
                        self.ctx.chat_tools = []
                    self.ctx.chat_tools.append(openai_tool)

                    # Add to MCP tool mapping
                    if t.name in self.mcp_tool_to_server:
                        raise ValueError(f"Duplicate tool name {t.name} found for server {mcp_tool.server_label}")
                    self.mcp_tool_to_server[t.name] = mcp_tool

                    # Add to reverse mapping for efficient server_label lookup
                    if mcp_tool.server_label not in self.server_label_to_tools:
                        self.server_label_to_tools[mcp_tool.server_label] = []
                    self.server_label_to_tools[mcp_tool.server_label].append(t.name)

                    # Add to MCP list message
                    mcp_list_message.tools.append(
                        MCPListToolsTool(
                            name=t.name,
                            description=t.description,
                            input_schema=t.input_schema
                            or {
                                "type": "object",
                                "properties": {},
                                "required": [],
                            },
                        )
                    )
            async for stream_event in self._add_mcp_list_tools(mcp_list_message, output_messages):
                yield stream_event

        except Exception as e:
            # TODO: Emit mcp_list_tools.failed event if needed
            logger.exception("Failed to list MCP tools", server_url=mcp_tool.server_url, error=str(e))
            raise

    def _validate_qualified_tool_names(self) -> None:
        """Reject tool declarations whose chat-layer names collide across tools.

        Namespaced functions reach the chat layer under a qualified name
        (namespace + delimiter + function name). A top-level function, or a
        member of another namespace, whose name equals one of those makes the
        chat-layer name map to two different tools, so calls cannot be routed
        back unambiguously and the request is rejected. Duplicate member names
        within a single namespace are allowed, matching the OpenAI API: the
        qualified name still maps to exactly one (name, namespace) pair and
        clients disambiguate overloads via the arguments.
        """
        top_level = {t.name for t in (self.ctx.response_tools or []) if t.type == "function"}
        seen_qualified: dict[str, str] = {}
        for t in self.ctx.response_tools or []:
            if t.type != "namespace":
                continue
            for f in t.tools:
                qualified = qualified_namespace_tool_name(t.name, f.name)
                if qualified in top_level:
                    raise InvalidParameterError(
                        "tools",
                        qualified,
                        "conflicts with a top-level function tool of the same name; "
                        "rename one so namespaced and top-level tools stay distinguishable",
                    )
                # A qualified name from another namespace always names a
                # distinct tool, so it is ambiguous. Duplicate members of the
                # same namespace share one (name, namespace) identity and are
                # allowed (overloads, matching the OpenAI API).
                other_ns = seen_qualified.get(qualified)
                if other_ns is not None and other_ns != t.name:
                    raise InvalidParameterError(
                        "tools",
                        qualified,
                        f"conflicts with a function tool in namespace '{other_ns}'",
                    )
                seen_qualified[qualified] = t.name

    async def _process_tools(
        self, output_messages: list[OpenAIResponseOutput]
    ) -> AsyncIterator[OpenAIResponseObjectStream]:
        # mcp_tool_to_server entries reused from a previous response may carry a
        # connector_id without a resolved server_url: connector resolution happens
        # in _process_mcp_tool, which is skipped when the previous listing is
        # reused. Resolve them here so tool invocations (e.g. resumed approval
        # calls) on this request can reach the server.
        if self.connectors_api is not None:
            resolved_url_by_connector: dict[str, str | None] = {}
            for tool_name, mcp_tool in self.mcp_tool_to_server.items():
                if mcp_tool.connector_id and not mcp_tool.server_url:
                    if mcp_tool.connector_id not in resolved_url_by_connector:
                        resolved_url_by_connector[mcp_tool.connector_id] = (
                            await resolve_mcp_connector_id(mcp_tool, self.connectors_api)
                        ).server_url
                    server_url = resolved_url_by_connector[mcp_tool.connector_id]
                    if server_url:
                        self.mcp_tool_to_server[tool_name] = mcp_tool.model_copy(update={"server_url": server_url})
                        # Connector-resolved endpoints are admin-configured
                        self.tool_executor.trusted_mcp_endpoints.add(server_url)
        # Handle all mcp tool lists from previous response that are still valid:
        # tool_context can be None when no tools are provided in the response request
        if self.ctx.tool_context:
            self._validate_qualified_tool_names()
            for tool in self.ctx.tool_context.previous_tool_listings:
                async for evt in self._reuse_mcp_list_tools(tool, output_messages):
                    yield evt
            # Process all remaining tools (including MCP tools) and emit streaming events
            if self.ctx.tool_context.tools_to_process:
                async for stream_event in self._process_new_tools(
                    self.ctx.tool_context.tools_to_process, output_messages
                ):
                    yield stream_event

    def _approval_required(self, tool_name: str) -> bool:
        if tool_name not in self.mcp_tool_to_server:
            return False
        mcp_server = self.mcp_tool_to_server[tool_name]
        if mcp_server.require_approval == "always":
            return True
        if mcp_server.require_approval == "never":
            return False
        if isinstance(mcp_server.require_approval, ApprovalFilter):
            if mcp_server.require_approval.always and tool_name in mcp_server.require_approval.always:
                return True
            if mcp_server.require_approval.never and tool_name in mcp_server.require_approval.never:
                return False
        return True

    async def _add_mcp_approval_request(
        self, tool_name: str, arguments: str, output_messages: list[OpenAIResponseOutput]
    ) -> AsyncIterator[OpenAIResponseObjectStream]:
        mcp_server = self.mcp_tool_to_server[tool_name]
        mcp_approval_request = OpenAIResponseMCPApprovalRequest(
            arguments=arguments,
            id=f"approval_{uuid.uuid4()}",
            name=tool_name,
            server_label=mcp_server.server_label,
        )
        output_messages.append(mcp_approval_request)

        self.sequence_number += 1
        yield OpenAIResponseObjectStreamResponseOutputItemAdded(
            response_id=self.response_id,
            item=mcp_approval_request,
            output_index=len(output_messages) - 1,
            sequence_number=self.sequence_number,
        )
        self.sequence_number += 1
        yield OpenAIResponseObjectStreamResponseOutputItemDone(
            response_id=self.response_id,
            item=mcp_approval_request,
            output_index=len(output_messages) - 1,
            sequence_number=self.sequence_number,
        )

    async def _add_mcp_list_tools(
        self, mcp_list_message: OpenAIResponseOutputMessageMCPListTools, output_messages: list[OpenAIResponseOutput]
    ) -> AsyncIterator[OpenAIResponseObjectStream]:
        # Add the MCP list message to output
        output_messages.append(mcp_list_message)

        # Emit output_item.added for the MCP list tools message
        self.sequence_number += 1
        yield OpenAIResponseObjectStreamResponseOutputItemAdded(
            response_id=self.response_id,
            item=OpenAIResponseOutputMessageMCPListTools(
                id=mcp_list_message.id,
                server_label=mcp_list_message.server_label,
                tools=[],
            ),
            output_index=len(output_messages) - 1,
            sequence_number=self.sequence_number,
        )
        # Emit mcp_list_tools.completed
        self.sequence_number += 1
        yield OpenAIResponseObjectStreamResponseMcpListToolsCompleted(
            sequence_number=self.sequence_number,
        )

        # Emit output_item.done for the MCP list tools message
        self.sequence_number += 1
        yield OpenAIResponseObjectStreamResponseOutputItemDone(
            response_id=self.response_id,
            item=mcp_list_message,
            output_index=len(output_messages) - 1,
            sequence_number=self.sequence_number,
        )

    async def _reuse_mcp_list_tools(
        self, original: OpenAIResponseOutputMessageMCPListTools, output_messages: list[OpenAIResponseOutput]
    ) -> AsyncIterator[OpenAIResponseObjectStream]:
        for t in original.tools:
            openai_tool = convert_tooldef_to_openai_tool(
                tool_name=t.name,
                description=t.description,
                input_schema=t.input_schema,
            )
            if self.ctx.chat_tools is None:
                self.ctx.chat_tools = []
            self.ctx.chat_tools.append(openai_tool)  # type: ignore[arg-type]  # Returns dict but ChatCompletionToolParam expects TypedDict

        mcp_list_message = OpenAIResponseOutputMessageMCPListTools(
            id=f"mcp_list_{uuid.uuid4()}",
            server_label=original.server_label,
            tools=original.tools,
        )

        async for stream_event in self._add_mcp_list_tools(mcp_list_message, output_messages):
            yield stream_event


async def _process_tool_choice(
    chat_tools: list[ChatCompletionToolParam],
    tool_choice: OpenAIResponseInputToolChoice,
    server_label_to_tools: dict[str, list[str]],
    response_tools: list[OpenAIResponseInputTool] | None = None,
) -> str | OpenAIChatCompletionToolChoice | None:
    """Process and validate the OpenAI Responses tool choice and return the appropriate chat completion tool choice object.

    :param chat_tools: The list of chat tools to enforce tool choice against.
    :param tool_choice: The OpenAI Responses tool choice to process.
    :param server_label_to_tools: A dictionary mapping server labels to the list of tools available on that server.
    :param response_tools: The original request tools, used to resolve bare
        names of namespaced functions to their qualified chat-layer names.
    :return: The appropriate chat completion tool choice object.
    """

    # retrieve all function tool names from the chat tools
    # Note: chat_tools contains dicts, not objects
    chat_tool_names = [tool["function"]["name"] for tool in chat_tools if tool["type"] == "function"]

    def to_chat_tool_name(name: str) -> str:
        # Clients reference namespaced functions by bare name; the chat layer
        # knows them by qualified name. A top-level function of the same bare
        # name wins; a name shared by several namespaces cannot be resolved
        # and is left bare (no enforcement rather than the wrong tool).
        if not name:
            return name
        if any(t.type == "function" and t.name == name for t in response_tools or []):
            return name
        matches = [t for t in response_tools or [] if t.type == "namespace" and any(f.name == name for f in t.tools)]
        if len(matches) == 1:
            return qualified_namespace_tool_name(matches[0].name, name)
        return name

    if isinstance(tool_choice, OpenAIResponseInputToolChoiceMode):
        if tool_choice.value == "required":
            if len(chat_tool_names) == 0:
                return None

            # add all function tools to the allowed tools list and set mode to required
            return OpenAIChatCompletionToolChoiceAllowedTools(
                tools=[{"type": "function", "function": {"name": tool}} for tool in chat_tool_names],
                mode="required",
            )
        # return other modes as is
        return tool_choice.value

    elif isinstance(tool_choice, OpenAIResponseInputToolChoiceAllowedTools):
        # ensure that specified tool choices are available in the chat tools, if not, remove them from the list
        final_tools: list[dict[str, Any]] = []
        for tool in tool_choice.tools:
            match tool.get("type"):
                case "function":
                    final_tools.append(
                        {"type": "function", "function": {"name": to_chat_tool_name(tool.get("name") or "")}}
                    )
                case "custom":
                    final_tools.append({"type": "custom", "custom": {"name": tool.get("name")}})
                case "mcp":
                    mcp_tools = convert_mcp_tool_choice(
                        chat_tool_names, tool.get("server_label"), server_label_to_tools, None
                    )
                    # convert_mcp_tool_choice can return a dict, list, or None
                    if isinstance(mcp_tools, list):
                        final_tools.extend(mcp_tools)
                    elif isinstance(mcp_tools, dict):
                        final_tools.append(mcp_tools)
                    # Skip if None or empty
                case "file_search":
                    final_tools.append({"type": "function", "function": {"name": "file_search"}})
                case _ if tool["type"] in WebSearchToolTypes:
                    final_tools.append({"type": "function", "function": {"name": "web_search"}})
                case _:
                    logger.warning("Unsupported tool type, skipping tool choice enforcement", tool_type=tool["type"])
                    continue

        return OpenAIChatCompletionToolChoiceAllowedTools(
            tools=final_tools,
            mode=tool_choice.mode,
        )

    else:
        # Handle specific tool choice by type
        # Each case validates the tool exists in chat_tools before returning
        match tool_choice:
            case OpenAIResponseInputToolChoiceCustomTool():
                if tool_choice.name and tool_choice.name not in chat_tool_names:
                    logger.warning("Tool not found in chat tools", tool_name=tool_choice.name)
                    return None
                return OpenAIChatCompletionToolChoiceCustomTool(name=tool_choice.name)

            case OpenAIResponseInputToolChoiceFunctionTool():
                resolved_name = to_chat_tool_name(tool_choice.name) if tool_choice.name else tool_choice.name
                if resolved_name and resolved_name not in chat_tool_names:
                    logger.warning("Tool not found in chat tools", tool_name=tool_choice.name)
                    return None
                return OpenAIChatCompletionToolChoiceFunctionTool(name=resolved_name)

            case OpenAIResponseInputToolChoiceFileSearch():
                if "file_search" not in chat_tool_names:
                    logger.warning("Tool file_search not found in chat tools")
                    return None
                return OpenAIChatCompletionToolChoiceFunctionTool(name="file_search")

            case OpenAIResponseInputToolChoiceWebSearch():
                if "web_search" not in chat_tool_names:
                    logger.warning("Tool web_search not found in chat tools")
                    return None
                return OpenAIChatCompletionToolChoiceFunctionTool(name="web_search")

            case OpenAIResponseInputToolChoiceMCPTool():
                mcp_result = convert_mcp_tool_choice(
                    chat_tool_names,
                    tool_choice.server_label,
                    server_label_to_tools,
                    tool_choice.name,
                )
                if isinstance(mcp_result, dict):
                    # for single tool choice, return as function tool choice
                    function_info = mcp_result["function"]
                    if not isinstance(function_info, dict):
                        return None
                    return OpenAIChatCompletionToolChoiceFunctionTool(name=function_info["name"])
                elif isinstance(mcp_result, list):
                    # for multiple tool choices, return as allowed tools
                    return OpenAIChatCompletionToolChoiceAllowedTools(
                        tools=mcp_result,
                        mode="required",
                    )
                return None


async def resolve_mcp_connector_id(
    mcp_tool: OpenAIResponseInputToolMCP,
    connectors_api: Connectors,
) -> OpenAIResponseInputToolMCP:
    """Resolve connector_id to server_url for an MCP tool.

    If the mcp_tool has a connector_id but no server_url, this function
    looks up the connector and populates the server_url from it.

    Args:
        mcp_tool: The MCP tool configuration to resolve
        connectors_api: The connectors API for looking up connectors

    Returns:
        The mcp_tool with server_url populated (may be same instance if already set)
    """
    if mcp_tool.connector_id and not mcp_tool.server_url:
        # get_connector pings the MCP server to read its name/version, so the
        # tool's authorization must travel with the lookup or authenticated
        # connectors fail with 401 before the request is processed.
        connector = await connectors_api.get_connector(
            GetConnectorRequest(connector_id=mcp_tool.connector_id),
            authorization=mcp_tool.authorization,
        )
        return mcp_tool.model_copy(update={"server_url": connector.url})
    return mcp_tool
