# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""Anthropic Messages to/from OpenAI Chat Completions translation utilities.

Shared by:
- OpenAIMixin (default translation implementation)
- Native passthrough providers (Ollama, vLLM) for SSE event parsing
"""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator
from typing import Any, Literal

import httpx2

from ogx.log import get_logger
from ogx.providers.utils.inference.openai_compat import (
    ToolCallArgumentsStreamFilter,
    normalize_tool_call_arguments,
)
from ogx.providers.utils.inference.stream_utils import close_async_stream
from ogx_api import (
    OpenAIChatCompletion,
    OpenAIChatCompletionChunk,
    OpenAIChatCompletionRequestWithExtraBody,
)
from ogx_api.messages.models import (
    AnthropicBase64ImageSource,
    AnthropicContentBlock,
    AnthropicCreateMessageRequest,
    AnthropicCustomToolDef,
    AnthropicImageBlock,
    AnthropicMessage,
    AnthropicMessageResponse,
    AnthropicRedactedThinkingBlock,
    AnthropicStreamEvent,
    AnthropicTextBlock,
    AnthropicThinkingBlock,
    AnthropicThinkingConfig,
    AnthropicTool,
    AnthropicToolResultBlock,
    AnthropicToolUseBlock,
    AnthropicURLImageSource,
    AnthropicUsage,
    ContentBlockDeltaEvent,
    ContentBlockStartEvent,
    ContentBlockStopEvent,
    ErrorStreamEvent,
    MessageDeltaEvent,
    MessageStartEvent,
    MessageStopEvent,
    PingEvent,
    _AnthropicErrorDetail,
    _InputJsonDelta,
    _MessageDelta,
    _SignatureDelta,
    _TextDelta,
    _ThinkingDelta,
    _ToolChoiceTool,
)

logger = get_logger(name=__name__, category="providers::utils")

# Anthropic's thinking budget (max thinking tokens) mapped onto OpenAI's coarser reasoning
# effort. Claude Code's budgets are 4000 ("think"), 10000 ("think hard") and 31999 ("ultrathink").
_LOW_EFFORT_MAX_BUDGET_TOKENS = 2048
_MEDIUM_EFFORT_MAX_BUDGET_TOKENS = 8192

# Maps OpenAI finish_reason -> Anthropic stop_reason
_FINISH_TO_STOP_REASON = {
    "stop": "end_turn",
    "tool_calls": "tool_use",
    "length": "max_tokens",
    "content_filter": "refusal",
}


def _image_source_to_url(source: AnthropicBase64ImageSource | AnthropicURLImageSource) -> str:
    if isinstance(source, AnthropicBase64ImageSource):
        return f"data:{source.media_type};base64,{source.data}"
    return source.url


def convert_messages_to_openai(
    system: str | list[AnthropicTextBlock] | None,
    messages: list[AnthropicMessage],
) -> list[dict[str, Any]]:
    openai_messages: list[dict[str, Any]] = []

    if system is not None:
        if isinstance(system, str):
            system_text = system
        else:
            system_text = "\n".join(block.text for block in system)
        openai_messages.append({"role": "system", "content": system_text})

    for msg in messages:
        openai_messages.extend(convert_single_message(msg))

    return openai_messages


def convert_single_message(msg: AnthropicMessage) -> list[dict[str, Any]]:
    """Convert a single Anthropic message to one or more OpenAI messages.

    A single Anthropic user message with tool_result blocks may need to be
    split into multiple OpenAI messages (tool messages).
    """
    if isinstance(msg.content, str):
        return [{"role": msg.role, "content": msg.content}]

    if msg.role == "assistant":
        return [convert_assistant_message(msg.content)]

    if msg.role == "system":
        system_text = "\n".join(block.text for block in msg.content if isinstance(block, AnthropicTextBlock))
        return [{"role": "system", "content": system_text}]

    # User message: may contain text and/or tool_result blocks. Anthropic only
    # recommends putting tool_result blocks first, so they can appear after the
    # user's own text. OpenAI is stricter: a tool message must follow the
    # assistant message that requested the call, or another tool message. So the
    # tool messages are emitted first here whatever order the blocks arrived in,
    # and the rest of the turn follows as one user message.
    tool_messages: list[dict[str, Any]] = []
    content_parts: list[dict[str, Any]] = []

    for block in msg.content:
        if isinstance(block, AnthropicToolResultBlock):
            tool_content = block.content
            if isinstance(tool_content, list):
                text_pieces = []
                for b in tool_content:
                    if isinstance(b, AnthropicTextBlock):
                        text_pieces.append(b.text)
                    elif isinstance(b, AnthropicImageBlock):
                        # OpenAI tool messages only support text content, so image
                        # blocks from tool results are promoted to the user message.
                        content_parts.append(
                            {"type": "image_url", "image_url": {"url": _image_source_to_url(b.source)}}
                        )
                tool_content = "\n".join(text_pieces)
            tool_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": block.tool_use_id,
                    "content": tool_content,
                }
            )
        elif isinstance(block, AnthropicTextBlock):
            content_parts.append({"type": "text", "text": block.text})
        elif isinstance(block, AnthropicImageBlock):
            content_parts.append({"type": "image_url", "image_url": {"url": _image_source_to_url(block.source)}})

    result: list[dict[str, Any]] = tool_messages
    if content_parts:
        if len(content_parts) == 1 and content_parts[0].get("type") == "text":
            user_content: str | list[dict[str, Any]] = content_parts[0]["text"]
        else:
            user_content = content_parts
        result.append({"role": "user", "content": user_content})

    return result if result else [{"role": "user", "content": ""}]


def convert_assistant_message(content: list[AnthropicContentBlock]) -> dict[str, Any]:
    """Convert an assistant message with content blocks to OpenAI format."""
    text_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []

    for block in content:
        if isinstance(block, AnthropicTextBlock):
            text_parts.append(block.text)
        elif isinstance(block, AnthropicToolUseBlock):
            tool_calls.append(
                {
                    "id": block.id,
                    "type": "function",
                    "function": {
                        "name": block.name,
                        "arguments": json.dumps(block.input),
                    },
                }
            )

    msg: dict[str, Any] = {"role": "assistant"}
    if text_parts:
        msg["content"] = "\n".join(text_parts)
    if tool_calls:
        msg["tool_calls"] = tool_calls

    return msg


def convert_tools_to_openai(tools: list[AnthropicTool]) -> list[dict[str, Any]] | None:
    result = []
    for tool in tools:
        if not isinstance(tool, AnthropicCustomToolDef):
            logger.debug("Dropping server-side tool in translation mode", tool_type=tool.type)
            continue
        result.append(
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description or "",
                    "parameters": tool.input_schema,
                },
            }
        )
    return result or None


def convert_tool_choice_to_openai(tool_choice: Any) -> Any:
    if isinstance(tool_choice, _ToolChoiceTool):
        return {"type": "function", "function": {"name": tool_choice.name}}

    tc_type = tool_choice.type if hasattr(tool_choice, "type") else str(tool_choice)
    if tc_type == "any":
        return "required"
    if tc_type == "none":
        return "none"
    return "auto"


def is_thinking_requested(thinking: AnthropicThinkingConfig | None) -> bool:
    """Whether the request asks for extended thinking (``enabled`` or ``adaptive``)."""
    return thinking is not None and thinking.type in ("enabled", "adaptive")


def thinking_to_reasoning_effort(thinking: AnthropicThinkingConfig) -> Literal["none", "low", "medium", "high"] | None:
    """Map an Anthropic thinking config to an OpenAI ``reasoning_effort``.

    ``disabled`` maps to ``none`` (an explicit off on the wire). ``enabled`` is sized by
    ``budget_tokens`` (medium when absent). ``adaptive`` lets the model decide how much to
    think, so it maps to no explicit effort and the backend's own default applies. Returns
    None when no effort should be sent.
    """
    if thinking.type == "disabled":
        return "none"
    if thinking.type != "enabled":
        return None
    budget = thinking.budget_tokens
    if budget is None:
        return "medium"
    if budget <= _LOW_EFFORT_MAX_BUDGET_TOKENS:
        return "low"
    if budget <= _MEDIUM_EFFORT_MAX_BUDGET_TOKENS:
        return "medium"
    return "high"


def _reasoning_text(obj: Any) -> str | None:
    """Reasoning text a backend attached to a message or streaming delta, if any.

    OpenAI-compatible servers disagree on the field name: vLLM and DeepSeek use
    ``reasoning_content``, newer vLLM and Ollama use ``reasoning``.
    """
    return getattr(obj, "reasoning_content", None) or getattr(obj, "reasoning", None) or None


def has_cache_control(request: AnthropicCreateMessageRequest) -> bool:
    """Check whether the Anthropic request specifies any prompt cache_control breakpoints."""
    if request.system and not isinstance(request.system, str):
        if any(getattr(block, "cache_control", None) is not None for block in request.system):
            return True

    for msg in request.messages:
        if not isinstance(msg.content, str):
            if any(getattr(block, "cache_control", None) is not None for block in msg.content):
                return True

    if request.tools:
        if any(getattr(tool, "cache_control", None) is not None for tool in request.tools):
            return True

    return False


def anthropic_request_to_openai(
    request: AnthropicCreateMessageRequest, *, reasoning_capable: bool = False
) -> OpenAIChatCompletionRequestWithExtraBody:
    """Convert an Anthropic CreateMessage request to OpenAI chat completion params.

    ``thinking`` (enabled or adaptive) is mapped to ``reasoning_effort`` when the target
    model is ``reasoning_capable`` and rejected otherwise, rather than silently dropped.

    Streaming requests set ``stream_options.include_usage`` so the backend sends the
    final usage chunk: Anthropic streams always report usage in ``message_delta``, but
    OpenAI-compatible backends skip it unless asked. Backends that reject the parameter
    drop it in their adapter's request sanitization.
    """
    if has_cache_control(request):
        logger.warning(
            "Anthropic request specified cache_control breakpoints, but translation to OpenAI "
            "chat completions does not preserve prompt cache control for model '%s'",
            request.model,
        )

    thinking = request.thinking
    reasoning_effort: Literal["none", "low", "medium", "high"] | None = None
    if thinking is not None:
        if is_thinking_requested(thinking):
            if not reasoning_capable:
                raise ValueError(
                    "Failed to process thinking request: extended thinking requires a native "
                    "Anthropic-compatible provider or a reasoning-capable model, and model "
                    f"'{request.model}' is not known to support reasoning"
                )
            reasoning_effort = thinking_to_reasoning_effort(thinking)
        elif reasoning_capable:
            # thinking.type is "disabled" here: the explicit off must reach the
            # wire, or a backend that thinks by default ignores the client's
            # request. Non-reasoning models do not think anyway (and would
            # reject the parameter), so the off is dropped for them.
            reasoning_effort = thinking_to_reasoning_effort(thinking)

    messages = convert_messages_to_openai(request.system, request.messages)
    tools = convert_tools_to_openai(request.tools) if request.tools else None
    tool_choice = convert_tool_choice_to_openai(request.tool_choice) if tools and request.tool_choice else None

    parallel_tool_calls: bool | None = None
    if request.tool_choice and getattr(request.tool_choice, "disable_parallel_tool_use", False):
        parallel_tool_calls = False

    extra_body: dict[str, Any] = {}
    if request.top_k is not None:
        extra_body["top_k"] = request.top_k

    stream_options: dict[str, Any] | None = None
    if request.stream:
        stream_options = {"include_usage": True}

    return OpenAIChatCompletionRequestWithExtraBody(
        model=request.model,
        messages=messages,  # type: ignore[arg-type]
        max_tokens=request.max_tokens,
        temperature=request.temperature,
        top_p=request.top_p,
        stop=request.stop_sequences,
        tools=tools,
        tool_choice=tool_choice,
        parallel_tool_calls=parallel_tool_calls,
        stream=request.stream or False,
        stream_options=stream_options,
        service_tier=request.service_tier,  # type: ignore[arg-type]
        reasoning_effort=reasoning_effort,
        **(extra_body or {}),
    )


def openai_response_to_anthropic(
    response: OpenAIChatCompletion, request_model: str, *, include_thinking: bool = False
) -> AnthropicMessageResponse:
    """Convert an OpenAI ChatCompletion response to Anthropic message format.

    With ``include_thinking`` (the request enabled thinking), reasoning text the backend
    returned becomes a leading ``thinking`` block. Without it, reasoning is dropped as
    Anthropic clients do not expect thinking blocks they did not ask for.
    """
    content: list[AnthropicContentBlock] = []

    if response.choices:
        choice = response.choices[0]
        message = choice.message

        reasoning = _reasoning_text(message) if include_thinking and message else None
        if reasoning:
            # Anthropic clients require a signature field; there is nothing to sign here.
            content.append(AnthropicThinkingBlock(thinking=reasoning, signature=""))

        if message and message.content:
            content.append(AnthropicTextBlock(text=message.content))

        if message and message.tool_calls:
            for tc in message.tool_calls:
                if not hasattr(tc, "function") or tc.function is None:
                    continue
                tool_input = normalize_tool_call_arguments(tc.function.arguments, tool_name=tc.function.name or "")

                content.append(
                    AnthropicToolUseBlock(
                        id=tc.id or f"toolu_{uuid.uuid4().hex[:24]}",
                        name=tc.function.name or "",
                        input=tool_input,
                    )
                )

        finish_reason = choice.finish_reason or "stop"
        stop_reason = _FINISH_TO_STOP_REASON.get(finish_reason, "end_turn")
    else:
        stop_reason = "end_turn"

    usage = AnthropicUsage()
    if response.usage:
        cache_read = None
        cache_creation = None
        if response.usage.prompt_tokens_details:
            cached = getattr(response.usage.prompt_tokens_details, "cached_tokens", None)
            if isinstance(cached, int):
                cache_read = cached
            for attr in ("cache_creation_tokens", "cache_write_tokens"):
                val = getattr(response.usage.prompt_tokens_details, attr, None)
                if isinstance(val, int):
                    cache_creation = val
                    break

        # OpenAI's prompt_tokens includes cached tokens; Anthropic's input_tokens
        # excludes them (total input = input_tokens + cache_read + cache_creation),
        # so the cached portion must be subtracted or consumers count it twice.
        usage = AnthropicUsage(
            input_tokens=max((response.usage.prompt_tokens or 0) - (cache_read or 0) - (cache_creation or 0), 0),
            output_tokens=response.usage.completion_tokens or 0,
            cache_read_input_tokens=cache_read,
            cache_creation_input_tokens=cache_creation,
        )

    return AnthropicMessageResponse(
        id=f"msg_{uuid.uuid4().hex[:24]}",
        content=content,
        model=request_model,
        stop_reason=stop_reason,
        usage=usage,
    )


async def _translate_openai_stream_events(
    openai_stream: AsyncIterator[OpenAIChatCompletionChunk],
    request_model: str,
    include_thinking: bool = False,
) -> AsyncIterator[AnthropicStreamEvent]:
    """Translate OpenAI streaming chunks to Anthropic streaming events."""

    yield MessageStartEvent(
        message=AnthropicMessageResponse(
            id=f"msg_{uuid.uuid4().hex[:24]}",
            content=[],
            model=request_model,
            stop_reason=None,
            usage=AnthropicUsage(input_tokens=0, output_tokens=0),
        ),
    )
    yield PingEvent()

    content_block_index = 0
    # The single text or thinking block currently open. Tool blocks are tracked separately.
    open_block: Literal["text", "thinking"] | None = None
    in_tool_blocks: dict[int, bool] = {}
    tool_call_index_to_block_index: dict[int, int] = {}
    tool_call_arg_filters: dict[int, ToolCallArgumentsStreamFilter] = {}
    output_tokens = 0
    input_tokens = 0
    cache_read_tokens: int | None = None
    cache_creation_tokens: int | None = None
    stop_reason = "end_turn"

    try:
        async for chunk in openai_stream:
            if not chunk.choices:
                if chunk.usage:
                    input_tokens = chunk.usage.prompt_tokens or 0
                    output_tokens = chunk.usage.completion_tokens or 0
                    if chunk.usage.prompt_tokens_details:
                        cached = getattr(chunk.usage.prompt_tokens_details, "cached_tokens", None)
                        if isinstance(cached, int):
                            cache_read_tokens = cached
                        for attr in ("cache_creation_tokens", "cache_write_tokens"):
                            val = getattr(chunk.usage.prompt_tokens_details, attr, None)
                            if isinstance(val, int):
                                cache_creation_tokens = val
                                break
                continue

            choice = chunk.choices[0]
            delta = choice.delta

            reasoning = _reasoning_text(delta) if include_thinking and delta else None
            if reasoning:
                if open_block == "text":
                    yield ContentBlockStopEvent(index=content_block_index)
                    yield PingEvent()
                    content_block_index += 1
                    open_block = None
                if open_block is None:
                    yield ContentBlockStartEvent(
                        index=content_block_index,
                        # Anthropic clients require a signature field; there is nothing to sign here.
                        content_block=AnthropicThinkingBlock(thinking="", signature=""),
                    )
                    open_block = "thinking"
                yield ContentBlockDeltaEvent(
                    index=content_block_index,
                    delta=_ThinkingDelta(thinking=reasoning),
                )

            if delta and delta.content:
                if open_block == "thinking":
                    yield ContentBlockStopEvent(index=content_block_index)
                    yield PingEvent()
                    content_block_index += 1
                    open_block = None
                if open_block is None:
                    yield ContentBlockStartEvent(
                        index=content_block_index,
                        content_block=AnthropicTextBlock(text=""),
                    )
                    open_block = "text"

                yield ContentBlockDeltaEvent(
                    index=content_block_index,
                    delta=_TextDelta(text=delta.content),
                )

            if delta and delta.tool_calls:
                for tc_delta in delta.tool_calls:
                    tc_idx = tc_delta.index if tc_delta.index is not None else 0

                    if tc_idx not in in_tool_blocks:
                        if open_block is not None:
                            yield ContentBlockStopEvent(index=content_block_index)
                            yield PingEvent()
                            content_block_index += 1
                            open_block = None

                        in_tool_blocks[tc_idx] = True
                        tool_call_index_to_block_index[tc_idx] = content_block_index
                        tool_name = tc_delta.function.name if tc_delta.function and tc_delta.function.name else ""
                        tool_call_arg_filters[tc_idx] = ToolCallArgumentsStreamFilter(tool_name)

                        yield ContentBlockStartEvent(
                            index=content_block_index,
                            content_block=AnthropicToolUseBlock(
                                id=tc_delta.id or f"toolu_{uuid.uuid4().hex[:24]}",
                                name=tool_name,
                                input={},
                            ),
                        )
                        content_block_index += 1

                    if tc_delta.function and tc_delta.function.arguments:
                        block_idx = tool_call_index_to_block_index[tc_idx]
                        # Keeps tool_use.input an object, as on Anthropic's real API, without
                        # buffering the whole argument string -- see ToolCallArgumentsStreamFilter.
                        to_forward = tool_call_arg_filters[tc_idx].feed(tc_delta.function.arguments)
                        if to_forward is not None:
                            yield ContentBlockDeltaEvent(
                                index=block_idx,
                                delta=_InputJsonDelta(partial_json=to_forward),
                            )

            if choice.finish_reason:
                stop_reason = _FINISH_TO_STOP_REASON.get(choice.finish_reason, "end_turn")

            if chunk.usage:
                input_tokens = chunk.usage.prompt_tokens or 0
                output_tokens = chunk.usage.completion_tokens or 0
                if chunk.usage.prompt_tokens_details:
                    cached = getattr(chunk.usage.prompt_tokens_details, "cached_tokens", None)
                    if isinstance(cached, int):
                        cache_read_tokens = cached
                    for attr in ("cache_creation_tokens", "cache_write_tokens"):
                        val = getattr(chunk.usage.prompt_tokens_details, attr, None)
                        if isinstance(val, int):
                            cache_creation_tokens = val
                            break
    except Exception:
        logger.exception("Failed to stream translation response")
        yield ErrorStreamEvent(
            error=_AnthropicErrorDetail(type="api_error", message="Internal server error"),
        )
        return

    # Close any open blocks
    if open_block is not None:
        yield ContentBlockStopEvent(index=content_block_index)
        yield PingEvent()

    for tc_idx, block_idx in tool_call_index_to_block_index.items():
        # A tool call whose arguments never produced a non-whitespace character (e.g.
        # truly empty arguments) never got a chance to decide; close it out as {},
        # matching normalize_tool_call_arguments' own empty-arguments case.
        trailing = tool_call_arg_filters[tc_idx].finalize()
        if trailing is not None:
            yield ContentBlockDeltaEvent(index=block_idx, delta=_InputJsonDelta(partial_json=trailing))
        yield ContentBlockStopEvent(index=block_idx)
        yield PingEvent()

    # OpenAI's finish_reason does not report which stop string matched, so
    # stop_sequence cannot be recovered through the translation path and stays None.
    yield MessageDeltaEvent(
        delta=_MessageDelta(stop_reason=stop_reason),
        usage=AnthropicUsage(
            # Same convention translation as the non-streaming path: Anthropic's
            # input_tokens excludes the cached portion of OpenAI's prompt_tokens.
            input_tokens=max(input_tokens - (cache_read_tokens or 0) - (cache_creation_tokens or 0), 0),
            output_tokens=output_tokens,
            cache_read_input_tokens=cache_read_tokens,
            cache_creation_input_tokens=cache_creation_tokens,
        ),
    )
    yield MessageStopEvent()


async def openai_stream_to_anthropic(
    openai_stream: AsyncIterator[OpenAIChatCompletionChunk],
    request_model: str,
    *,
    include_thinking: bool = False,
) -> AsyncIterator[AnthropicStreamEvent]:
    """Translate OpenAI streaming chunks to Anthropic streaming events.

    With ``include_thinking``, reasoning deltas become ``thinking`` content blocks.

    ``stop_sequence`` is always ``None`` on this path: OpenAI's ``finish_reason``
    does not report which stop string matched, so it cannot be recovered.

    Always closes the upstream stream, including when the consumer abandons
    the translation mid-stream.
    """
    try:
        async for event in _translate_openai_stream_events(openai_stream, request_model, include_thinking):
            yield event
    finally:
        await close_async_stream(openai_stream)


def parse_anthropic_sse_event(event_type: str, data: dict[str, Any]) -> AnthropicStreamEvent | None:
    """Parse an Anthropic SSE event from its type and data."""
    if event_type == "message_start":
        return MessageStartEvent(message=AnthropicMessageResponse(**data["message"]))
    if event_type == "content_block_start":
        block_data = data["content_block"]
        content_block: (
            AnthropicTextBlock | AnthropicToolUseBlock | AnthropicThinkingBlock | AnthropicRedactedThinkingBlock
        )
        block_type = block_data.get("type")
        if block_type == "tool_use":
            content_block = AnthropicToolUseBlock(**block_data)
        elif block_type == "thinking":
            content_block = AnthropicThinkingBlock(**block_data)
        elif block_type == "redacted_thinking":
            content_block = AnthropicRedactedThinkingBlock(**block_data)
        else:
            content_block = AnthropicTextBlock(**block_data)
        return ContentBlockStartEvent(index=data["index"], content_block=content_block)
    if event_type == "content_block_delta":
        delta_data = data["delta"]
        delta_type = delta_data.get("type")
        delta: _TextDelta | _InputJsonDelta | _ThinkingDelta | _SignatureDelta
        if delta_type == "text_delta":
            delta = _TextDelta(text=delta_data["text"])
        elif delta_type == "input_json_delta":
            delta = _InputJsonDelta(partial_json=delta_data["partial_json"])
        elif delta_type == "thinking_delta":
            delta = _ThinkingDelta(thinking=delta_data["thinking"])
        elif delta_type == "signature_delta":
            delta = _SignatureDelta(signature=delta_data["signature"])
        else:
            return None
        return ContentBlockDeltaEvent(index=data["index"], delta=delta)
    if event_type == "content_block_stop":
        return ContentBlockStopEvent(index=data["index"])
    if event_type == "message_delta":
        return MessageDeltaEvent(
            delta=_MessageDelta(
                stop_reason=data["delta"].get("stop_reason"),
                stop_sequence=data["delta"].get("stop_sequence"),
            ),
            usage=AnthropicUsage(**data.get("usage", {})),
        )
    if event_type == "message_stop":
        return MessageStopEvent()
    if event_type == "ping":
        return PingEvent()
    if event_type == "error":
        return ErrorStreamEvent(error=_AnthropicErrorDetail(**data["error"]))
    return None


async def passthrough_anthropic_stream(
    *,
    url: str,
    req_body: dict[str, Any],
    headers: dict[str, str],
    httpx_client_kwargs: dict[str, Any] | None = None,
    timeout: float = 300.0,
) -> AsyncIterator[AnthropicStreamEvent]:
    """Yield SSE events from any Anthropic-compatible streaming provider.

    Creates an ``httpx2.AsyncClient`` internally and manages the request/response
    lifecycle.  The caller is responsible for providing correct ``url``,
    ``req_body``, and ``headers`` (including authentication).

    Parameters
    ----------
    url:
        Target endpoint URL (e.g. ``https://ollama:11434/v1/messages``).
    req_body:
        JSON request body to send (typically ``request.model_dump(exclude_none=True)``).
    headers:
        HTTP request headers (content-type, anthropic-version, x-api-key, etc.).
    httpx_client_kwargs:
        Extra keyword arguments forwarded to ``httpx2.AsyncClient`` constructor.
        Used by providers like vLLM to inject TLS / proxy / network config.
    timeout:
        Default timeout for the client (seconds). A ``timeout`` in
        ``httpx_client_kwargs`` (i.e. ``network.timeout``) takes precedence.
    """
    client_kwargs = {"timeout": timeout, **(httpx_client_kwargs or {})}
    async with httpx2.AsyncClient(**client_kwargs) as client:
        async with client.stream("POST", url, json=req_body, headers=headers) as resp:
            resp.raise_for_status()
            event_type: str | None = None
            async for line in resp.aiter_lines():
                line = line.strip()
                if line.startswith("event: "):
                    event_type = line[7:]
                elif line.startswith("data: ") and event_type:
                    data = json.loads(line[6:])
                    event = parse_anthropic_sse_event(event_type, data)
                    if event:
                        yield event
                    event_type = None
