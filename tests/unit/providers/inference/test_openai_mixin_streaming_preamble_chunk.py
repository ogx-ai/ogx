# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""Tests for OpenAIMixin dropping of Azure prompt-filter preamble chunks.

Azure OpenAI emits prompt-filter results as an initial streaming chunk with an
empty object discriminator (``object: ""``), empty choices, and zeroed
identifying fields. The chunk violates the OpenAI wire contract: the OpenAI SDK
parses it leniently, but strict clients (notably the generated OGX client)
reject it and fall back to raw dicts, breaking every streaming consumer. The
filter results are not part of the OGX API surface, so the mixin drops the
chunk instead of forwarding an out-of-spec event.

Categories:
  - Preamble chunks (falsy object, empty choices, no usage) are dropped
  - Well-formed chunks pass through untouched
  - Usage-only chunks are never dropped
  - Non-chat chunk types are never touched
  - Dropping composes with overwrite_completion_id

Specific tests:
  - test_empty_object_preamble_is_dropped: object "" chunk with extras is dropped
  - test_none_object_preamble_is_dropped: missing/None object is dropped too
  - test_valid_content_chunk_unchanged: well-formed chunks are yielded as-is
  - test_usage_chunk_with_empty_choices_survives: usage chunks pass through
  - test_non_chat_chunk_untouched: non-ChatCompletionChunk objects are skipped
  - test_composes_with_id_overwrite: preamble dropped, content id overwritten
"""

from collections.abc import AsyncIterator
from typing import Any

from openai.types import CompletionUsage
from openai.types.chat import ChatCompletionChunk
from openai.types.chat.chat_completion_chunk import Choice, ChoiceDelta


def _make_preamble_chunk(object_value: str | None) -> ChatCompletionChunk:
    """Build a chunk shaped like Azure's prompt-filter preamble.

    Constructed via model_construct because the SDK's validator rejects the
    empty/None object discriminator that the lenient parse produces.
    """
    return ChatCompletionChunk.model_construct(
        id="",
        choices=[],
        created=0,
        model="azure/gpt-4o",
        object=object_value,
        moderation=None,
        obfuscation=None,
        service_tier=None,
        system_fingerprint=None,
        usage=None,
        prompt_filter_results=[{"prompt_index": 0}],
    )


def _make_content_chunk(content: str, chunk_id: str = "cmp-1") -> ChatCompletionChunk:
    return ChatCompletionChunk(
        id=chunk_id,
        choices=[Choice(delta=ChoiceDelta(content=content), finish_reason=None, index=0)],
        created=1000,
        model="azure/gpt-4o",
        object="chat.completion.chunk",
    )


class _Sentinel:
    """Non-chat stand-in carrying a falsy object attribute."""

    def __init__(self) -> None:
        self.object = ""


async def _collect(gen: AsyncIterator[Any]) -> list[Any]:
    return [item async for item in gen]


def _make_stub(overwrite_id: bool = False) -> Any:
    from ogx.providers.utils.inference.openai_mixin import OpenAIMixin

    class _Stub(OpenAIMixin):
        config: Any = None
        coalesce_streaming_usage: bool = False
        overwrite_completion_id: bool = overwrite_id

        def get_base_url(self) -> str:
            return "https://example.com"

    stub = _Stub.model_construct()
    stub.coalesce_streaming_usage = False
    stub.overwrite_completion_id = overwrite_id
    return stub


class TestPreambleChunkDropping:
    async def _run(self, chunks: list[Any], overwrite_id: bool = False) -> list[Any]:
        async def _fake_stream() -> AsyncIterator[Any]:
            for chunk in chunks:
                yield chunk

        stub = _make_stub(overwrite_id=overwrite_id)
        result = await stub._postprocess_chunk(_fake_stream(), stream=True)
        return await _collect(result)

    async def test_empty_object_preamble_is_dropped(self) -> None:
        collected = await self._run([_make_preamble_chunk("")])
        assert collected == []

    async def test_none_object_preamble_is_dropped(self) -> None:
        collected = await self._run([_make_preamble_chunk(None)])
        assert collected == []

    async def test_valid_content_chunk_unchanged(self) -> None:
        chunk = _make_content_chunk("hello")
        collected = await self._run([chunk])

        assert len(collected) == 1
        assert collected[0] is chunk
        assert collected[0].object == "chat.completion.chunk"

    async def test_usage_chunk_with_empty_choices_survives(self) -> None:
        usage = CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15)
        usage_chunk = ChatCompletionChunk(
            id="cmp-1",
            choices=[],
            created=1000,
            model="azure/gpt-4o",
            object="chat.completion.chunk",
            usage=usage,
        )
        collected = await self._run([usage_chunk])

        assert len(collected) == 1
        assert collected[0] is usage_chunk
        assert collected[0].usage.total_tokens == 15

    async def test_non_chat_chunk_untouched(self) -> None:
        sentinel = _Sentinel()
        collected = await self._run([sentinel])

        assert collected == [sentinel]
        assert sentinel.object == ""

    async def test_composes_with_id_overwrite(self) -> None:
        preamble = _make_preamble_chunk("")
        content = _make_content_chunk("hello")
        collected = await self._run([preamble, content], overwrite_id=True)

        assert len(collected) == 1
        assert collected[0] is content
        assert collected[0].id.startswith("cltsd-")
