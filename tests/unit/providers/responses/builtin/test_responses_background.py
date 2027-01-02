# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""Unit tests for background parameter support in Responses API."""

import asyncio
import inspect
import re
import time
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Literal
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult
from sqlalchemy import event

from ogx.core.access_control.conditions import User
from ogx.core.access_control.datatypes import Action
from ogx.core.request_headers import PROVIDER_DATA_VAR, get_authenticated_user
from ogx.core.storage.datatypes import ResponsesStoreReference, SqliteSqlStoreConfig
from ogx.core.storage.sqlstore.sqlstore import register_sqlstore_backends, shutdown_sqlstore_backends
from ogx.core.task import capture_request_context, create_detached_background_task
from ogx.providers.inline.responses.builtin.responses.openai_responses import (
    BACKGROUND_CANCELLATION_CHECK_INTERVAL_SECONDS,
    STREAMING_PERSISTED_EVENT_TYPES,
    OpenAIResponsesImpl,
    _BackgroundWorkItem,
)
from ogx.providers.utils.responses.responses_store import ResponsesStore, _OpenAIResponseObjectWithInputAndMessages
from ogx_api import (
    ConflictError,
    CreateResponseRequest,
    OpenAIResponseError,
    OpenAIResponseMessage,
    OpenAIResponseObject,
    OpenAIResponseObjectStreamResponseCompleted,
    OpenAIResponseObjectStreamResponseInProgress,
    OpenAIResponseObjectStreamResponseOutputItemDone,
    OpenAIResponseObjectStreamResponseOutputTextDelta,
    OpenAIResponseOutputMessageContentOutputText,
    OpenAIUserMessageParam,
)
from ogx_api.internal.sqlstore import SqlValue


class TestBackgroundFieldInResponseObject:
    """Test that the background field is properly defined in OpenAIResponseObject."""

    def test_background_field_default_is_none(self):
        """Verify background field defaults to None."""
        response = OpenAIResponseObject(
            id="resp_123",
            created_at=1234567890,
            model="test-model",
            status="completed",
            output=[],
            store=True,
        )
        assert response.background is None

    def test_background_field_can_be_true(self):
        """Verify background field can be set to True."""
        response = OpenAIResponseObject(
            id="resp_123",
            created_at=1234567890,
            model="test-model",
            status="queued",
            output=[],
            background=True,
            store=True,
        )
        assert response.background is True

    def test_background_field_can_be_false(self):
        """Verify background field can be False."""
        response = OpenAIResponseObject(
            id="resp_123",
            created_at=1234567890,
            model="test-model",
            status="completed",
            output=[],
            background=False,
            store=True,
        )
        assert response.background is False


class TestResponseStatus:
    """Test that all expected status values work correctly."""

    @pytest.mark.parametrize(
        "status",
        ["queued", "in_progress", "completed", "failed", "incomplete"],
    )
    def test_valid_status_values(self, status):
        """Verify all OpenAI-compatible status values are accepted."""
        response = OpenAIResponseObject(
            id="resp_123",
            created_at=1234567890,
            model="test-model",
            status=status,
            output=[],
            background=True if status in ("queued", "in_progress") else False,
            store=True,
        )
        assert response.status == status

    def test_queued_status_with_background(self):
        """Verify queued status is typically used with background=True."""
        response = OpenAIResponseObject(
            id="resp_123",
            created_at=1234567890,
            model="test-model",
            status="queued",
            output=[],
            background=True,
            store=True,
        )
        assert response.status == "queued"
        assert response.background is True


class TestResponseObjectSerialization:
    """Test that the response object serializes correctly with background field."""

    def test_model_dump_includes_background(self):
        """Verify model_dump includes the background field."""
        response = OpenAIResponseObject(
            id="resp_123",
            created_at=1234567890,
            model="test-model",
            status="queued",
            output=[],
            background=True,
            store=True,
        )
        data = response.model_dump()
        assert "background" in data
        assert data["background"] is True

    def test_model_dump_json_includes_background(self):
        """Verify JSON serialization includes the background field."""
        response = OpenAIResponseObject(
            id="resp_123",
            created_at=1234567890,
            model="test-model",
            status="completed",
            output=[],
            background=False,
            store=True,
        )
        json_str = response.model_dump_json()
        assert '"background":false' in json_str or '"background": false' in json_str


class TestResponseErrorForBackground:
    """Test error responses for background processing failures."""

    def test_error_response_with_background(self):
        """Verify error responses can include background field."""
        error = OpenAIResponseError(
            code="processing_error",
            message="Background processing failed",
        )
        response = OpenAIResponseObject(
            id="resp_123",
            created_at=1234567890,
            model="test-model",
            status="failed",
            output=[],
            background=True,
            error=error,
            store=True,
        )
        assert response.status == "failed"
        assert response.background is True
        assert response.error is not None
        assert response.error.code == "processing_error"


def _make_responses_impl(responses_store: ResponsesStore | AsyncMock | None = None) -> OpenAIResponsesImpl:
    """Create an OpenAIResponsesImpl with all dependencies mocked."""
    return OpenAIResponsesImpl(
        inference_api=AsyncMock(),
        responses_store=responses_store if responses_store is not None else AsyncMock(),
        vector_io_api=AsyncMock(),
        moderation_endpoint=None,
        conversations_api=AsyncMock(),
        prompts_api=AsyncMock(),
        files_api=AsyncMock(),
        connectors_api=AsyncMock(),
    )


class TestBackgroundResponseCancellation:
    """Test cancellation semantics for background responses."""

    async def test_cancel_already_cancelled_is_idempotent_even_if_background_flag_is_false(self):
        """Already-cancelled responses should be returned as-is before other validation."""
        impl = _make_responses_impl()
        stored_response = _OpenAIResponseObjectWithInputAndMessages(
            id="resp_123",
            created_at=1234567890,
            model="test-model",
            status="cancelled",
            output=[],
            background=False,
            input=[],
            store=True,
        )
        impl.responses_store.get_response_object = AsyncMock(return_value=stored_response)

        result = await impl.cancel_openai_response("resp_123")

        assert result.id == "resp_123"
        assert result.status == "cancelled"
        impl.responses_store.update_response_object.assert_not_called()

    async def test_cancel_non_background_response_conflicts(self):
        """Non-background responses should still fail cancellation."""
        impl = _make_responses_impl()
        stored_response = OpenAIResponseObject(
            id="resp_123",
            created_at=1234567890,
            model="test-model",
            status="completed",
            output=[],
            background=False,
            store=True,
        )
        impl.responses_store.get_response_object = AsyncMock(return_value=stored_response)

        with pytest.raises(ConflictError, match="only background responses can be cancelled"):
            await impl.cancel_openai_response("resp_123")

        impl.responses_store.update_response_object.assert_not_called()

    async def test_streaming_persistence_does_not_overwrite_cancelled_response(self):
        """Streaming snapshots must not revive a response after cancellation."""
        impl = _make_responses_impl()
        stored_response = _OpenAIResponseObjectWithInputAndMessages(
            id="resp_123",
            created_at=1234567890,
            model="test-model",
            status="cancelled",
            output=[],
            background=True,
            input=[],
            store=True,
        )
        stream_response = OpenAIResponseObject(
            id="resp_123",
            created_at=1234567890,
            model="test-model",
            status="in_progress",
            output=[],
            background=False,
            store=True,
        )
        stream_chunk = OpenAIResponseObjectStreamResponseInProgress(response=stream_response, sequence_number=1)
        impl.responses_store.get_response_object = AsyncMock(return_value=stored_response)

        await impl._persist_streaming_state(
            stream_chunk=stream_chunk,
            orchestrator=object(),
            input_items=[],
            output_items=[],
            is_background_response=True,
        )

        impl.responses_store.upsert_response_object.assert_not_called()

    async def test_foreground_streaming_persistence_does_not_fetch_background_status(self):
        """Foreground streams should not pay the background cancellation guard cost."""
        impl = _make_responses_impl()
        stream_response = OpenAIResponseObject(
            id="resp_123",
            created_at=1234567890,
            model="test-model",
            status="in_progress",
            output=[],
            background=False,
            store=True,
        )
        stream_chunk = OpenAIResponseObjectStreamResponseInProgress(response=stream_response, sequence_number=1)
        impl.responses_store.get_response_object = AsyncMock(side_effect=AssertionError("unexpected status fetch"))

        await impl._persist_streaming_state(
            stream_chunk=stream_chunk,
            orchestrator=object(),
            input_items=[],
            output_items=[],
        )

        impl.responses_store.get_response_object.assert_not_called()
        impl.responses_store.upsert_response_object.assert_awaited_once()

    async def test_background_streaming_persistence_skips_status_fetch_for_unpersisted_event(self):
        """Background cancellation guard should only poll status for events that persist."""
        impl = _make_responses_impl()
        stream_chunk = OpenAIResponseObjectStreamResponseOutputTextDelta(
            content_index=0,
            delta="hello",
            item_id="msg_123",
            output_index=0,
            sequence_number=1,
        )
        orchestrator = type("Orchestrator", (), {"response_id": "resp_123"})()
        impl.responses_store.get_response_object = AsyncMock(side_effect=AssertionError("unexpected status fetch"))

        await impl._persist_streaming_state(
            stream_chunk=stream_chunk,
            orchestrator=orchestrator,
            input_items=[],
            output_items=[],
            is_background_response=True,
        )

        impl.responses_store.get_response_object.assert_not_called()
        impl.responses_store.upsert_response_object.assert_not_called()

    async def test_streaming_persistence_preserves_background_flag(self):
        """Background stream snapshots should remain cancellable after persistence."""
        impl = _make_responses_impl()
        stored_response = _OpenAIResponseObjectWithInputAndMessages(
            id="resp_123",
            created_at=1234567890,
            model="test-model",
            status="queued",
            output=[],
            background=True,
            input=[],
            store=True,
        )
        stream_response = OpenAIResponseObject(
            id="resp_123",
            created_at=1234567890,
            model="test-model",
            status="in_progress",
            output=[],
            background=False,
            store=True,
        )
        stream_chunk = OpenAIResponseObjectStreamResponseInProgress(response=stream_response, sequence_number=1)
        impl.responses_store.get_response_object = AsyncMock(return_value=stored_response)

        await impl._persist_streaming_state(
            stream_chunk=stream_chunk,
            orchestrator=object(),
            input_items=[],
            output_items=[],
            is_background_response=True,
        )

        persisted_response = impl.responses_store.upsert_response_object.call_args.kwargs["response_object"]
        assert persisted_response.background is True

    def test_streaming_persisted_event_types_match_unlocked_match_cases(self):
        source = inspect.getsource(OpenAIResponsesImpl._persist_streaming_state_unlocked)
        handled_event_types = set()
        for match in re.finditer(r"case (.+?):", source):
            handled_event_types.update(re.findall(r'"([^"]+)"', match.group(1)))

        assert handled_event_types == STREAMING_PERSISTED_EVENT_TYPES

    async def test_background_worker_cleans_up_status_lock(self):
        impl = _make_responses_impl()
        response_id = "resp-cleanup"
        impl._get_background_response_status_lock(response_id)

        async def mock_response_loop(**kwargs):
            assert kwargs["response_id"] == response_id

        with patch.object(impl, "_run_background_response_loop", side_effect=mock_response_loop):
            worker_task = create_detached_background_task(impl._background_worker())
            impl._background_queue.put_nowait(
                _BackgroundWorkItem(request_context=capture_request_context(), kwargs={"response_id": response_id})
            )

            await impl._background_queue.join()
            worker_task.cancel()
            try:
                await worker_task
            except asyncio.CancelledError:
                pass

        assert response_id not in impl._background_response_status_locks

    async def test_shutdown_while_worker_is_processing_does_not_hang(self):
        """shutdown() must reap a worker cancelled mid-processing instead of hanging."""
        impl = _make_responses_impl()
        started = asyncio.Event()
        unblock = asyncio.Event()

        async def blocking_loop(**kwargs):
            started.set()
            await unblock.wait()

        with patch.object(impl, "_run_background_response_loop", side_effect=blocking_loop):
            await impl._ensure_workers_started()
            impl._background_queue.put_nowait(
                _BackgroundWorkItem(request_context=capture_request_context(), kwargs={"response_id": "resp-shutdown"})
            )
            await asyncio.wait_for(started.wait(), timeout=1.0)

            await asyncio.wait_for(impl.shutdown(), timeout=1.0)

        assert len(impl._background_worker_tasks) == 0
        assert "resp-shutdown" not in impl._background_response_tasks
        assert "resp-shutdown" not in impl._background_response_status_locks
        await asyncio.wait_for(impl._background_queue.join(), timeout=1.0)
        impl.responses_store.update_response_object.assert_not_called()

    async def test_worker_cancellation_while_processing_propagates(self):
        """Cancelling a worker task directly while mid-processing must propagate CancelledError."""
        impl = _make_responses_impl()
        started = asyncio.Event()
        child_cancelled = asyncio.Event()

        async def blocking_loop(**kwargs):
            started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                child_cancelled.set()
                raise

        with patch.object(impl, "_run_background_response_loop", side_effect=blocking_loop):
            worker_task = create_detached_background_task(impl._background_worker())
            impl._background_queue.put_nowait(
                _BackgroundWorkItem(
                    request_context=capture_request_context(),
                    kwargs={"response_id": "resp-worker-cancel"},
                )
            )
            await asyncio.wait_for(started.wait(), timeout=1.0)

            worker_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(worker_task, timeout=1.0)

        assert child_cancelled.is_set()
        assert "resp-worker-cancel" not in impl._background_response_tasks
        assert "resp-worker-cancel" not in impl._background_response_status_locks
        await asyncio.wait_for(impl._background_queue.join(), timeout=1.0)
        impl.responses_store.update_response_object.assert_not_called()

    async def test_cancel_response_keeps_worker_alive_for_next_item(self):
        """Cancelling a single response must not kill the worker handling subsequent items."""
        impl = _make_responses_impl()
        first_started = asyncio.Event()
        second_processed = asyncio.Event()
        stored_response = _OpenAIResponseObjectWithInputAndMessages(
            id="resp-cancel-1",
            created_at=1234567890,
            model="test-model",
            status="in_progress",
            output=[],
            background=True,
            input=[],
            store=True,
        )
        impl.responses_store.get_response_object = AsyncMock(return_value=stored_response)

        async def mock_response_loop(**kwargs):
            if kwargs["response_id"] == "resp-cancel-1":
                first_started.set()
                await asyncio.Future()
            else:
                second_processed.set()

        with patch.object(impl, "_run_background_response_loop", side_effect=mock_response_loop):
            worker_task = create_detached_background_task(impl._background_worker())
            impl._background_queue.put_nowait(
                _BackgroundWorkItem(request_context=capture_request_context(), kwargs={"response_id": "resp-cancel-1"})
            )
            await asyncio.wait_for(first_started.wait(), timeout=1.0)

            await impl.cancel_openai_response("resp-cancel-1")
            await asyncio.wait_for(impl._background_queue.join(), timeout=1.0)
            assert not worker_task.done()

            impl._background_queue.put_nowait(
                _BackgroundWorkItem(request_context=capture_request_context(), kwargs={"response_id": "resp-next-2"})
            )
            await asyncio.wait_for(second_processed.wait(), timeout=1.0)
            await asyncio.wait_for(impl._background_queue.join(), timeout=1.0)

            worker_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(worker_task, timeout=1.0)

        assert stored_response.status == "cancelled"
        assert "resp-cancel-1" not in impl._background_response_tasks
        assert "resp-next-2" not in impl._background_response_tasks


class TestBackgroundCancellationCheckThrottling:
    """Verify mid-stream cancellation checks are throttled without losing cancellation safety."""

    @staticmethod
    @asynccontextmanager
    async def _sqlite_store() -> AsyncIterator[ResponsesStore]:
        backend_name = f"sql_responses_{uuid4().hex}"
        register_sqlstore_backends({backend_name: SqliteSqlStoreConfig(db_path=":memory:")})
        store = ResponsesStore(
            ResponsesStoreReference(backend=backend_name, table_name="responses"),
            policy=[],
        )
        await store.initialize()
        try:
            yield store
        finally:
            await shutdown_sqlstore_backends()

    @staticmethod
    def _make_delta(seq: int) -> OpenAIResponseObjectStreamResponseOutputTextDelta:
        return OpenAIResponseObjectStreamResponseOutputTextDelta(
            content_index=0,
            delta="x",
            item_id="msg_123",
            output_index=0,
            sequence_number=seq,
        )

    async def test_delta_burst_within_interval_skips_repeated_store_reads(self) -> None:
        async with self._sqlite_store() as store:
            impl = _make_responses_impl(responses_store=store)
            row = OpenAIResponseObject(
                id="resp_throttle_burst",
                model="test-model",
                created_at=1234567890,
                status="queued",
                background=True,
                output=[],
                store=True,
            )
            await store.store_response_object(row, [], [])

            now = 100.0
            delta_reads = 0
            reads_before_interval = -1
            observed_columns: list[list[str] | None] = []
            observed_rows: list[dict[str, SqlValue] | None] = []
            delta_sqls: list[str] = []
            history = "x" * 10000
            original_fetch_one = store.sql_store.fetch_one

            async def counting_fetch_one(
                table: str,
                where: Mapping[str, SqlValue] | None = None,
                order_by: list[tuple[str, Literal["asc", "desc"]]] | None = None,
                action: Action = Action.READ,
                columns: Sequence[str] | None = None,
            ) -> dict[str, SqlValue] | None:
                nonlocal delta_reads
                delta_reads += 1
                observed_columns.append(list(columns) if columns is not None else None)
                fetched: dict[str, SqlValue] | None = await original_fetch_one(
                    table=table, where=where, order_by=order_by, action=action, columns=columns
                )
                observed_rows.append(fetched)
                return fetched

            def record_sql(conn, cursor, statement, parameters, context, executemany):
                delta_sqls.append(statement)

            async def fake_stream(
                request: CreateResponseRequest,
                response_id: str | None = None,
                input_items: list[object] | None = None,
            ) -> AsyncIterator[object]:
                nonlocal now, reads_before_interval
                done = OpenAIResponseObjectStreamResponseOutputItemDone(
                    response_id=row.id,
                    item=OpenAIResponseMessage(
                        id="msg_123",
                        role="assistant",
                        status="completed",
                        content=[OpenAIResponseOutputMessageContentOutputText(text="ok")],
                    ),
                    output_index=0,
                    sequence_number=0,
                )
                source = SimpleNamespace(
                    response_id=row.id,
                    final_messages=None,
                    ctx=SimpleNamespace(messages=[OpenAIUserMessageParam(content=history)]),
                    _snapshot_response=lambda status, outputs: row.model_copy(update={"status": status}),
                )
                await impl._persist_streaming_state(
                    stream_chunk=done,
                    orchestrator=source,
                    input_items=[],
                    output_items=[],
                    is_background_response=True,
                )
                persisted = await store.get_response_object(row.id, reconstruct_input=False)
                assert persisted.messages == [OpenAIUserMessageParam(content=history)]
                yield done
                engine = store.sql_store.sql_store._engine
                assert engine is not None
                event.listen(engine.sync_engine, "before_cursor_execute", record_sql)
                try:
                    with (
                        patch.object(store.sql_store, "fetch_one", counting_fetch_one),
                        patch(
                            "ogx.providers.utils.responses.responses_store._load_stored_response",
                            side_effect=AssertionError("unexpected response_object deserialization during delta burst"),
                        ),
                    ):
                        for seq in range(1, 51):
                            now = 100.0 + (BACKGROUND_CANCELLATION_CHECK_INTERVAL_SECONDS * 0.99) * (seq / 50)
                            yield self._make_delta(seq)
                        reads_before_interval = delta_reads
                        now = 100.0 + BACKGROUND_CANCELLATION_CHECK_INTERVAL_SECONDS
                        yield self._make_delta(51)
                        # Subsequent deltas within the reset interval must not re-read the store.
                        for seq in range(52, 102):
                            now = (
                                100.0
                                + BACKGROUND_CANCELLATION_CHECK_INTERVAL_SECONDS
                                + (BACKGROUND_CANCELLATION_CHECK_INTERVAL_SECONDS * 0.99) * ((seq - 51) / 50)
                            )
                            yield self._make_delta(seq)
                finally:
                    event.remove(engine.sync_engine, "before_cursor_execute", record_sql)
                completed = row.model_copy(update={"status": "completed"})
                yield OpenAIResponseObjectStreamResponseCompleted(response=completed, sequence_number=102)

            with (
                patch(
                    "ogx.providers.inline.responses.builtin.responses.openai_responses.time",
                    SimpleNamespace(monotonic=lambda: now, time=time.time),
                ),
                patch.object(impl, "_create_streaming_response", side_effect=fake_stream),
            ):
                await impl._run_background_response_loop(response_id=row.id, input="hi", model="test-model")

            assert reads_before_interval == 0
            assert delta_reads == 1
            assert observed_columns == [["status"]]
            assert observed_rows == [{"status": "in_progress"}]
            select_sqls = [sql for sql in delta_sqls if sql.lstrip().upper().startswith("SELECT")]
            assert len(select_sqls) == 1
            select_list = select_sqls[0].split("FROM", 1)[0]
            for omitted_col in ("response_object", "model", "created_at", "previous_response_id", "input_storage_mode"):
                assert omitted_col not in select_list
            stored = await store.get_response_object(row.id, reconstruct_input=False)
            assert stored.status == "completed"

    async def test_interval_elapsed_detects_external_cancellation_and_stops_stream(self) -> None:
        async with self._sqlite_store() as store:
            impl = _make_responses_impl(responses_store=store)
            row = OpenAIResponseObject(
                id="resp_throttle_cancel",
                model="test-model",
                created_at=1234567890,
                status="queued",
                background=True,
                output=[],
                store=True,
            )
            await store.store_response_object(row, [], [])

            now = 200.0
            consumed = 0

            async def fake_stream(
                request: CreateResponseRequest,
                response_id: str | None = None,
                input_items: list[object] | None = None,
            ) -> AsyncIterator[object]:
                nonlocal now, consumed
                now = 200.0 + BACKGROUND_CANCELLATION_CHECK_INTERVAL_SECONDS * 0.5
                consumed += 1
                yield self._make_delta(1)

                cancelled = row.model_copy(update={"status": "cancelled"})
                await store.update_response_object(cancelled)

                now = 200.0 + BACKGROUND_CANCELLATION_CHECK_INTERVAL_SECONDS
                consumed += 1
                yield self._make_delta(2)

                consumed += 1
                yield self._make_delta(3)

            with (
                patch(
                    "ogx.providers.inline.responses.builtin.responses.openai_responses.time",
                    SimpleNamespace(monotonic=lambda: now, time=time.time),
                ),
                patch.object(impl, "_create_streaming_response", side_effect=fake_stream),
            ):
                await impl._run_background_response_loop(response_id=row.id, input="hi", model="test-model")

            assert consumed == 2
            stored = await store.get_response_object(row.id, reconstruct_input=False)
            assert stored.status == "cancelled"

    async def test_fast_stream_cancellation_caught_by_locked_final_check(self) -> None:
        async with self._sqlite_store() as store:
            impl = _make_responses_impl(responses_store=store)
            row = OpenAIResponseObject(
                id="resp_throttle_fast_cancel",
                model="test-model",
                created_at=1234567890,
                status="queued",
                background=True,
                output=[],
                store=True,
            )
            await store.store_response_object(row, [], [])

            now = 300.0

            async def fake_stream(
                request: CreateResponseRequest,
                response_id: str | None = None,
                input_items: list[object] | None = None,
            ) -> AsyncIterator[object]:
                nonlocal now
                now = 300.0 + BACKGROUND_CANCELLATION_CHECK_INTERVAL_SECONDS * 0.25
                yield self._make_delta(1)
                await store.update_response_object(row.model_copy(update={"status": "cancelled"}))
                completed = row.model_copy(update={"status": "completed"})
                yield OpenAIResponseObjectStreamResponseCompleted(response=completed, sequence_number=2)

            with (
                patch(
                    "ogx.providers.inline.responses.builtin.responses.openai_responses.time",
                    SimpleNamespace(monotonic=lambda: now, time=time.time),
                ),
                patch.object(impl, "_create_streaming_response", side_effect=fake_stream),
            ):
                await impl._run_background_response_loop(response_id=row.id, input="hi", model="test-model")

            stored = await store.get_response_object(row.id, reconstruct_input=False)
            assert stored.status == "cancelled"

    async def test_terminal_event_after_interval_skips_redundant_unlocked_check(self) -> None:
        mock_store = AsyncMock()
        queued = OpenAIResponseObject(
            id="resp_throttle_terminal",
            model="test-model",
            created_at=1234567890,
            status="queued",
            background=True,
            output=[],
            store=True,
        )
        mock_store.get_response_object = AsyncMock(return_value=queued)
        mock_store.update_response_object = AsyncMock()
        impl = _make_responses_impl(responses_store=mock_store)
        now = 400.0

        async def fake_stream(
            request: CreateResponseRequest,
            response_id: str | None = None,
            input_items: list[object] | None = None,
        ) -> AsyncIterator[object]:
            nonlocal now
            now = 400.0 + BACKGROUND_CANCELLATION_CHECK_INTERVAL_SECONDS * 2.0
            completed = queued.model_copy(update={"status": "completed"})
            yield OpenAIResponseObjectStreamResponseCompleted(response=completed, sequence_number=1)

        with (
            patch(
                "ogx.providers.inline.responses.builtin.responses.openai_responses.time",
                SimpleNamespace(monotonic=lambda: now, time=time.time),
            ),
            patch.object(impl, "_create_streaming_response", side_effect=fake_stream),
        ):
            await impl._run_background_response_loop(response_id=queued.id, input="hi", model="test-model")

        # Once before streaming starts and once in the locked final check.
        assert mock_store.get_response_object.await_count == 2
        mock_store.get_response_status.assert_not_awaited()


class TestBackgroundResponseParameters:
    async def test_background_enqueue_preserves_sampling_and_cache_parameters(self):
        impl = _make_responses_impl()
        impl._ensure_workers_started = AsyncMock()

        queued_response = await impl._create_background_response(
            CreateResponseRequest(
                input="hello",
                model="test-model",
                background=True,
                top_p=0.8,
                top_logprobs=3,
                prompt_cache_key="cache-key",
            ),
            response_id="resp_params",
        )

        work_item = impl._background_queue.get_nowait()
        impl._background_queue.task_done()
        assert work_item.kwargs["top_p"] == 0.8
        assert work_item.kwargs["top_logprobs"] == 3
        assert work_item.kwargs["prompt_cache_key"] == "cache-key"
        assert queued_response.top_p == 0.8
        assert queued_response.top_logprobs == 3
        assert queued_response.prompt_cache_key == "cache-key"

    async def test_background_loop_reconstructs_sampling_and_cache_parameters(self):
        impl = _make_responses_impl()
        existing_response = OpenAIResponseObject(
            id="resp_params",
            created_at=1234567890,
            model="test-model",
            status="queued",
            output=[],
            background=True,
            store=True,
        )
        impl.responses_store.get_response_object = AsyncMock(return_value=existing_response)
        impl.responses_store.update_response_object = AsyncMock()
        observed_requests: list[CreateResponseRequest] = []

        async def fake_streaming_response(request, response_id=None, input_items=None):
            observed_requests.append(request)
            yield OpenAIResponseObjectStreamResponseCompleted(
                response=OpenAIResponseObject(
                    id=response_id or "resp_params",
                    created_at=1234567890,
                    model=request.model,
                    status="completed",
                    output=[],
                    background=True,
                    store=True,
                ),
                sequence_number=1,
            )

        with patch.object(impl, "_create_streaming_response", side_effect=fake_streaming_response):
            await impl._run_background_response_loop(
                response_id="resp_params",
                input="hello",
                model="test-model",
                top_p=0.8,
                top_logprobs=3,
                prompt_cache_key="cache-key",
            )

        assert observed_requests[0].top_p == 0.8
        assert observed_requests[0].top_logprobs == 3
        assert observed_requests[0].prompt_cache_key == "cache-key"


class _CollectingExporter(SpanExporter):
    """Collects finished spans in memory for test assertions."""

    def __init__(self):
        self.spans = []

    def export(self, spans):
        self.spans.extend(spans)
        return SpanExportResult.SUCCESS


class TestResponsesOtelContextPropagation:
    """Verify that OTel trace context flows correctly through the background worker queue."""

    async def test_worker_attributes_work_to_correct_request_trace(self):
        """Each queued response is processed under its originating request's trace context."""
        exporter = _CollectingExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        tracer = provider.get_tracer("test")

        impl = _make_responses_impl()

        async def mock_response_loop(**kwargs):
            with tracer.start_as_current_span(f"process-{kwargs['response_id']}"):
                await asyncio.sleep(0)

        with patch.object(impl, "_run_background_response_loop", side_effect=mock_response_loop):
            worker_task = create_detached_background_task(impl._background_worker())

            with tracer.start_as_current_span("request-A"):
                impl._background_queue.put_nowait(
                    _BackgroundWorkItem(request_context=capture_request_context(), kwargs=dict(response_id="resp-A"))
                )

            with tracer.start_as_current_span("request-B"):
                impl._background_queue.put_nowait(
                    _BackgroundWorkItem(request_context=capture_request_context(), kwargs=dict(response_id="resp-B"))
                )

            await impl._background_queue.join()
            worker_task.cancel()
            try:
                await worker_task
            except asyncio.CancelledError:
                pass

        provider.force_flush()
        spans_by_name = {s.name: s for s in exporter.spans}

        request_a_trace = spans_by_name["request-A"].context.trace_id
        request_b_trace = spans_by_name["request-B"].context.trace_id
        process_a_trace = spans_by_name["process-resp-A"].context.trace_id
        process_b_trace = spans_by_name["process-resp-B"].context.trace_id

        assert request_a_trace != request_b_trace, "Requests should have distinct traces"
        assert process_a_trace == request_a_trace, "Response processing for resp-A should be in request-A's trace"
        assert process_b_trace == request_b_trace, "Response processing for resp-B should be in request-B's trace"

    async def test_worker_does_not_leak_context_between_items(self):
        """After processing one item, the worker returns to a clean OTel context."""
        exporter = _CollectingExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        tracer = provider.get_tracer("test")

        impl = _make_responses_impl()
        trace_ids_during_processing = {}

        async def mock_response_loop(**kwargs):
            rid = kwargs["response_id"]
            span_ctx = trace.get_current_span().get_span_context()
            trace_ids_during_processing[rid] = span_ctx.trace_id if span_ctx.trace_id != 0 else None
            with tracer.start_as_current_span(f"work-{rid}"):
                await asyncio.sleep(0)

        with patch.object(impl, "_run_background_response_loop", side_effect=mock_response_loop):
            worker_task = create_detached_background_task(impl._background_worker())

            with tracer.start_as_current_span("req-1"):
                impl._background_queue.put_nowait(
                    _BackgroundWorkItem(request_context=capture_request_context(), kwargs=dict(response_id="r1"))
                )

            with tracer.start_as_current_span("req-2"):
                impl._background_queue.put_nowait(
                    _BackgroundWorkItem(request_context=capture_request_context(), kwargs=dict(response_id="r2"))
                )

            await impl._background_queue.join()
            worker_task.cancel()
            try:
                await worker_task
            except asyncio.CancelledError:
                pass

        provider.force_flush()
        spans_by_name = {s.name: s for s in exporter.spans}

        req1_trace = spans_by_name["req-1"].context.trace_id
        req2_trace = spans_by_name["req-2"].context.trace_id

        assert trace_ids_during_processing["r1"] is not None, "r1 should have a trace context"
        assert trace_ids_during_processing["r2"] is not None, "r2 should have a trace context"
        assert trace_ids_during_processing["r1"] == req1_trace
        assert trace_ids_during_processing["r2"] == req2_trace

    async def test_error_handling_runs_under_request_context(self):
        """When processing fails, the error handler's DB writes are also in the request's trace."""
        exporter = _CollectingExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        tracer = provider.get_tracer("test")

        impl = _make_responses_impl()

        mock_response = OpenAIResponseObject(
            id="resp-err",
            created_at=1234567890,
            model="test-model",
            status="in_progress",
            output=[],
            store=True,
        )
        impl.responses_store.get_response_object = AsyncMock(return_value=mock_response)
        impl.responses_store.update_response_object = AsyncMock()

        error_update_trace_ids = []
        original_update = impl.responses_store.update_response_object

        async def tracking_update(obj):
            span_ctx = trace.get_current_span().get_span_context()
            if span_ctx.trace_id != 0:
                error_update_trace_ids.append(span_ctx.trace_id)
            return await original_update(obj)

        impl.responses_store.update_response_object = tracking_update

        async def failing_loop(**kwargs):
            raise RuntimeError("simulated failure")

        with patch.object(impl, "_run_background_response_loop", side_effect=failing_loop):
            worker_task = create_detached_background_task(impl._background_worker())

            with tracer.start_as_current_span("failing-request"):
                request_trace = trace.get_current_span().get_span_context().trace_id
                impl._background_queue.put_nowait(
                    _BackgroundWorkItem(request_context=capture_request_context(), kwargs=dict(response_id="resp-err"))
                )

            await impl._background_queue.join()
            worker_task.cancel()
            try:
                await worker_task
            except asyncio.CancelledError:
                pass

        assert len(error_update_trace_ids) > 0, "Error handler should have made DB updates"
        for tid in error_update_trace_ids:
            assert tid == request_trace, "Error handler DB writes should be in the failing request's trace"


def _set_authenticated_user(user: User | None):
    """Simulate what ProviderDataMiddleware does for each request."""
    if user:
        PROVIDER_DATA_VAR.set({"__authenticated_user": user})
    else:
        PROVIDER_DATA_VAR.set(None)


class TestResponsesProviderDataPropagation:
    """Verify that PROVIDER_DATA_VAR flows correctly through the background worker queue.

    The responses worker processes the full response loop (LLM calls, tool execution,
    DB writes). All operations inside the worker must run with the originating
    request's auth identity, not whichever request first spawned the worker.
    """

    async def test_worker_runs_under_correct_user_identity(self):
        """Each queued response is processed under its originating user's identity."""
        impl = _make_responses_impl()

        alice = User(principal="alice", attributes={"roles": ["user"]})
        bob = User(principal="bob", attributes={"roles": ["user"]})

        observed_users: dict[str, User | None] = {}

        async def mock_response_loop(**kwargs):
            observed_users[kwargs["response_id"]] = get_authenticated_user()

        with patch.object(impl, "_run_background_response_loop", side_effect=mock_response_loop):
            worker_task = create_detached_background_task(impl._background_worker())

            _set_authenticated_user(alice)
            impl._background_queue.put_nowait(
                _BackgroundWorkItem(request_context=capture_request_context(), kwargs=dict(response_id="resp-alice"))
            )

            _set_authenticated_user(bob)
            impl._background_queue.put_nowait(
                _BackgroundWorkItem(request_context=capture_request_context(), kwargs=dict(response_id="resp-bob"))
            )

            await impl._background_queue.join()
            worker_task.cancel()
            try:
                await worker_task
            except asyncio.CancelledError:
                pass

        _set_authenticated_user(None)

        assert observed_users["resp-alice"] is not None, "Alice's request should have a user"
        assert observed_users["resp-bob"] is not None, "Bob's request should have a user"
        assert observed_users["resp-alice"].principal == "alice", "Alice's response should run as alice"
        assert observed_users["resp-bob"].principal == "bob", "Bob's response should run as bob"

    async def test_worker_does_not_leak_identity_between_items(self):
        """After processing one item, the worker returns to a clean state."""
        impl = _make_responses_impl()

        alice = User(principal="alice", attributes={"roles": ["user"]})

        user_after_processing: list[User | None] = []

        async def mock_response_loop(**kwargs):
            user_after_processing.append(get_authenticated_user())

        with patch.object(impl, "_run_background_response_loop", side_effect=mock_response_loop):
            worker_task = create_detached_background_task(impl._background_worker())

            # First item: enqueued by Alice
            _set_authenticated_user(alice)
            impl._background_queue.put_nowait(
                _BackgroundWorkItem(request_context=capture_request_context(), kwargs=dict(response_id="resp-1"))
            )

            # Second item: enqueued with no user (anonymous)
            _set_authenticated_user(None)
            impl._background_queue.put_nowait(
                _BackgroundWorkItem(request_context=capture_request_context(), kwargs=dict(response_id="resp-2"))
            )

            await impl._background_queue.join()
            worker_task.cancel()
            try:
                await worker_task
            except asyncio.CancelledError:
                pass

        assert user_after_processing[0] is not None, "First item should run as alice"
        assert user_after_processing[0].principal == "alice"
        assert user_after_processing[1] is None, "Second item should run as anonymous — alice's identity must not leak"

    async def test_error_handler_runs_under_correct_identity(self):
        """When processing fails, error-handling DB writes use the correct user."""
        impl = _make_responses_impl()

        bob = User(principal="bob", attributes={"roles": ["user"]})

        mock_response = OpenAIResponseObject(
            id="resp-err",
            created_at=1234567890,
            model="test-model",
            status="in_progress",
            output=[],
            store=True,
        )
        impl.responses_store.get_response_object = AsyncMock(return_value=mock_response)

        error_handler_users: list[User | None] = []
        original_update = impl.responses_store.update_response_object

        async def tracking_update(obj):
            error_handler_users.append(get_authenticated_user())
            return await original_update(obj)

        impl.responses_store.update_response_object = tracking_update

        async def failing_loop(**kwargs):
            raise RuntimeError("simulated failure")

        with patch.object(impl, "_run_background_response_loop", side_effect=failing_loop):
            worker_task = create_detached_background_task(impl._background_worker())

            _set_authenticated_user(bob)
            impl._background_queue.put_nowait(
                _BackgroundWorkItem(request_context=capture_request_context(), kwargs=dict(response_id="resp-err"))
            )

            await impl._background_queue.join()
            worker_task.cancel()
            try:
                await worker_task
            except asyncio.CancelledError:
                pass

        _set_authenticated_user(None)

        assert len(error_handler_users) > 0, "Error handler should have made DB updates"
        for user in error_handler_users:
            assert user is not None, "Error handler should have a user identity"
            assert user.principal == "bob", "Error handler should run as bob, not the worker's inherited identity"


# End of file
