# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

# Regression tests for https://github.com/ogx-ai/ogx/issues/6969 and
# https://github.com/ogx-ai/ogx/issues/6971.
#
# Each MCP session holds anyio cancel scopes: the transport client's task group
# and the ClientSession's task group. anyio only lets a task leave a cancel scope
# when it is that task's current (innermost) scope. When the request task entered
# every session's scopes, closing the oldest session first failed with "Attempted
# to exit a cancel scope that isn't the current task's current cancel scope" and
# left the task with scopes it never left (#6969). MCPSessionManager now opens each
# session in an owner task that enters and leaves that session's scopes itself
# (#6971), so the order of closing no longer matters and no scope is left by a
# task that did not enter it.

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import anyio
import httpx2
import pytest

from ogx.core.datatypes import AuthenticationRequiredError
from ogx.providers.utils.tools import mcp
from ogx.providers.utils.tools.mcp import MCPSessionManager


class _FakeMCPContext:
    """Stands in for the MCP SDK client/session contexts.

    Enters a real anyio task group in the calling task, like the task groups
    of ``streamable_http_client``/``sse_client`` and ``ClientSession``, so the
    cancel-scope rules the test relies on are the real ones. ``exited`` is set
    only after the scope is left successfully, so a swallowed close error
    leaves it False.
    """

    def __init__(self) -> None:
        self._task_group = anyio.create_task_group()
        self.exited = False
        self.entered_in: asyncio.Task[Any] | None = None
        self.exited_in: asyncio.Task[Any] | None = None

    async def __aenter__(self) -> "_FakeMCPContext":
        await self._task_group.__aenter__()
        self.entered_in = asyncio.current_task()
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self._task_group.__aexit__(None, None, None)
        self.exited = True
        self.exited_in = asyncio.current_task()


def _make_manager(contexts: list[_FakeMCPContext]) -> MCPSessionManager:
    manager = MCPSessionManager()

    async def fake_create_session(
        endpoint: str, headers: dict[str, str], endpoint_pins: dict[str, str] | None = None
    ) -> tuple[Any, Any, Any]:
        client_ctx = _FakeMCPContext()
        await client_ctx.__aenter__()
        session = _FakeMCPContext()
        await session.__aenter__()
        contexts.extend((client_ctx, session))
        return session, client_ctx, session

    manager._create_session = fake_create_session  # type: ignore[method-assign]
    return manager


def test_aexit_leaves_all_scopes_of_a_multi_server_request() -> None:
    """Two servers in one request: every session's scopes must actually be left.

    With the oldest-first close order the oldest session's scope exits fail
    while the newest session's scopes are still open, so those contexts are
    never marked exited and the task is left with unexited cancel scopes.
    """
    contexts: list[_FakeMCPContext] = []

    async def scenario() -> None:
        manager = _make_manager(contexts)
        async with manager:
            await manager.get_session("http://127.0.0.1:3101", {})
            await manager.get_session("http://127.0.0.1:3102", {})

    anyio.run(scenario)

    assert len(contexts) == 4
    assert all(ctx.exited for ctx in contexts), "some MCP session scopes were never left"


def test_aexit_leaves_the_scopes_of_a_single_session() -> None:
    contexts: list[_FakeMCPContext] = []

    async def scenario() -> None:
        manager = _make_manager(contexts)
        async with manager:
            await manager.get_session("http://127.0.0.1:3101", {})

    anyio.run(scenario)

    assert len(contexts) == 2
    assert all(ctx.exited for ctx in contexts)


def _owner_tasks_still_running() -> list[asyncio.Task[Any]]:
    return [task for task in asyncio.all_tasks() if task.get_name().startswith("mcp-session-owner") and not task.done()]


def test_each_scope_is_left_by_the_task_that_entered_it() -> None:
    """Sessions opened from different tasks, as with parallel tool calls, are all closed.

    When the request task entered the scopes, a session opened from another task could
    not have its scopes left by the request task at all.
    """
    contexts: list[_FakeMCPContext] = []

    async def scenario() -> None:
        manager = _make_manager(contexts)
        async with manager:
            async with anyio.create_task_group() as tg:
                tg.start_soon(manager.get_session, "http://127.0.0.1:3101", {})
                tg.start_soon(manager.get_session, "http://127.0.0.1:3102", {})
        assert _owner_tasks_still_running() == []

    anyio.run(scenario)

    assert len(contexts) == 4
    assert all(ctx.exited for ctx in contexts)
    assert all(ctx.exited_in is ctx.entered_in for ctx in contexts)
    assert all(
        ctx.entered_in is not None and ctx.entered_in.get_name().startswith("mcp-session-owner") for ctx in contexts
    )


def test_get_session_reuses_the_open_session() -> None:
    contexts: list[_FakeMCPContext] = []

    async def scenario() -> None:
        manager = _make_manager(contexts)
        async with manager:
            first = await manager.get_session("http://127.0.0.1:3101", {})
            second = await manager.get_session("http://127.0.0.1:3101", {})
            assert first is second

    anyio.run(scenario)

    assert len(contexts) == 2
    assert all(ctx.exited for ctx in contexts)


def _http_status_error(status_code: int, url: str) -> httpx2.HTTPStatusError:
    request = httpx2.Request("GET", url)
    response = httpx2.Response(status_code, request=request)
    return httpx2.HTTPStatusError(f"HTTP {status_code}", request=request, response=response)


def test_open_failure_reaches_the_caller(monkeypatch: pytest.MonkeyPatch) -> None:
    """The owner runs the real connection logic: streamable HTTP answers 404, so the manager
    falls back to SSE, which answers 401. The caller gets AuthenticationRequiredError."""
    attempts: list[str] = []

    @asynccontextmanager
    async def streamable_http_404(url: str, **kwargs: Any) -> AsyncIterator[Any]:
        attempts.append("streamable_http")
        raise _http_status_error(404, url)
        yield

    @asynccontextmanager
    async def sse_401(url: str, **kwargs: Any) -> AsyncIterator[Any]:
        attempts.append("sse")
        raise _http_status_error(401, url)
        yield

    monkeypatch.setattr(mcp, "streamable_http_client", streamable_http_404)
    monkeypatch.setattr(mcp, "sse_client", sse_401)

    async def scenario() -> None:
        manager = MCPSessionManager()
        async with manager:
            for _ in range(2):
                with pytest.raises(AuthenticationRequiredError):
                    await manager.get_session("http://127.0.0.1:3199/mcp", {})
            assert manager._owner_tasks == {}
        assert _owner_tasks_still_running() == []

    anyio.run(scenario)

    # A failed open is not cached, so the second call tries both transports again.
    assert attempts == ["streamable_http", "sse", "streamable_http", "sse"]


def test_caller_cancelled_while_the_session_opens() -> None:
    """A request cancelled before its session is ready does not leave the owner running."""
    contexts: list[_FakeMCPContext] = []

    async def scenario() -> None:
        manager = MCPSessionManager()

        async def hanging_create_session(
            endpoint: str, headers: dict[str, str], endpoint_pins: dict[str, str] | None = None
        ) -> tuple[Any, Any, Any]:
            client_ctx = _FakeMCPContext()
            contexts.append(client_ctx)
            async with client_ctx:
                await asyncio.Event().wait()
            raise AssertionError("unreachable")

        manager._create_session = hanging_create_session  # type: ignore[method-assign]
        async with manager:
            with anyio.move_on_after(0.05):
                await manager.get_session("http://127.0.0.1:3101", {})
        assert _owner_tasks_still_running() == []

    anyio.run(scenario)

    assert len(contexts) == 1
    assert contexts[0].exited
    assert contexts[0].exited_in is contexts[0].entered_in


def test_request_cancelled_after_the_session_opened() -> None:
    contexts: list[_FakeMCPContext] = []
    opened = asyncio.Event

    async def scenario() -> None:
        ready = opened()

        async def request() -> None:
            manager = _make_manager(contexts)
            async with manager:
                await manager.get_session("http://127.0.0.1:3101", {})
                ready.set()
                await asyncio.Event().wait()

        task = asyncio.create_task(request())
        await ready.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert _owner_tasks_still_running() == []

    anyio.run(scenario)

    assert len(contexts) == 2
    assert all(ctx.exited for ctx in contexts)
    assert all(ctx.exited_in is ctx.entered_in for ctx in contexts)


class _SlowCloseContext(_FakeMCPContext):
    """A session whose close waits until it is released, like a slow transport shutdown."""

    def __init__(self, closing: asyncio.Event) -> None:
        super().__init__()
        self._closing = closing

    async def __aexit__(self, *exc_info: object) -> None:
        self._closing.set()
        try:
            await asyncio.Event().wait()
        finally:
            try:
                # Cleanup that an anyio cancellation does not stop, like a transport sending its DELETE.
                with anyio.CancelScope(shield=True):
                    await anyio.sleep(0.05)
            finally:
                await super().__aexit__(*exc_info)


@pytest.mark.parametrize("cancel_with", ["task.cancel", "anyio cancel scope", "task.cancel twice"])
def test_request_cancelled_while_sessions_close(cancel_with: str) -> None:
    """Cancelling the request during teardown waits for the owners to close their sessions.

    An anyio cancel scope, which is how Starlette cancels a request whose client went away,
    cancels the task again at every await. A further ``task.cancel()`` while the owners are
    closing is passed on to them and ends the wait; the owners still finish closing.
    """
    client_contexts: list[_FakeMCPContext] = []
    sessions: list[_SlowCloseContext] = []

    async def scenario() -> None:
        closing = asyncio.Event()
        manager = MCPSessionManager()

        async def slow_create_session(
            endpoint: str, headers: dict[str, str], endpoint_pins: dict[str, str] | None = None
        ) -> tuple[Any, Any, Any]:
            client_ctx = _FakeMCPContext()
            await client_ctx.__aenter__()
            session = _SlowCloseContext(closing)
            await session.__aenter__()
            client_contexts.append(client_ctx)
            sessions.append(session)
            return session, client_ctx, session

        manager._create_session = slow_create_session  # type: ignore[method-assign]
        scope = anyio.CancelScope()
        owners: list[asyncio.Task[None]] = []
        continued_after_scope = False

        async def request() -> None:
            nonlocal continued_after_scope
            with scope:
                async with manager:
                    await manager.get_session("http://127.0.0.1:3101", {})
                    owners.extend(manager._owner_tasks)
            continued_after_scope = True

        task = asyncio.create_task(request())
        await closing.wait()
        if cancel_with.startswith("anyio"):
            scope.cancel()
        else:
            task.cancel()
        cancelled_twice = cancel_with == "task.cancel twice"
        if cancelled_twice:
            await asyncio.sleep(0.01)
            task.cancel()

        if cancel_with == "anyio cancel scope":
            await task
            assert continued_after_scope
        else:
            with pytest.raises(asyncio.CancelledError):
                await task
            assert not continued_after_scope
        if not cancelled_twice:
            assert _owner_tasks_still_running() == []
        await asyncio.wait(owners)

    anyio.run(scenario)

    # The session's close was cancelled, and the owner still closed the transport client.
    assert len(client_contexts) == 1
    assert sessions[0].exited_in is sessions[0].entered_in
    assert client_contexts[0].exited
    assert client_contexts[0].exited_in is client_contexts[0].entered_in


def test_a_cancelled_exit_does_not_wait_forever_for_an_owner(monkeypatch: pytest.MonkeyPatch) -> None:
    """An owner whose close absorbs the cancellation and keeps waiting (a DELETE that never
    finishes) holds up a cancelled request only for the grace period, and is then cancelled
    again."""
    monkeypatch.setattr(mcp, "_OWNER_CANCEL_GRACE_SECONDS", 0.05)

    async def scenario() -> None:
        closing = asyncio.Event()
        release = asyncio.Event()
        cancelled_again = asyncio.Event()

        class _StuckCloseContext(_FakeMCPContext):
            async def __aexit__(self, *exc_info: object) -> None:
                closing.set()
                try:
                    await release.wait()
                except asyncio.CancelledError:
                    try:
                        await release.wait()
                    except asyncio.CancelledError:
                        cancelled_again.set()
                        raise
                    finally:
                        await super().__aexit__(*exc_info)

        manager = MCPSessionManager()

        async def create_session(
            endpoint: str, headers: dict[str, str], endpoint_pins: dict[str, str] | None = None
        ) -> tuple[Any, Any, Any]:
            client_ctx = _FakeMCPContext()
            await client_ctx.__aenter__()
            session = _StuckCloseContext()
            await session.__aenter__()
            return session, client_ctx, session

        manager._create_session = create_session  # type: ignore[method-assign]
        scope = anyio.CancelScope()
        owners: list[asyncio.Task[None]] = []

        async def request() -> None:
            with scope:
                async with manager:
                    await manager.get_session("http://127.0.0.1:3101", {})
                    owners.extend(manager._owner_tasks)

        task = asyncio.create_task(request())
        await closing.wait()
        scope.cancel()
        try:
            with anyio.fail_after(2):
                await task
        finally:
            release.set()
        await asyncio.wait(owners)
        assert cancelled_again.is_set()

    anyio.run(scenario)


class _FailingCloseContext(_FakeMCPContext):
    async def __aexit__(self, *exc_info: object) -> None:
        await super().__aexit__(*exc_info)
        raise RuntimeError("transport already closed")


def test_a_failed_close_does_not_stop_the_other_sessions_closing() -> None:
    contexts: list[_FakeMCPContext] = []

    async def scenario() -> None:
        manager = MCPSessionManager()

        async def create_session(
            endpoint: str, headers: dict[str, str], endpoint_pins: dict[str, str] | None = None
        ) -> tuple[Any, Any, Any]:
            client_ctx = _FakeMCPContext()
            await client_ctx.__aenter__()
            session = _FailingCloseContext() if endpoint.endswith("3101") else _FakeMCPContext()
            await session.__aenter__()
            contexts.extend((client_ctx, session))
            return session, client_ctx, session

        manager._create_session = create_session  # type: ignore[method-assign]
        async with manager:
            await manager.get_session("http://127.0.0.1:3101", {})
            await manager.get_session("http://127.0.0.1:3102", {})
        assert _owner_tasks_still_running() == []

    anyio.run(scenario)

    assert len(contexts) == 4
    assert all(ctx.exited for ctx in contexts)


class _CrashableContext(_FakeMCPContext):
    """A transport whose background task can fail after the session opened, and that takes
    a moment to close."""

    finished_cleanup = False

    def crash(self) -> None:
        self._task_group.start_soon(self._fail)

    async def _fail(self) -> None:
        raise RuntimeError("transport failed")

    async def __aexit__(self, *exc_info: object) -> None:
        try:
            # Cleanup that the transport's own failure does not stop, like sending its DELETE.
            with anyio.CancelScope(shield=True):
                await anyio.sleep(0.05)
            self.finished_cleanup = True
        finally:
            await super().__aexit__(*exc_info)


def test_a_session_whose_transport_failed_is_replaced() -> None:
    """Once the owner starts closing a session because its transport failed, the next
    get_session() opens a new one, even while the old transport is still closing. Closing
    the manager does not cut the old transport's cleanup short."""
    client_contexts: list[_CrashableContext] = []

    async def scenario() -> None:
        manager = MCPSessionManager()

        async def create_session(
            endpoint: str, headers: dict[str, str], endpoint_pins: dict[str, str] | None = None
        ) -> tuple[Any, Any, Any]:
            client_ctx = _CrashableContext()
            await client_ctx.__aenter__()
            session = _FakeMCPContext()
            await session.__aenter__()
            client_contexts.append(client_ctx)
            return session, client_ctx, session

        manager._create_session = create_session  # type: ignore[method-assign]
        async with manager:
            first = await manager.get_session("http://127.0.0.1:3101", {})
            (owner,) = manager._owner_tasks
            ((_, _, stop),) = manager._sessions.values()
            client_contexts[0].crash()
            with anyio.fail_after(1):
                while not stop.is_set():
                    await asyncio.sleep(0)
            assert not owner.done()
            second = await manager.get_session("http://127.0.0.1:3101", {})
            assert second is not first
        assert _owner_tasks_still_running() == []

    anyio.run(scenario)

    assert len(client_contexts) == 2
    assert client_contexts[0].finished_cleanup
    assert client_contexts[1].exited


@pytest.mark.parametrize("close_when", ["owner not started yet", "session opening"])
def test_no_session_is_opened_once_the_manager_closes(close_when: str) -> None:
    """Two requests for one endpoint wait for the session, and the manager closes.

    Neither request gets a session and none is left waiting. No owner is left running: the
    second request must not start an owner after the manager collected the ones to close.
    """
    started = 0

    async def scenario() -> None:
        nonlocal started
        manager = MCPSessionManager()

        async def hanging_create_session(
            endpoint: str, headers: dict[str, str], endpoint_pins: dict[str, str] | None = None
        ) -> tuple[Any, Any, Any]:
            nonlocal started
            started += 1
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

        manager._create_session = hanging_create_session  # type: ignore[method-assign]
        await manager.__aenter__()
        getters = [asyncio.create_task(manager.get_session("http://127.0.0.1:3101", {})) for _ in range(2)]
        if close_when == "session opening":
            with anyio.fail_after(1):
                while started == 0:
                    await asyncio.sleep(0)
        else:
            # The first request has created its owner task, which has not run yet.
            await asyncio.sleep(0)
        await manager.__aexit__(None, None, None)
        results = await asyncio.gather(*getters, return_exceptions=True)
        assert all(isinstance(result, RuntimeError) for result in results), results
        assert _owner_tasks_still_running() == []

    anyio.run(scenario)

    assert started == (1 if close_when == "session opening" else 0)


def test_a_session_that_opens_as_the_manager_closes_is_not_handed_out() -> None:
    contexts: list[_FakeMCPContext] = []

    async def scenario() -> None:
        manager = MCPSessionManager()
        opened = asyncio.Event()

        async def create_session(
            endpoint: str, headers: dict[str, str], endpoint_pins: dict[str, str] | None = None
        ) -> tuple[Any, Any, Any]:
            client_ctx = _FakeMCPContext()
            await client_ctx.__aenter__()
            session = _FakeMCPContext()
            await session.__aenter__()
            contexts.extend((client_ctx, session))
            opened.set()
            return session, client_ctx, session

        manager._create_session = create_session  # type: ignore[method-assign]
        await manager.__aenter__()
        getter = asyncio.create_task(manager.get_session("http://127.0.0.1:3101", {}))
        # Resumes after the owner opened the session and before the getter does.
        await opened.wait()
        await manager.__aexit__(None, None, None)
        with pytest.raises(RuntimeError, match="closed"):
            await getter
        assert manager._sessions == {}
        assert _owner_tasks_still_running() == []

    anyio.run(scenario)

    assert len(contexts) == 2
    assert all(ctx.exited for ctx in contexts)


def test_a_closed_manager_opens_no_sessions() -> None:
    async def scenario() -> None:
        manager = _make_manager([])
        async with manager:
            pass
        with pytest.raises(RuntimeError, match="closed"):
            await manager.get_session("http://127.0.0.1:3101", {})
        async with manager:
            with pytest.raises(RuntimeError, match="closed"):
                await manager.get_session("http://127.0.0.1:3101", {})

    anyio.run(scenario)


def test_an_exit_does_not_wait_forever_for_an_owner_that_was_opening(monkeypatch: pytest.MonkeyPatch) -> None:
    """The caller of get_session() is cancelled while the session opens, and the manager exits
    right after, so the owner sees a single cancellation. Its cleanup absorbs it and hangs (a
    DELETE that never finishes); the exit waits only for the grace period and cancels it again."""
    monkeypatch.setattr(mcp, "_OWNER_CANCEL_GRACE_SECONDS", 0.05)

    async def scenario() -> None:
        release = asyncio.Event()
        cancelled_again = asyncio.Event()
        manager = MCPSessionManager()

        async def create_session(
            endpoint: str, headers: dict[str, str], endpoint_pins: dict[str, str] | None = None
        ) -> tuple[Any, Any, Any]:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                try:
                    await release.wait()
                except asyncio.CancelledError:
                    cancelled_again.set()
                    raise
            raise AssertionError("unreachable")

        manager._create_session = create_session  # type: ignore[method-assign]
        owners: list[asyncio.Task[None]] = []
        try:
            with anyio.fail_after(2):
                async with manager:
                    with anyio.move_on_after(0.01):
                        await manager.get_session("http://127.0.0.1:3101", {})
                    owners.extend(manager._owner_tasks)
        finally:
            release.set()
        await asyncio.wait(owners)
        assert cancelled_again.is_set()

    anyio.run(scenario)
