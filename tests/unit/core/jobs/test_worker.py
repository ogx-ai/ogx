# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""Unit tests for worker job execution (the in-process pieces of the worker loop)."""

import asyncio
import json
import logging  # allow-direct-logging
import multiprocessing as mp
import os
import signal
import time
from contextlib import redirect_stderr
from unittest.mock import AsyncMock, patch

import pytest

from ogx.core.access_control.conditions import User
from ogx.core.jobs import worker
from ogx.core.jobs.models import JobRecord
from ogx.core.jobs.queue import JobQueue
from ogx.core.jobs.worker import WorkerConfig, WorkerPool, _execute_job, _worker_main
from ogx.core.request_headers import get_authenticated_user
from ogx.core.storage.datatypes import SqliteSqlStoreConfig
from ogx_api import ResourceNotFoundError
from ogx_api.common.job_types import JobStatus
from ogx_api.file_processors import ProcessFileResponse
from ogx_api.vector_io import Chunk


class _StubProcessor:
    """Minimal file processor that records its calls and returns a fixed result."""

    def __init__(self, fail: bool = False):
        self.fail = fail
        self.calls = []
        self.seen_user = None
        self.files_api = _FakeFilesApi()

    async def process_file(self, request, file=None):
        self.calls.append(request)
        self.seen_user = get_authenticated_user()
        if self.fail:
            raise RuntimeError("processing exploded")
        return ProcessFileResponse(
            chunks=[Chunk(content="hello", chunk_id="id1", chunk_metadata={})],
            metadata={"processor": "stub"},
        )


class _FakeFilesApi:
    def __init__(self):
        self.deleted = []
        self.cleanup_users = []

    async def openai_delete_file(self, request):
        self.deleted.append(request.file_id)
        self.cleanup_users.append(get_authenticated_user())


async def _lease_one(
    queue: JobQueue,
    authenticated_user: User | None = None,
    payload: dict | None = None,
    max_attempts: int = 1,
):
    record = await queue.enqueue(
        api="file_processors",
        provider_id="p1",
        method="process_file",
        payload=payload or {"request": {"file_id": "f1"}},
        authenticated_user=authenticated_user,
        max_attempts=max_attempts,
    )
    leased = await queue.lease("worker-A")
    assert leased is not None and leased.job_id == record.job_id
    return leased


async def test_execute_job_completes_and_serializes_result(queue: JobQueue):
    leased = await _lease_one(queue)
    impl = _StubProcessor()

    await _execute_job(queue, leased, impl, "worker-A")

    assert len(impl.calls) == 1
    assert impl.calls[0].file_id == "f1"

    done = await queue.get(leased.job_id)
    assert done.status == JobStatus.completed
    result = ProcessFileResponse.model_validate(done.result)
    assert result.chunks[0].content == "hello"
    assert result.metadata == {"processor": "stub"}


async def test_execute_job_marks_failed_on_exception(queue: JobQueue):
    leased = await _lease_one(queue)
    impl = _StubProcessor(fail=True)

    await _execute_job(queue, leased, impl, "worker-A")

    done = await queue.get(leased.job_id)
    assert done.status == JobStatus.failed
    assert "processing exploded" in done.error


async def test_execute_job_restores_authenticated_user(queue: JobQueue):
    user = User("alice", {"roles": ["member"]}, tenant_id="tenant-a")
    leased = await _lease_one(queue, authenticated_user=user)
    impl = _StubProcessor()

    await _execute_job(queue, leased, impl, "worker-A")

    assert impl.seen_user == user


async def test_execute_job_cleans_staged_file_after_success(queue: JobQueue):
    user = User("alice", {"roles": ["member"]}, tenant_id="tenant-a")
    leased = await _lease_one(
        queue,
        authenticated_user=user,
        payload={"request": {"file_id": "file-staged"}, "staged_file_id": "file-staged"},
    )
    impl = _StubProcessor()

    await _execute_job(queue, leased, impl, "worker-A")

    assert impl.files_api.deleted == ["file-staged"]
    assert impl.files_api.cleanup_users == [user]


async def test_reclaimed_final_attempt_cleans_staged_file(queue: JobQueue):
    user = User("alice", {"roles": ["member"]}, tenant_id="tenant-a")
    leased = await _lease_one(
        queue,
        authenticated_user=user,
        payload={"request": {"file_id": "file-staged"}, "staged_file_id": "file-staged"},
    )
    await queue.sql_store.update(
        queue.table_name,
        data={"lease_expires_at": 0},
        where={"job_id": leased.job_id},
    )
    impl = _StubProcessor()

    await worker._run_maintenance(
        queue,
        {("file_processors", "p1"): impl},
        purge_expired=False,
        worker_id="worker-B",
    )

    assert (await queue.get(leased.job_id)).status == JobStatus.failed
    assert impl.files_api.deleted == ["file-staged"]
    assert impl.files_api.cleanup_users == [user]


async def test_worker_maintenance_purges_expired_terminal_jobs(queue: JobQueue):
    record = await queue.enqueue(
        api="file_processors",
        provider_id="p1",
        method="process_file",
        payload={"request": {"file_id": "existing"}},
    )
    await queue.sql_store.update(
        queue.table_name,
        data={"status": JobStatus.completed.value, "updated_at": 0},
        where={"job_id": record.job_id},
    )

    await worker._run_maintenance(
        queue,
        {("file_processors", "p1"): _StubProcessor()},
        purge_expired=True,
    )

    assert await queue.get(record.job_id) is None


async def test_execute_job_keeps_staged_file_while_retry_is_scheduled(queue: JobQueue):
    leased = await _lease_one(
        queue,
        payload={"request": {"file_id": "file-staged"}, "staged_file_id": "file-staged"},
        max_attempts=2,
    )
    impl = _StubProcessor(fail=True)

    await _execute_job(queue, leased, impl, "worker-A")

    assert (await queue.get(leased.job_id)).status == JobStatus.scheduled
    assert impl.files_api.deleted == []


async def test_execute_job_cleans_staged_file_after_permanent_failure(queue: JobQueue):
    leased = await _lease_one(
        queue,
        payload={"request": {"file_id": "file-staged"}, "staged_file_id": "file-staged"},
    )
    impl = _StubProcessor(fail=True)

    await _execute_job(queue, leased, impl, "worker-A")

    assert (await queue.get(leased.job_id)).status == JobStatus.failed
    assert impl.files_api.deleted == ["file-staged"]


async def test_failed_terminal_cleanup_is_retried_by_maintenance(queue: JobQueue):
    leased = await _lease_one(
        queue,
        payload={"request": {"file_id": "file-staged"}, "staged_file_id": "file-staged"},
    )
    impl = _StubProcessor()
    original_delete = impl.files_api.openai_delete_file
    attempts = 0

    async def flaky_delete(request):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("temporary cleanup failure")
        await original_delete(request)

    impl.files_api.openai_delete_file = flaky_delete

    await _execute_job(queue, leased, impl, "worker-A")
    assert (await queue.get(leased.job_id)).cleaned_at is None

    await worker._run_maintenance(
        queue,
        {("file_processors", "p1"): impl},
        purge_expired=False,
        worker_id="worker-B",
    )

    assert impl.files_api.deleted == ["file-staged"]
    assert (await queue.get(leased.job_id)).cleaned_at is not None


async def test_cancelled_staged_upload_is_cleaned_by_maintenance(queue: JobQueue):
    record = await queue.enqueue(
        api="file_processors",
        provider_id="p1",
        method="process_file",
        payload={"request": {"file_id": "file-staged"}, "staged_file_id": "file-staged"},
    )
    await queue.cancel(record.job_id)
    impl = _StubProcessor()

    await worker._run_maintenance(
        queue,
        {("file_processors", "p1"): impl},
        purge_expired=False,
        worker_id="worker-A",
    )

    assert impl.files_api.deleted == ["file-staged"]
    assert (await queue.get(record.job_id)).cleaned_at is not None


async def test_cleanup_marks_already_deleted_staged_upload_complete(queue: JobQueue):
    record = await queue.enqueue(
        api="file_processors",
        provider_id="p1",
        method="process_file",
        payload={"request": {"file_id": "file-staged"}, "staged_file_id": "file-staged"},
    )
    await queue.sql_store.update(
        queue.table_name,
        data={"status": JobStatus.completed.value},
        where={"job_id": record.job_id},
    )
    impl = _StubProcessor()

    async def already_deleted(_request):
        raise ResourceNotFoundError("file-staged", resource_type="File")

    impl.files_api.openai_delete_file = already_deleted

    await worker._run_maintenance(
        queue,
        {("file_processors", "p1"): impl},
        purge_expired=False,
        worker_id="worker-A",
    )

    assert (await queue.get(record.job_id)).cleaned_at is not None


def test_worker_main_reraises_fatal_error(monkeypatch) -> None:
    def fail(coroutine):
        coroutine.close()
        raise RuntimeError("bootstrap exploded")

    monkeypatch.setattr(asyncio, "run", fail)
    monkeypatch.setattr(worker, "setup_logging", lambda levels: None)

    with pytest.raises(RuntimeError, match="bootstrap exploded"):
        _worker_main(WorkerConfig(jobs_backend="sql_default"), object(), 999_999)


async def _run_logging_worker(config, stop_event, parent_pid) -> None:
    queue = AsyncMock(spec=JobQueue)
    queue.claim_cleanup.return_value = []
    record = JobRecord(
        job_id="job-x",
        api="file_processors",
        provider_id="p1",
        method="process_file",
        payload={"request": {"file_id": "f1"}},
    )
    worker.logger.debug("Worker debug")
    await _execute_job(queue, record, _StubProcessor(fail=True), "worker-A")
    raise RuntimeError("bootstrap exploded")


def _logging_worker_process(config: WorkerConfig, stop_event, stderr_path: str) -> None:
    with (
        open(stderr_path, "w") as stderr,
        redirect_stderr(stderr),
        patch.object(worker, "_run_worker", _run_logging_worker),
    ):
        try:
            _worker_main(config, stop_event, os.getpid())
        except RuntimeError as exc:
            if str(exc) != "bootstrap exploded":
                raise


@pytest.mark.parametrize(
    ("category_levels", "env_levels", "debug_expected"),
    [
        (None, "core=info", False),
        ({"core": logging.DEBUG, "root": logging.WARNING}, "core=error", True),
    ],
)
def test_spawned_worker_uses_configured_logging(tmp_path, monkeypatch, category_levels, env_levels, debug_expected):
    stderr_path = tmp_path / "stderr.log"
    log_path = tmp_path / "worker.log"
    monkeypatch.setenv("OGX_LOG_FORMAT", "json")
    monkeypatch.setenv("OGX_LOGGING", env_levels)
    monkeypatch.setenv("OGX_LOG_FILE", str(log_path))
    config = WorkerConfig(jobs_backend="sql_default", category_levels=category_levels)
    ctx = mp.get_context("spawn")
    stop_event = ctx.Event()
    process = ctx.Process(target=_logging_worker_process, args=(config, stop_event, str(stderr_path)))
    process.start()
    process.join(timeout=60)
    if process.is_alive():
        process.kill()
        process.join()
        pytest.fail("worker did not exit")
    assert process.exitcode == 0

    records = [json.loads(line) for line in stderr_path.read_text().splitlines()]
    events = {record["event"]: record for record in records}
    assert ("Worker debug" in events) is debug_expected
    assert events["Job execution failed"]["error"] == "processing exploded"
    assert events["Job execution failed"]["job_id"] == "job-x"
    assert "bootstrap exploded" in events["Worker process crashed"]["traceback"]
    assert "processing exploded" in log_path.read_text()


def test_worker_pool_passes_configured_category_levels(monkeypatch) -> None:
    levels = {"core": logging.DEBUG, "root": logging.WARNING}
    monkeypatch.setattr(worker, "get_configured_category_levels", lambda: levels)
    pool = WorkerPool(jobs_backend="sql_default", jobs_table="jobs", num_workers=1)
    pool.register(
        worker.ProviderDescriptor(
            api="file_processors",
            provider_id="p1",
            provider_type="inline::pypdf",
            module="provider.module",
            config_class="provider.Config",
        )
    )
    captured = []

    def fail_spawn():
        captured.append(pool._config)
        raise RuntimeError("spawn failed")

    monkeypatch.setattr(pool, "_spawn_process", fail_spawn)
    with pytest.raises(RuntimeError, match="spawn failed"):
        pool.start()
    assert captured[0] is not None
    assert captured[0].category_levels == levels


class _FakeProcess:
    def __init__(self, alive: bool):
        self.alive = alive
        self.joined = False

    def is_alive(self):
        return self.alive

    def join(self, timeout=None):
        self.joined = True

    def terminate(self):
        self.alive = False


class _FakeStopEvent:
    def __init__(self, stopped: bool = False):
        self.stopped = stopped

    def is_set(self):
        return self.stopped


def test_worker_pool_restarts_dead_slots_with_backoff(monkeypatch) -> None:
    pool = WorkerPool(jobs_backend="sql_default", jobs_table="jobs", num_workers=2)
    dead = _FakeProcess(alive=False)
    healthy = _FakeProcess(alive=True)
    replacement = _FakeProcess(alive=True)
    pool._processes = [dead, healthy]
    pool._restart_failures = [0, 0]
    pool._next_restart_at = [0.0, 0.0]
    pool._started_at = [0.0, 0.0]
    pool._stop_event = _FakeStopEvent()
    pool._started = True
    spawned = []

    def spawn():
        spawned.append(replacement)
        return replacement

    monkeypatch.setattr(pool, "_spawn_process", spawn)

    pool._maintain_workers(now=10.0)

    assert dead.joined
    assert pool._processes == [replacement, healthy]
    assert spawned == [replacement]
    assert pool.is_healthy

    replacement.alive = False
    pool._maintain_workers(now=10.5)
    assert spawned == [replacement]


def test_worker_pool_does_not_restart_after_stop(monkeypatch) -> None:
    pool = WorkerPool(jobs_backend="sql_default", jobs_table="jobs", num_workers=1)
    pool._processes = [_FakeProcess(alive=False)]
    pool._restart_failures = [0]
    pool._next_restart_at = [0.0]
    pool._started_at = [0.0]
    pool._stop_event = _FakeStopEvent(stopped=True)
    pool._started = True

    monkeypatch.setattr(pool, "_spawn_process", lambda: pytest.fail("worker restarted during shutdown"))

    pool._maintain_workers(now=10.0)
    assert not pool.is_healthy


def test_worker_pool_without_registered_workers_is_healthy() -> None:
    pool = WorkerPool(jobs_backend="sql_default", jobs_table="jobs", num_workers=1)

    assert pool.is_healthy


def test_worker_pool_cleans_up_partial_start_failure(monkeypatch) -> None:
    pool = WorkerPool(jobs_backend="sql_default", jobs_table="jobs", num_workers=2)
    pool.register(
        worker.ProviderDescriptor(
            api="file_processors",
            provider_id="p1",
            provider_type="inline::pypdf",
            module="provider.module",
            config_class="provider.Config",
        )
    )
    first = _FakeProcess(alive=True)
    calls = 0

    def spawn():
        nonlocal calls
        calls += 1
        if calls == 1:
            return first
        raise RuntimeError("spawn failed")

    monkeypatch.setattr(pool, "_spawn_process", spawn)

    with pytest.raises(RuntimeError, match="spawn failed"):
        pool.start()

    assert first.joined
    assert not first.alive
    assert pool._processes == []
    assert not pool._started


def _orphan_test_server(handoff: mp.Queue, config: WorkerConfig) -> None:
    """Stands in for the server: spawns a production worker process, then idles.

    Mirrors WorkerPool._spawn_process (same entrypoint, same arguments, daemon
    worker) minus the pool machinery this test does not need.
    """
    ctx = mp.get_context("spawn")
    stop_event = ctx.Event()
    proc = ctx.Process(target=_worker_main, args=(config, stop_event, os.getpid()), daemon=True)
    proc.start()
    handoff.put(proc.pid)
    time.sleep(600)


def _proc_state(pid: int) -> str | None:
    """The process state character from /proc/<pid>/stat, or None if unavailable.

    'Z' means the process has exited but has not been reaped by its parent
    yet; 'R', 'S', 'D', 'T' and the rest mean it is still running.
    """
    try:
        with open(f"/proc/{pid}/stat") as stat_file:
            # Fields are "pid (comm) state ..."; comm may contain spaces and
            # parentheses, so split on the last ')' to reach the state field.
            return stat_file.read().rsplit(")", 1)[1].split()[0]
    except OSError:
        return None


def _proc_alive(pid: int) -> bool:
    """Whether the process is still running.

    An exited-but-not-yet-reaped process (a zombie) still answers signal 0.
    When the stand-in server is SIGKILLed the worker is re-parented to an
    init-like process that may not reap it promptly under load, so without
    consulting the process state a worker that exited on time can read as
    alive for the whole polling window.
    """
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    state = _proc_state(pid)
    if state is None:
        # No /proc (non-Linux), or the process was reaped between the two
        # calls; signal 0 alone is the best available answer.
        return True
    return state != "Z"


def _proc_report(pid: int) -> str:
    """Best-effort snapshot of a process for diagnosing a worker that will not exit.

    ppid shows whether the kernel re-parented the worker after its server
    died; wchan names the kernel function it is sleeping in — a timer or
    futex wait means the poll loop is turning (and the recorded-parent
    check is passing), while an I/O wait would point at a hung store
    operation.
    """
    state, ppid = "?", "?"
    try:
        with open(f"/proc/{pid}/stat") as stat_file:
            fields = stat_file.read().rsplit(")", 1)[1].split()
        state, ppid = fields[0], fields[1]
    except (OSError, IndexError):
        pass
    try:
        with open(f"/proc/{pid}/wchan") as wchan_file:
            wchan = wchan_file.read().strip() or "-"
    except OSError:
        wchan = "?"
    load1, load5, load15 = os.getloadavg()
    return f"state={state} ppid={ppid} wchan={wchan} loadavg={load1:.2f},{load5:.2f},{load15:.2f} cpus={os.cpu_count()}"


def test_worker_exits_when_parent_server_dies(tmp_path) -> None:
    """A worker whose server dies exits on its own instead of running forever.

    A stand-in "server" process spawns a real production worker (_worker_main,
    the same entrypoint WorkerPool spawns) against a file-based SQL queue with
    no providers. SIGKILLs the server (no shutdown path runs, as with a
    harness port-kill) and asserts the worker — which only its dead parent
    could have signalled — detects the re-parenting and exits on its own.
    Waits for the queue file first, because the spawn child only becomes a
    production worker (queue initialized) once it has connected to the
    store, well after the process exists.
    """
    config = WorkerConfig(
        backends={"sql_default": SqliteSqlStoreConfig(db_path=str(tmp_path / "jobs.db"))},
        jobs_backend="sql_default",
    )
    ctx = mp.get_context("spawn")
    handoff = ctx.Queue()
    server = ctx.Process(target=_orphan_test_server, args=(handoff, config))
    server.start()

    worker_pid: int | None = None
    try:
        worker_pid = handoff.get(timeout=120)
        queue_db = tmp_path / "jobs.db"

        deadline = time.monotonic() + 120
        while not queue_db.exists() and time.monotonic() < deadline:
            time.sleep(0.2)
        assert queue_db.exists(), "worker never connected to the queue"

        assert _proc_alive(worker_pid), "worker died before the parent was killed"

        os.kill(server.pid, signal.SIGKILL)

        # While waiting, report the worker's state, re-parent pid, sleep
        # channel, and the runner's load, so a failure carries the evidence:
        # a timer/futex wchan under a changed ppid means the poll loop is
        # turning while the recorded-parent check passes; an I/O wchan would
        # mean a hung store operation.
        deadline = time.monotonic() + 60
        last_report = 0.0
        while _proc_alive(worker_pid) and time.monotonic() < deadline:
            now = time.monotonic()
            if now - last_report >= 5.0:
                print(f"worker {worker_pid} has not exited yet: {_proc_report(worker_pid)}")
                last_report = now
            time.sleep(0.1)
        assert not _proc_alive(worker_pid), f"worker outlived its server: {_proc_report(worker_pid)}"
    finally:
        if worker_pid is not None and _proc_alive(worker_pid):
            os.kill(worker_pid, signal.SIGKILL)
        server.join(timeout=10)
        if server.is_alive():
            server.kill()
            server.join(timeout=5)


def test_worker_exits_when_recorded_parent_is_not_its_parent(tmp_path) -> None:
    """A worker whose recorded parent pid is not its actual parent exits promptly.

    Regression for the startup capture race: the worker used to record
    os.getppid() after queue initialization, so a parent that died during
    startup left it holding the re-parent target's pid — a value its own
    check can never detect as changed — and it kept running forever while
    polling an empty queue. The spawner now passes its pid explicitly; this
    test hands the worker a pid that was never its parent's and asserts it
    exits on its own, unprompted, without any signal.
    """
    config = WorkerConfig(
        backends={"sql_default": SqliteSqlStoreConfig(db_path=str(tmp_path / "jobs.db"))},
        jobs_backend="sql_default",
    )
    ctx = mp.get_context("spawn")
    stop_event = ctx.Event()
    proc = ctx.Process(target=_worker_main, args=(config, stop_event, 999_999), daemon=True)
    proc.start()
    try:
        proc.join(timeout=60)
        assert not proc.is_alive(), "worker with a non-parent recorded pid never exited"
        assert proc.exitcode == 0, f"worker exited abnormally: {proc.exitcode}"
    finally:
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=5)
