# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

import asyncio
import atexit
import concurrent.futures
import contextlib
import inspect
import json
import logging  # allow-direct-logging
import os
import queue
import sys
import threading
import typing
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Generator, Mapping
from enum import Enum
from io import BytesIO
from pathlib import Path
from types import TracebackType
from typing import Any, TypeVar, Union, get_args, get_origin

import httpx  # allow-direct-httpx: builds httpx responses consumed by the generated (httpx-based) ogx-client SDK
import yaml
from fastapi import Response as FastAPIResponse

from ogx.core.utils.type_inspection import is_body_param, is_unwrapped_body_param

try:
    from ogx_client import (
        NOT_GIVEN,
        APIResponse,
        AsyncAPIResponse,
        AsyncOgxClient,
        AsyncStream,
        OgxClient,
    )
except ImportError as e:
    raise ImportError("ogx-client is not installed. Please install it with `uv pip install ogx[client]`.") from e

from pydantic import BaseModel, TypeAdapter
from rich.console import Console
from termcolor import cprint

from ogx.core.build import print_pip_install_help
from ogx.core.configure import parse_and_maybe_upgrade_config
from ogx.core.request_headers import PROVIDER_DATA_VAR, request_provider_data_context, stamp_test_id_into_headers
from ogx.core.resolver import ProviderRegistry
from ogx.core.server.routes import RouteImpls, find_matching_route, initialize_route_impls
from ogx.core.stack import Stack, get_stack_run_config_from_distro, replace_env_vars
from ogx.core.testing_context import TEST_CONTEXT, reset_test_context, sync_test_context_from_provider_data
from ogx.core.utils.config import redact_sensitive_fields
from ogx.core.utils.context import preserve_contexts_async_generator
from ogx.core.utils.exec import in_notebook
from ogx.log import get_logger, setup_logging
from ogx.providers.utils.files.response import response_body_bytes
from ogx_api.common.upload_limits import PreReadUploadFile

logger = get_logger(name=__name__, category="core")

T = TypeVar("T")

_INIT_TIMEOUT: float = 60.0
_SHUTDOWN_TIMEOUT: float = 10.0
_CLEANUP_TIMEOUT: float = 5.0
_HANG_GUARD_TIMEOUT: float = 600.0
_STREAM_HEARTBEAT_INTERVAL: float = 1.0


def convert_pydantic_to_json_value(value: Any) -> Any:
    """Recursively convert Pydantic models, enums, and nested structures to JSON-serializable values.

    Args:
        value: A value that may be an Enum, list, dict, BaseModel, or primitive.

    Returns:
        A JSON-serializable representation of the value.
    """
    if isinstance(value, Enum):
        return value.value
    elif isinstance(value, list):
        return [convert_pydantic_to_json_value(item) for item in value]
    elif isinstance(value, dict):
        return {k: convert_pydantic_to_json_value(v) for k, v in value.items()}
    elif isinstance(value, BaseModel):
        return json.loads(value.model_dump_json())
    else:
        return value


def convert_to_pydantic(annotation: Any, value: Any) -> Any:
    """Convert a raw value to the appropriate Pydantic model based on the type annotation.

    Args:
        annotation: The type annotation to validate against.
        value: The raw value to convert.

    Returns:
        The validated and converted value matching the annotation type.
    """
    if isinstance(annotation, type) and annotation in {str, int, float, bool}:
        return value

    origin = get_origin(annotation)

    if origin is list:
        item_type = get_args(annotation)[0]
        try:
            return [convert_to_pydantic(item_type, item) for item in value]
        except Exception:
            logger.error("Error converting list", value=value, item_type=item_type)
            return value

    elif origin is dict:
        key_type, val_type = get_args(annotation)
        try:
            return {k: convert_to_pydantic(val_type, v) for k, v in value.items()}
        except Exception:
            logger.error("Error converting dict", value=value, val_type=val_type)
            return value

    try:
        # Handle Pydantic models and discriminated unions
        return TypeAdapter(annotation).validate_python(value)

    except Exception as e:
        # Multipart form fields arrive as JSON strings over HTTP (e.g. expires_after);
        # the in-process client must parse them into the model the way the server's form
        # dependencies do.
        if isinstance(value, str):
            try:
                return TypeAdapter(annotation).validate_python(json.loads(value))
            except Exception as json_error:
                logger.debug(
                    "JSON string form field did not validate against annotation",
                    value=value,
                    annotation=annotation,
                    error=str(json_error),
                )
        # TODO: this is workardound for having Union[str, AgentToolGroup] in API schema.
        # We should get rid of any non-discriminated unions in the API schema.
        if origin is Union:
            for union_type in get_args(annotation):
                try:
                    return convert_to_pydantic(union_type, value)
                except Exception:
                    continue
            logger.warning(
                "Warning: direct client failed to convert parameter into",
                value=value,
                annotation=annotation,
                error=str(e),
            )
        raise ValueError(f"Failed to convert parameter {value} into {annotation}: {e}") from e


class LibraryClientUploadFile(PreReadUploadFile):
    """In-memory upload the library client passes to route handlers in place of a multipart-parsed one."""

    def __init__(self, filename: str, content: bytes) -> None:
        super().__init__(content, filename=filename, content_type="application/octet-stream")


class LibraryClientHttpxResponse:
    """LibraryClient httpx Response object for FastAPI Response conversion."""

    def __init__(self, response: FastAPIResponse, content: bytes) -> None:
        self.content = content
        self.status_code = response.status_code
        self.headers = response.headers


class _SSEAsyncByteStream(httpx.AsyncByteStream):
    """Adapter that wraps a FastAPI StreamingResponse body_iterator as an httpx AsyncByteStream.

    Enables lazy async iteration of SSE events from an in-process FastAPI handler,
    preserving time-to-first-token benefits instead of buffering the entire stream.
    """

    def __init__(self, body_iterator: AsyncIterator[str | bytes | memoryview]) -> None:
        self._body_iterator = body_iterator

    async def __aiter__(self):
        async for chunk in self._body_iterator:
            if isinstance(chunk, str):
                yield chunk.encode("utf-8")
            elif isinstance(chunk, memoryview):
                yield bytes(chunk)
            else:
                yield chunk

    async def aclose(self) -> None:
        if hasattr(self._body_iterator, "aclose"):
            await self._body_iterator.aclose()


@contextlib.contextmanager
def _test_context_from_header_scope() -> Generator[None]:
    """Derive TEST_CONTEXT from the request's provider data for the duration of the context.

    Uses the same sync_test_context_from_provider_data() the server middleware uses (see
    ProviderDataMiddleware in server.py), so both stack modes populate TEST_CONTEXT from the
    request the same way. Must be entered after request_provider_data_context, since it reads
    PROVIDER_DATA_VAR.
    """
    token = sync_test_context_from_provider_data()
    try:
        yield
    finally:
        if token is not None:
            reset_test_context(token)


async def _route_call_in_process(
    *,
    method: str,
    url: str,
    header_params: dict[str, str] | None,
    body: Any,
    post_params: list | None,
    route_impls: RouteImpls,
    provider_data: dict[str, Any] | None,
    sanitize_headers: Callable[[dict[str, str] | None], dict[str, str]],
    convert_body: Callable[..., dict[str, Any]],
    async_streaming: bool = False,
) -> Any:
    """Route an API call in-process instead of over HTTP.

    Shared implementation for both sync and async library clients. Executes
    FastAPI endpoint handlers directly, avoiding network I/O.

    :param method: HTTP method (GET, POST, etc.)
    :param url: Full URL including path and query string
    :param header_params: Request headers
    :param body: JSON request body
    :param post_params: Form/multipart post parameters
    :param route_impls: Initialized route implementations
    :param provider_data: Optional provider data dict for X-OGX-Provider-Data header
    :param sanitize_headers: Callable to sanitize header dicts
    :param convert_body: Callable to convert body dicts to function kwargs
    :param async_streaming: When True, streaming responses use an AsyncByteStream
        for lazy iteration (used by the async library client). When False, streaming
        responses are buffered into bytes (used by the sync library client, which
        cannot lazily consume an async iterator from its sync call_api path).
    :return: RESTResponse wrapping the in-process result
    """
    from urllib.parse import parse_qs, urlparse

    from fastapi.responses import StreamingResponse
    from ogx_client.rest import RESTResponse

    # Extract path from full URL (strip http://localhost:port prefix)
    parsed = urlparse(url)
    path = parsed.path
    query_string = parsed.query

    # Build request headers with provider data
    request_headers = sanitize_headers(header_params)
    if provider_data:
        keys = ["X-OGX-Provider-Data", "x-ogx-provider-data"]
        if all(key not in request_headers for key in keys):
            request_headers["X-OGX-Provider-Data"] = json.dumps(provider_data)
    stamp_test_id_into_headers(request_headers)

    with request_provider_data_context(request_headers), _test_context_from_header_scope():
        # Build the body dict from JSON body and/or post_params
        request_body: Any = {}
        if body and isinstance(body, dict):
            request_body = body.copy()
        elif body and isinstance(body, list):
            request_body = body

        # Handle multipart form data (file uploads)
        if post_params:
            for param in post_params:
                if isinstance(param, list | tuple) and len(param) == 2:
                    k, v = param
                    if isinstance(v, tuple) and len(v) == 3:
                        # File tuple: (filename, content, content_type)
                        filename, content, _content_type = v
                        if isinstance(content, bytes):
                            request_body[k] = LibraryClientUploadFile(filename, content)
                        else:
                            request_body[k] = v
                    elif isinstance(v, dict):
                        request_body[k] = v
                    else:
                        request_body[k] = v

        # Parse query params and merge into body.
        # In a normal HTTP framework, query params and body fields occupy
        # separate namespaces. Here we flatten them into a single dict so
        # we can call the route handler directly. A collision should never
        # happen with the current API design, but we log a warning if it
        # does so it doesn't silently go unnoticed.
        if query_string:
            query_params = {k: v[0] if len(v) == 1 else v for k, v in parse_qs(query_string).items()}
            if isinstance(request_body, dict):
                collisions = set(query_params.keys()) & set(request_body.keys())
                if collisions:
                    logger.warning(
                        "Query params collide with body fields, body takes precedence",
                        colliding_keys=collisions,
                        path=path,
                    )
                query_params.update(request_body)
                request_body = query_params
            else:
                request_body.update(query_params)

        # Find the matching route handler
        matched_func, path_params, route_path, _ = find_matching_route(method, path, route_impls)

        # Merge path params into body
        if isinstance(request_body, dict):
            request_body.update(path_params)

        # Convert body to proper function kwargs
        exclude_params: set[str] = set()
        if isinstance(request_body, dict):
            for k, v in request_body.items():
                if isinstance(v, LibraryClientUploadFile):
                    exclude_params.add(k)
            request_body = convert_body(matched_func, request_body, exclude_params=exclude_params)

        # Execute the endpoint handler
        if isinstance(request_body, dict):
            result = await matched_func(**request_body)
        else:
            result = await matched_func(request_body)

        # Build the response
        if isinstance(result, StreamingResponse):
            content_type = result.media_type or "text/event-stream"

            if async_streaming:
                # Wrap the body_iterator as an AsyncByteStream for lazy async
                # iteration, preserving time-to-first-token benefits. The stream
                # is consumed after the request_provider_data_context above
                # exits, so preserve the captured context across iterations.
                mock_response = httpx.Response(
                    status_code=result.status_code,
                    stream=_SSEAsyncByteStream(
                        preserve_contexts_async_generator(
                            aiter(result.body_iterator), [PROVIDER_DATA_VAR, TEST_CONTEXT]
                        )
                    ),
                    headers={"Content-Type": content_type},
                    request=httpx.Request(method=method, url=url),
                )
            else:
                # Buffer the entire stream for sync callers. The sync library
                # client cannot lazily consume an async iterator from its
                # synchronous call_api path (Stream.iter_bytes() requires a
                # SyncByteStream). The sync client already has a separate lazy
                # streaming path via _stream_request().
                chunks: list[bytes] = []
                async for chunk in result.body_iterator:
                    if isinstance(chunk, str):
                        chunks.append(chunk.encode("utf-8"))
                    elif isinstance(chunk, memoryview):
                        chunks.append(bytes(chunk))
                    else:
                        chunks.append(chunk)
                all_content = b"".join(chunks)

                mock_response = httpx.Response(
                    status_code=result.status_code,
                    content=all_content,
                    headers={"Content-Type": content_type},
                    request=httpx.Request(method=method, url=url),
                )
            return RESTResponse(mock_response)

        # Handle FastAPI Response objects
        if isinstance(result, FastAPIResponse):
            resp = LibraryClientHttpxResponse(result, await response_body_bytes(result))
            return RESTResponse(
                httpx.Response(
                    status_code=resp.status_code,
                    content=resp.content if isinstance(resp.content, bytes) else resp.content.encode("utf-8"),
                    headers=dict(resp.headers),
                    request=httpx.Request(method=method, url=url),
                )
            )

        # Non-streaming JSON response
        json_content = json.dumps(convert_pydantic_to_json_value(result))
        status_code = httpx.codes.OK
        if method.upper() == "DELETE" and result is None:
            status_code = httpx.codes.NO_CONTENT
            json_content = ""

        mock_response = httpx.Response(
            status_code=status_code,
            content=json_content.encode("utf-8") if json_content else b"",
            headers={"Content-Type": "application/json"},
            request=httpx.Request(method=method, url=url),
        )
        return RESTResponse(mock_response)


class OGXAsLibraryClient(OgxClient):
    """Synchronous client that runs a OGX distribution in-process as a library.

    This is a sync-on-async implementation wrapping `AsyncOGXAsLibraryClient` class,
    starting a daemon loop thread, which will be shut down when the main thread exits.
    """

    def __init__(
        self,
        config_path_or_distro_name: str,
        skip_logger_removal: bool = False,
        custom_provider_registry: ProviderRegistry | None = None,
        provider_data: dict[str, Any] | None = None,
    ):
        super().__init__()
        self.async_client = AsyncOGXAsLibraryClient(
            config_path_or_distro_name, custom_provider_registry, provider_data, skip_logger_removal
        )
        self.provider_data = provider_data
        self._shutdown_lock: threading.Lock = threading.Lock()
        self._shutdown = False

        # stick with one loop and run it in a dedicated daemon thread
        self.loop = asyncio.new_event_loop()
        self.loop_thread = threading.Thread(
            target=self._run_event_loop, daemon=True, name="ogx-lib-sync-client-event-loop"
        )
        self.loop_thread.start()

        try:
            future = asyncio.run_coroutine_threadsafe(self.async_client.initialize(), self.loop)
            future.result(timeout=_INIT_TIMEOUT)  # Block until initialization completes + timeout if hangs
        except Exception:
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.loop_thread.join(timeout=_CLEANUP_TIMEOUT)
            raise

        atexit.register(self.shutdown)  # Safety net: if the user forgets to shutdown properly

        # Patch api_client.call_api to route requests in-process instead of over HTTP.
        # The generated SDK's call chain is: API method → api_client.call_api() → rest.request() → httpx.
        # We intercept at call_api so the request never reaches httpx/network.
        # Applies to the OpenAPI-generated ogx_client, which exposes api_client.call_api.
        if hasattr(self, "api_client") and hasattr(self.api_client, "call_api"):
            self._original_call_api = self.api_client.call_api
            self.api_client.call_api = self._in_process_call_api  # type: ignore[method-assign]

    def _run_event_loop(self) -> None:
        """Runs forever in the background thread."""
        asyncio.set_event_loop(self.loop)
        try:
            self.loop.run_forever()
        finally:
            self.loop.close()  # Close the loop when the thread is instructed to stop

    def initialize(self) -> None:
        """Deprecated method for backward compatibility."""
        pass

    def shutdown(self, timeout: float = _SHUTDOWN_TIMEOUT) -> None:
        """Shutdown the client and release all resources.

        This method should be called when you're done using the client to properly
        close database connections and release other resources. Failure to call this
        method may result in the program hanging on exit while waiting for background
        threads to complete.

        This method is idempotent and can be called multiple times safely.

        Args:
            timeout: Maximum seconds to wait for graceful shutdown before forcing close.

        **IMPORTANT!** `shutdown()` is not safe to call concurrently with requests!
        Use the client as a context manager to assure proper shutdown.

        Example:
            with OGXAsLibraryClient("starter") as client:
                # ... use the client ...
        """
        # Guard against calling shutdown before init finishes, or multiple times
        with self._shutdown_lock:
            if self._shutdown:
                return
            self._shutdown = True
        if not self.loop.is_running():
            return

        future = asyncio.run_coroutine_threadsafe(self.async_client.shutdown(), self.loop)
        try:
            future.result(timeout=timeout)
        except concurrent.futures.TimeoutError:
            logger.warning("Async client shutdown timed out", timeout=timeout)
            future.cancel()
        except Exception as e:
            logger.warning("Unexpected error during async client shutdown", exception=e)

        # Safely instruct the background loop to stop
        self.loop.call_soon_threadsafe(self.loop.stop)

        # Wait for the thread to actually exit
        self.loop_thread.join(timeout=timeout)
        if self.loop_thread.is_alive():
            logger.error("Background event loop thread failed to join (zombie thread)")

    def __enter__(self) -> "OGXAsLibraryClient":
        """Enter the context manager.

        The client is already initialized in __init__, so this just returns self.

        Example:
            with OGXAsLibraryClient("starter") as client:
                response = client.models.list()
            # Client is automatically shut down here
        """
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Exit the context manager and shut down the client."""
        self.shutdown()

    def request(self, *args: Any, **kwargs: Any) -> Any:
        # Route streaming vs non-streaming
        if kwargs.get("stream"):
            return self._stream_request(*args, **kwargs)

        coro = self.async_client.request(*args, **kwargs)
        future = asyncio.run_coroutine_threadsafe(coro, self.loop)
        # the giant timeout here is to prevent it from hanging forever:
        return future.result(timeout=_HANG_GUARD_TIMEOUT)

    def _stream_request(self, *args: Any, **kwargs: Any) -> Generator[Any]:
        """Thread-safe synchronous generator wrapper around an async generator."""
        # 32 chunks of buffering. LLM token rate makes OOM from unbounded queue unlikely
        # but a bound prevents runaway memory if the consumer stalls.
        q: queue.Queue = queue.Queue(maxsize=32)

        async def _consume() -> None:
            async_gen = None
            try:
                async_gen = await self.async_client.request(*args, **kwargs)
                async for chunk in async_gen:
                    while True:
                        try:
                            q.put_nowait(("chunk", chunk))
                            break
                        except queue.Full:
                            await asyncio.sleep(0.01)

                while True:
                    try:
                        q.put_nowait(("done", None))
                        break
                    except queue.Full:
                        await asyncio.sleep(0.01)

            except asyncio.CancelledError:
                pass
            except Exception as err:
                while True:
                    try:
                        q.put_nowait(("error", err))
                        break
                    except queue.Full:
                        await asyncio.sleep(0.01)
            finally:
                if async_gen is not None:
                    if hasattr(async_gen, "aclose"):
                        await async_gen.aclose()
                    elif hasattr(async_gen, "close"):
                        close = async_gen.close()
                        if asyncio.iscoroutine(close):
                            await close

        future = asyncio.run_coroutine_threadsafe(_consume(), self.loop)

        try:
            while True:
                try:
                    # Timeout prevents the sync thread from hanging forever if the loop dies or shutdown is called.
                    msg_type, payload = q.get(timeout=1.0)
                except queue.Empty as err:
                    with self._shutdown_lock:
                        if self._shutdown:
                            raise RuntimeError("Client was shut down during streaming") from err

                    if not self.loop.is_running():
                        raise RuntimeError("Event loop crashed during streaming") from err
                    continue

                if msg_type == "chunk":
                    yield payload
                elif msg_type == "error":
                    raise payload
                elif msg_type == "done":
                    break
        finally:
            future.cancel()

    def _in_process_call_api(
        self,
        method,
        url,
        header_params=None,
        body=None,
        post_params=None,
        _request_timeout=None,
    ):
        """Route API calls in-process instead of over HTTP.

        Intercepts the generated SDK's call_api() to execute FastAPI endpoint
        handlers directly, avoiding network I/O. The method signature matches
        ApiClient.call_api() so it can be used as a drop-in replacement.
        """

        coro = self._async_in_process_call(
            method=method,
            url=url,
            header_params=header_params,
            body=body,
            post_params=post_params,
        )
        future = asyncio.run_coroutine_threadsafe(coro, self.loop)
        return future.result(timeout=_HANG_GUARD_TIMEOUT)

    async def _async_in_process_call(
        self,
        *,
        method: str,
        url: str,
        header_params: dict[str, str] | None = None,
        body: Any = None,
        post_params: list | None = None,
    ):
        """Async implementation of in-process API call routing.

        Delegates to the shared _route_call_in_process function.
        """
        async_client = self.async_client
        assert async_client.route_impls is not None, "Client not initialized"
        return await _route_call_in_process(
            method=method,
            url=url,
            header_params=header_params,
            body=body,
            post_params=post_params,
            route_impls=async_client.route_impls,
            provider_data=async_client.provider_data,
            sanitize_headers=async_client._sanitize_headers,
            convert_body=async_client._convert_body,
        )


class AsyncOGXAsLibraryClient(AsyncOgxClient):
    """Async client that runs a OGX distribution in-process as a library."""

    def __init__(
        self,
        config_path_or_distro_name: str,
        custom_provider_registry: ProviderRegistry | None = None,
        provider_data: dict[str, Any] | None = None,
        skip_logger_removal: bool = False,
    ):
        super().__init__()
        # Initialize logging from environment variables first
        setup_logging()
        if in_notebook():
            import nest_asyncio

            nest_asyncio.apply()
            if not skip_logger_removal:
                self._remove_root_logger_handlers()

        if config_path_or_distro_name.endswith(".yaml"):
            config_path = Path(config_path_or_distro_name)
            if not config_path.exists():
                raise ValueError(f"Config file {config_path} does not exist")
            config_dict = replace_env_vars(yaml.safe_load(config_path.read_text()))
            config = parse_and_maybe_upgrade_config(config_dict)
        else:
            # distribution
            config = get_stack_run_config_from_distro(config_path_or_distro_name)

        self.config_path_or_distro_name = config_path_or_distro_name
        self.config = config
        self.custom_provider_registry = custom_provider_registry
        self.provider_data = provider_data
        self.route_impls: RouteImpls | None = None  # Initialize to None to prevent AttributeError
        self.stack: Stack | None = None

    def _remove_root_logger_handlers(self) -> None:
        """
        Remove all handlers from the root logger. Needed to avoid polluting the console with logs.
        """
        root_logger = logging.getLogger()

        for handler in root_logger.handlers[:]:
            root_logger.removeHandler(handler)
            logger.info("Removed handler from root logger", handler_name=handler.__class__.__name__)

    async def initialize(self) -> bool:
        """
        Initialize the async client.

        Returns:
            bool: True if initialization was successful
        """

        try:
            self.route_impls = None

            self.stack = Stack(self.config, self.custom_provider_registry)
            await self.stack.initialize()
            self.impls = self.stack.impls
        except ModuleNotFoundError as _e:
            cprint(_e.msg, color="red", file=sys.stderr)
            cprint(
                "Using ogx as a library requires installing dependencies depending on the distribution (providers) you choose.\n",
                color="yellow",
                file=sys.stderr,
            )
            if self.config_path_or_distro_name.endswith(".yaml"):
                print_pip_install_help(self.config)
            else:
                prefix = "!" if in_notebook() else ""
                cprint(
                    f"Please run:\n\n{prefix}ogx stack list-deps {self.config_path_or_distro_name} | xargs -L1 uv pip install\n\n",
                    "yellow",
                    file=sys.stderr,
                )
            cprint(
                "Please check your internet connection and try again.",
                "red",
                file=sys.stderr,
            )
            raise _e

        assert self.impls is not None

        if not os.environ.get("PYTEST_CURRENT_TEST"):
            console = Console()
            console.print(f"Using config [blue]{self.config_path_or_distro_name}[/blue]:")
            safe_config = redact_sensitive_fields(self.config.model_dump())
            console.print(yaml.dump(safe_config, indent=2))

        self.route_impls = initialize_route_impls(self.impls)

        # Patch api_client.call_api to route requests in-process instead of over HTTP.
        # The generated async SDK's call chain is:
        #   Async*Api method → await api_client.call_api() → httpx.AsyncClient → network
        # We intercept at call_api so the request never reaches the network.
        # Applies to the OpenAPI-generated ogx_client, which exposes api_client.call_api.
        if hasattr(self, "api_client") and hasattr(self.api_client, "call_api"):
            self.api_client.call_api = self._in_process_call_api

        return True

    async def _in_process_call_api(
        self,
        method,
        url,
        header_params=None,
        body=None,
        post_params=None,
        _request_timeout=None,
    ):
        """Route API calls in-process instead of over HTTP.

        Intercepts the generated async SDK's call_api() to execute FastAPI endpoint
        handlers directly, avoiding network I/O. The method signature matches
        AsyncApiClient.call_api() so it can be used as a drop-in replacement.

        Delegates to the shared _route_call_in_process function.
        """
        assert self.route_impls is not None, "Client not initialized"
        return await _route_call_in_process(
            method=method,
            url=url,
            header_params=header_params,
            body=body,
            post_params=post_params,
            route_impls=self.route_impls,
            provider_data=self.provider_data,
            sanitize_headers=self._sanitize_headers,
            convert_body=self._convert_body,
            async_streaming=True,
        )

    async def shutdown(self) -> None:
        """Shutdown the client and release all resources.

        This method should be called when you're done using the client to properly
        close database connections and release other resources. Failure to call this
        method may result in the program hanging on exit while waiting for background
        threads to complete.

        This method is idempotent and can be called multiple times safely.

        Example:
            client = AsyncOGXAsLibraryClient("starter")
            await client.initialize()
            # ... use the client ...
            await client.shutdown()
        """
        if self.stack:
            await self.stack.shutdown()
            self.stack = None

    async def __aenter__(self) -> "AsyncOGXAsLibraryClient":
        """Enter the async context manager.

        Initializes the client and returns it.

        Example:
            async with AsyncOGXAsLibraryClient("starter") as client:
                response = await client.models.list()
            # Client is automatically shut down here
        """
        await self.initialize()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Exit the async context manager and shut down the client."""
        await self.shutdown()

    async def request(
        self,
        cast_to: Any,
        options: Any,
        *,
        stream: bool = False,
        stream_cls: Any = None,
    ) -> Any:
        if self.route_impls is None:
            raise ValueError("Client not initialized. Please call initialize() first.")

        # Create headers with provider data if available
        request_headers = self._sanitize_headers(options.headers)
        if self.provider_data:
            keys = ["X-OGX-Provider-Data", "x-ogx-provider-data"]
            if all(key not in request_headers for key in keys):
                request_headers["X-OGX-Provider-Data"] = json.dumps(self.provider_data)
        stamp_test_id_into_headers(request_headers)

        # Use context manager for provider data
        with request_provider_data_context(request_headers), _test_context_from_header_scope():
            if stream:
                response = await self._call_streaming(
                    cast_to=cast_to,
                    options=options,
                    request_headers=request_headers,
                    stream_cls=stream_cls,
                )
            else:
                response = await self._call_non_streaming(
                    cast_to=cast_to,
                    options=options,
                    request_headers=request_headers,
                )
            return response

    @staticmethod
    def _coerce_header_component(value: Any) -> str | None:
        if value is None or value is NOT_GIVEN:
            return None
        if value.__class__.__name__ == "Omit":
            return None
        if isinstance(value, bytes):
            try:
                return value.decode("utf-8")
            except UnicodeDecodeError:
                return value.decode("latin-1")
        if isinstance(value, str):
            return value
        if isinstance(value, int | float | bool):
            return str(value)
        return None

    @classmethod
    def _sanitize_headers(cls, headers: Any) -> dict[str, str]:
        if headers is None or headers is NOT_GIVEN or headers.__class__.__name__ == "Omit":
            return {}
        if not isinstance(headers, Mapping):
            return {}

        sanitized_headers: dict[str, str] = {}
        for key, value in headers.items():
            normalized_key = cls._coerce_header_component(key)
            normalized_value = cls._coerce_header_component(value)
            if normalized_key is None or normalized_value is None:
                continue
            sanitized_headers[normalized_key] = normalized_value
        return sanitized_headers

    def _handle_file_uploads(self, options: Any, body: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
        """Handle file uploads from OpenAI client and add them to the request body."""
        if not (hasattr(options, "files") and options.files):
            return body, []

        if not isinstance(options.files, list):
            return body, []

        field_names = []
        for file_tuple in options.files:
            if not (isinstance(file_tuple, tuple) and len(file_tuple) >= 2):
                continue

            field_name = file_tuple[0]
            file_object = file_tuple[1]

            if isinstance(file_object, BytesIO):
                file_object.seek(0)
                file_content = file_object.read()
                filename = getattr(file_object, "name", "uploaded_file")
                field_names.append(field_name)
                body[field_name] = LibraryClientUploadFile(filename, file_content)

        return body, field_names

    async def _call_non_streaming(
        self,
        *,
        cast_to: Any,
        options: Any,
        request_headers: dict[str, str],
    ) -> Any:
        assert self.route_impls is not None  # Should be guaranteed by request() method, assertion for mypy
        path = options.url
        body = options.params or {}
        body |= options.json_data or {}

        # Merge extra_json parameters (extra_body from SDK is converted to extra_json)
        if hasattr(options, "extra_json") and options.extra_json:
            body |= options.extra_json

        matched_func, path_params, route_path, _ = find_matching_route(options.method, path, self.route_impls)

        body |= path_params

        # Pass through params that aren't already handled as path params
        if options.params:
            extra_query_params = {k: v for k, v in options.params.items() if k not in path_params}
            if extra_query_params:
                body["extra_query"] = extra_query_params

        body, field_names = self._handle_file_uploads(options, body)

        body = self._convert_body(matched_func, body, exclude_params=set(field_names))
        result = await matched_func(**body)

        # Handle FastAPI Response objects (e.g., from file content retrieval)
        if isinstance(result, FastAPIResponse):
            return LibraryClientHttpxResponse(result, await response_body_bytes(result))

        json_content = json.dumps(convert_pydantic_to_json_value(result))

        filtered_body = {k: v for k, v in body.items() if not isinstance(v, LibraryClientUploadFile)}

        status_code = httpx.codes.OK

        if options.method.upper() == "DELETE" and result is None:
            status_code = httpx.codes.NO_CONTENT

        if status_code == httpx.codes.NO_CONTENT:
            json_content = ""

        mock_response = httpx.Response(
            status_code=status_code,
            content=json_content.encode("utf-8"),
            headers={
                "Content-Type": "application/json",
            },
            request=httpx.Request(
                method=options.method,
                url=options.url,
                params=options.params,
                headers=request_headers,
                json=convert_pydantic_to_json_value(filtered_body),
            ),
        )
        response: APIResponse[Any] = APIResponse(
            raw=mock_response,
            client=self,
            cast_to=cast_to,
            options=options,
            stream=False,
            stream_cls=None,
        )
        return response.parse()

    async def _call_streaming(
        self,
        *,
        cast_to: Any,
        options: Any,
        request_headers: dict[str, str],
        stream_cls: Any,
    ) -> Any:
        assert self.route_impls is not None  # Should be guaranteed by request() method, assertion for mypy
        path = options.url
        body = options.params or {}
        body |= options.json_data or {}
        func, path_params, route_path, _ = find_matching_route(options.method, path, self.route_impls)

        body |= path_params

        # Prepare body for the function call (handles both Pydantic and traditional params)
        body = self._convert_body(func, body)

        result = await func(**body)
        content_type = "application/json"
        if isinstance(result, FastAPIResponse):
            content_type = result.media_type or content_type

        async def gen() -> AsyncGenerator[bytes]:
            # Handle FastAPI StreamingResponse (returned by router endpoints)
            # Extract the async generator from the StreamingResponse body
            from fastapi.responses import StreamingResponse

            if isinstance(result, StreamingResponse):
                # StreamingResponse.body_iterator is the async generator
                async for chunk in result.body_iterator:
                    # Chunk is already SSE-formatted string from sse_generator, encode to bytes
                    if isinstance(chunk, str):
                        yield chunk.encode("utf-8")
                    elif isinstance(chunk, memoryview):
                        yield bytes(chunk)
                    else:
                        yield chunk
            else:
                # Direct async generator from implementation
                async for chunk in result:
                    data = json.dumps(convert_pydantic_to_json_value(chunk))
                    sse_event = f"data: {data}\n\n"
                    yield sse_event.encode("utf-8")

        wrapped_gen = preserve_contexts_async_generator(gen(), [PROVIDER_DATA_VAR, TEST_CONTEXT])

        mock_response = httpx.Response(
            status_code=httpx.codes.OK,
            content=wrapped_gen,
            headers={
                "Content-Type": content_type,
            },
            request=httpx.Request(
                method=options.method,
                url=options.url,
                params=options.params,
                headers=request_headers,
                json=convert_pydantic_to_json_value(body),
            ),
        )

        # we use asynchronous impl always internally and channel all requests to AsyncOgxClient
        # however, the top-level caller may be a SyncAPIClient -- so its stream_cls might be a Stream (SyncStream)
        # so we need to convert it to AsyncStream
        # mypy can't track runtime variables inside the [...] of a generic, so ignore that check
        args = get_args(stream_cls)
        stream_cls = AsyncStream[args[0]]  # type: ignore[valid-type]
        response: AsyncAPIResponse = AsyncAPIResponse(
            raw=mock_response,
            client=self,
            cast_to=cast_to,
            options=options,
            stream=True,
            stream_cls=stream_cls,
        )
        return await response.parse()

    def _convert_body(
        self, func: Any, body: dict[str, Any] | None = None, exclude_params: set[str] | None = None
    ) -> dict[str, Any]:
        body = body or {}
        exclude_params = exclude_params or set()
        sig = inspect.signature(func)
        params_list = [p for p in sig.parameters.values() if p.name != "self"]

        # Resolve string annotations (from `from __future__ import annotations`) to actual types
        try:
            type_hints = typing.get_type_hints(func, include_extras=True)
        except NameError as e:
            # Forward reference could not be resolved - fall back to raw annotations
            logger.debug("Could not resolve type hints", func_name=func.__name__, error=str(e))
            type_hints = {}
        except Exception as e:
            # Unexpected error - log and fall back
            logger.warning("Failed to resolve type hints", func_name=func.__name__, error=str(e))
            type_hints = {}

        # Helper to get the resolved type for a parameter
        def get_param_type(param: inspect.Parameter) -> Any:
            return type_hints.get(param.name, param.annotation)

        # Flatten if there's a single unwrapped body parameter (BaseModel or Annotated[BaseModel, Body(embed=False)])
        if len(params_list) == 1:
            param = params_list[0]
            param_type = get_param_type(param)
            if is_unwrapped_body_param(param_type):
                base_type = get_args(param_type)[0]
                return {param.name: base_type(**body)}

        # Strip NOT_GIVENs to use the defaults in signature
        body = {k: v for k, v in body.items() if v is not NOT_GIVEN}

        # Check if there's an unwrapped body parameter among multiple parameters
        # (e.g., path param + body param like: vector_store_id: str, params: Annotated[Model, Body(...)])
        unwrapped_body_param = None
        unwrapped_body_param_type = None
        body_param = None
        for param in params_list:
            param_type = get_param_type(param)
            if is_unwrapped_body_param(param_type):
                unwrapped_body_param = param
                unwrapped_body_param_type = param_type
                break
            if body_param is None and is_body_param(param_type):
                body_param = param

        # Check for parameters with Depends() annotation (FastAPI router endpoints)
        # These need special handling: construct the request model from body
        depends_param = None
        for param in params_list:
            param_type = get_param_type(param)
            if get_origin(param_type) is typing.Annotated:
                args = get_args(param_type)
                if len(args) > 1:
                    # Check if any metadata is Depends
                    metadata = args[1:]
                    for item in metadata:
                        # Check if it's a Depends object (has dependency attribute or is a callable)
                        # Depends objects typically have a 'dependency' attribute or are callable functions
                        if hasattr(item, "dependency") or callable(item) or "Depends" in str(type(item)):
                            depends_param = param
                            break
                if depends_param:
                    break

        # Convert parameters to Pydantic models where needed
        converted_body = {}
        for param_name, param in sig.parameters.items():
            if param_name in body:
                value = body.get(param_name)
                if param_name in exclude_params:
                    converted_body[param_name] = value
                else:
                    resolved_type = get_param_type(param)
                    converted_body[param_name] = convert_to_pydantic(resolved_type, value)

        # Handle Depends parameter: construct request model from body
        if depends_param and depends_param.name not in converted_body:
            param_type = get_param_type(depends_param)
            if get_origin(param_type) is typing.Annotated:
                base_type = get_args(param_type)[0]
                # Handle Union types (e.g., SomeRequestModel | None) - extract the non-None type
                # In Python 3.10+, Union types created with | syntax are still typing.Union
                origin = get_origin(base_type)
                if origin is Union:
                    # Get the first non-None type from the Union
                    union_args = get_args(base_type)
                    base_type = next(
                        (t for t in union_args if t is not type(None) and t is not None),
                        union_args[0] if union_args else None,
                    )

                # Only try to instantiate if it's a class (not a Union or other non-callable type)
                if base_type is not None and inspect.isclass(base_type) and callable(base_type):
                    # Construct the request model from all body parameters
                    converted_body[depends_param.name] = base_type(**body)

        # handle unwrapped body parameter after processing all named parameters
        if unwrapped_body_param and unwrapped_body_param_type:
            base_type = get_args(unwrapped_body_param_type)[0]
            # extract only keys not already used by other params
            remaining_keys = {k: v for k, v in body.items() if k not in converted_body}
            converted_body[unwrapped_body_param.name] = base_type(**remaining_keys)
        elif body_param and body_param.name not in converted_body:
            body_param_type = get_param_type(body_param)
            base_type = get_args(body_param_type)[0]
            remaining_keys = {k: v for k, v in body.items() if k not in converted_body}
            converted_body[body_param.name] = base_type(**remaining_keys)

        return converted_body
