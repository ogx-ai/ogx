# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

from __future__ import annotations  # for forward references

import hashlib
import json
import os
import re
from collections.abc import Callable, Generator
from contextlib import contextmanager
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal, cast
from urllib.parse import urlparse

import httpx  # allow-direct-httpx: the generated OgxClient (httpx-based) still sends httpx requests
import httpx2
from openai import NOT_GIVEN

from ogx.core.id_generation import reset_id_override, set_id_override
from ogx.log import get_logger
from ogx.testing.exception_utils import deserialize_exception, serialize_exception
from ogx_api.common.errors import RecordingNotFoundError

logger = get_logger(__name__, category="testing")

# Global state for the recording system
# Note: Using module globals instead of ContextVars because the session-scoped
# client initialization happens in one async context, but tests run in different
# contexts, and we need the mode/storage to persist across all contexts.
_current_mode: str | None = None
_current_storage: ResponseStorage | None = None
_original_methods: dict[str, Any] = {}

# Deliberately not in _original_methods: patch_inference_clients() reassigns that dict and
# unpatch_inference_clients() clears it, while the _prepare_request patch is installed
# once per process and never removed. Only OgxClient is patched here -- it is our own
# generated client, which calls self._prepare_request(request) as a documented extension
# point (see client-sdks/openapi/templates/python/ogx_client.mustache). openai.OpenAI /
# AsyncOpenAI clients get test-ID injection through build_test_id_http_client() /
# build_test_id_async_http_client() instead, since their own _prepare_request is a private,
# semver-exempt implementation detail (see #6627).
_prepare_request_originals: dict[type, Callable[..., None]] = {}

# Per-test deterministic ID counters (test_id -> id_kind -> counter)
_id_counters: dict[str, dict[str, int]] = {}

# Test context uses ContextVar since it changes per-test and needs async isolation
from openai.types.completion_choice import CompletionChoice

from ogx.core.request_headers import stamp_test_id_into_headers
from ogx.core.testing_context import get_test_context, is_debug_mode, set_test_context

# update the "finish_reason" field, since its type definition is wrong (no None is accepted)
CompletionChoice.model_fields["finish_reason"].annotation = cast(
    type[Any] | None, Literal["stop", "length", "content_filter"] | None
)
CompletionChoice.model_rebuild()

REPO_ROOT = Path(__file__).parent.parent.parent.parent
DEFAULT_STORAGE_DIR = REPO_ROOT / "tests/integration/common"


class APIRecordingMode(StrEnum):
    """Enumeration of modes for API request recording and replay in tests."""

    LIVE = "live"
    RECORD = "record"
    REPLAY = "replay"
    RECORD_IF_MISSING = "record-if-missing"


_ID_KIND_PREFIXES: dict[str, str] = {
    "file": "file-",
    "vector_store": "vs_",
    "vector_store_file_batch": "batch_",
    "tool_call": "call_",
}

# /info is Text-Embeddings-Inference's model lookup: TEI has no /v1/models
# endpoint, so its single served model is discovered via GET /info and recorded
# like a model-list response.
_SHARED_MODEL_LIST_ENDPOINTS = {"/v1/models", "/info"}
_LOCAL_MODEL_LIST_HOSTS = {"0.0.0.0", "127.0.0.1", "localhost"}  # noqa: S104
_DEFAULT_TEST_SERVER_PORT = 8321


_FLOAT_IN_STRING_PATTERN = re.compile(r"(-?\d+\.\d{4,})")

_FILE_SEARCH_SCORE_PATTERN = re.compile(r"score:\s*[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")
_FILE_SEARCH_ATTRIBUTES_PATTERN = re.compile(r",?\s*attributes:\s*\{[^}]*\}")
# Document IDs are UUIDs in format: 8-4-4-4-12 hex digits
_FILE_SEARCH_DOCUMENT_ID_PATTERN = re.compile(
    r"document_id:\s*[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}"
)
_FILE_SEARCH_CITATION_PATTERN = re.compile(r"<\|[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}\|>")


def _normalize_numeric_literal_strings(value: str) -> str:
    """Round any long decimal literals embedded in strings for stable hashing."""

    def _replace(match: re.Match[str]) -> str:
        number = float(match.group(0))
        return f"{number:.5f}"

    return _FLOAT_IN_STRING_PATTERN.sub(_replace, value)


def _normalize_file_search_metadata(value: str) -> str:
    """Replace non-deterministic file_search fields with placeholders for stable hashing.

    Vector search scores, attribute dicts, document IDs, and file citations vary
    between runs even for identical documents, which causes request hash mismatches
    during replay.
    """
    value = _FILE_SEARCH_SCORE_PATTERN.sub("score: __NORMALIZED__", value)
    value = _FILE_SEARCH_ATTRIBUTES_PATTERN.sub("", value)
    value = _FILE_SEARCH_DOCUMENT_ID_PATTERN.sub("document_id: __NORMALIZED__", value)
    value = _FILE_SEARCH_CITATION_PATTERN.sub("<|__NORMALIZED__|>", value)
    return value


def _normalize_body_for_hash(value: Any, exclude_stream_options: bool = False, *, _is_root: bool = True) -> Any:
    """Recursively normalize a JSON-like value to improve hash stability."""

    if isinstance(value, dict):
        normalized = {key: _normalize_body_for_hash(item, _is_root=False) for key, item in value.items()}
        if exclude_stream_options and "stream_options" in normalized:
            del normalized["stream_options"]
        # Strip provider-config values that differ between record (real creds)
        # and replay (dummy creds).  Only strip specific keys (project_id) rather
        # than entire extra_body/extra_query dicts because extra_body can carry
        # legitimate request params (e.g. guided_choice for vllm).
        if _is_root:
            for extra_key in ("extra_body", "extra_query"):
                extra = normalized.get(extra_key)
                if isinstance(extra, dict):
                    extra.pop("project_id", None)
        return normalized
    if isinstance(value, list):
        return [_normalize_body_for_hash(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_normalize_body_for_hash(item) for item in value)
    if isinstance(value, float):
        return round(value, 5)
    if isinstance(value, str):
        value = _normalize_file_search_metadata(value)
        return _normalize_numeric_literal_strings(value)
    return value


def _allocate_test_scoped_id(kind: str) -> str | None:
    """Return the next deterministic ID for the given kind within the current test."""

    global _id_counters

    test_id = get_test_context()
    prefix = _ID_KIND_PREFIXES.get(kind)

    if prefix is None:
        return None

    if not test_id:
        raise ValueError(f"Test ID is required for {kind} ID allocation")

    key = test_id
    if key not in _id_counters:
        _id_counters[key] = {}

    # each test should get a contiguous block of IDs otherwise we will get
    # collisions between tests inside other systems (like file storage) which
    # expect IDs to be unique
    test_hash = hashlib.sha256(test_id.encode()).hexdigest()
    test_hash_int = int(test_hash, 16)
    counter = test_hash_int % 1000000000000

    counter = _id_counters[key].get(kind, counter) + 1
    _id_counters[key][kind] = counter

    return f"{prefix}{counter}"


def _is_model_list_endpoint(endpoint: str) -> bool:
    return endpoint in _SHARED_MODEL_LIST_ENDPOINTS


def _is_shared_model_list_request(path: str, hostname: str | None) -> bool:
    """Return whether a model-list request should be shared across tests.

    Remote provider model-list calls happen during session setup and test
    execution, so they need a shared hash. Local OpenAI-compatible backends like
    Ollama return raw provider IDs, which must stay scoped so they do not replace
    OGX-prefixed model IDs used by integration fixtures.
    """
    if path in _SHARED_MODEL_LIST_ENDPOINTS:
        return True
    if path.endswith("/models") and hostname not in _LOCAL_MODEL_LIST_HOSTS:
        return True
    return False


def _is_ogx_test_server_model_list_url(url: str) -> bool:
    """Return whether this is model discovery against the local OGX test server."""
    parsed = urlparse(url)
    if not parsed.path.endswith("/models") or parsed.hostname not in _LOCAL_MODEL_LIST_HOSTS:
        return False

    test_base_url = os.environ.get("TEST_API_BASE_URL")
    if test_base_url:
        test_base = urlparse(test_base_url)
        return parsed.hostname == test_base.hostname and parsed.port == test_base.port

    return parsed.port == int(os.environ.get("OGX_PORT", _DEFAULT_TEST_SERVER_PORT))


def _deterministic_id_override(kind: str, factory: Callable[[], str]) -> str:
    deterministic_id = _allocate_test_scoped_id(kind)
    if deterministic_id is not None:
        return deterministic_id
    return factory()


def normalize_inference_request(method: str, url: str, headers: dict[str, Any], body: dict[str, Any]) -> str:
    """Create a normalized hash of the request for consistent matching.

    Includes test_id from context to ensure test isolation - identical requests
    from different tests will have different hashes.

    Exception: Model list endpoints (/v1/models) exclude test_id since
    they are infrastructure/shared and need to work across session setup and tests.
    """

    parsed = urlparse(url)

    # Bedrock's OpenAI-compatible endpoint includes stream_options that vary between
    # runs but don't affect the logical request. Exclude it for stable hashing.
    is_bedrock = "bedrock" in parsed.netloc
    body_for_hash = _normalize_body_for_hash(body, exclude_stream_options=is_bedrock)

    test_id = get_test_context()
    normalized: dict[str, Any] = {
        "method": method.upper(),
        "endpoint": parsed.path,
        "body": body_for_hash,
    }

    # Include test_id for isolation. Shared model-list endpoints normalize their
    # context to None so session setup and test-scoped provider refreshes use the
    # same existing recording hash.
    normalized["test_id"] = None if _is_shared_model_list_request(parsed.path, parsed.hostname) else test_id

    normalized_json = json.dumps(normalized, sort_keys=True)
    request_hash = hashlib.sha256(normalized_json.encode()).hexdigest()

    if is_debug_mode():
        logger.info("[RECORDING DEBUG] Hash computation:")
        logger.info(f"  Test ID: {test_id}")
        logger.info(f"  Method: {method.upper()}")
        logger.info(f"  Endpoint: {parsed.path}")
        logger.info(f"  Model: {body.get('model', 'N/A')}")
        logger.info(f"  Computed hash: {request_hash}")

    return request_hash


def normalize_http_request(url: str, method: str, payload: dict[str, Any]) -> str:
    """Create a normalized hash of an HTTP request for consistent matching.

    This captures the actual request sent to the backend service (e.g., NVIDIA/vLLM rerank endpoint),
    not the higher-level API parameters. This ensures client-side post-processing (like applying
    max_num_results) still runs during replay.

    Args:
        url: The HTTP endpoint URL
        method: HTTP method (POST, GET, etc.)
        payload: The JSON payload sent to the backend

    Returns:
        SHA256 hash of the normalized request
    """
    test_id = get_test_context()

    # Normalize the payload for stable hashing
    normalized_payload = _normalize_body_for_hash(payload)

    normalized = {
        "test_id": test_id,
        "url": url,
        "method": method.upper(),
        "payload": normalized_payload,
    }

    normalized_json = json.dumps(normalized, sort_keys=True)
    request_hash = hashlib.sha256(normalized_json.encode()).hexdigest()

    if is_debug_mode():
        logger.info("[RECORDING DEBUG] HTTP request hash computation:")
        logger.info(f"  Test ID: {test_id}")
        logger.info(f"  URL: {url}")
        logger.info(f"  Method: {method}")
        logger.info(f"  Computed hash: {request_hash}")

    return request_hash


def _inject_test_id(request: httpx.Request | httpx2.Request) -> None:
    """Stamp the current test's ID into the request's provider-data header.

    Installed unconditionally in every stack mode: in server mode the header is how the test
    ID crosses into the server process, so the server can key recordings/replay and per-test
    state (see ogx.core.testing_context.sync_test_context_from_provider_data); in library_client
    mode the header is redundant (the ContextVar stays authoritative in-process, and the
    in-process call path stamps its own request headers the same way -- see
    ogx.core.library_client), but harmless, since recording hashes never included headers.
    Both paths delegate to the same stamp_test_id_into_headers() so they can't drift apart.
    No-op outside an active test context too (test_id is None).
    """
    test_id = get_test_context()

    if not test_id:
        return

    stamp_test_id_into_headers(request.headers)

    if is_debug_mode():
        logger.info("[RECORDING DEBUG] Injected test ID into request header:")
        logger.info(f"  Test ID: {test_id}")
        logger.info(f"  URL: {request.url}")


async def _inject_test_id_async(request: httpx2.Request) -> None:
    # httpx2.AsyncClient requires its event hooks to be coroutine functions, but the
    # injection logic itself is plain sync header mutation -- no I/O to await.
    _inject_test_id(request)


def build_test_id_http_client(**kwargs: Any) -> httpx2.Client:
    """Build an httpx2.Client that stamps the current test's ID onto every outgoing request.

    Pass as ``http_client=`` to any client that accepts a custom httpx2.Client (openai.OpenAI,
    langchain's ChatOpenAI's `http_client`, etc.) instead of relying on that SDK's own request
    hook, which may be a private implementation detail. Uses httpx2's own public, documented
    event_hooks mechanism (https://www.python-httpx2.org/advanced/event-hooks/), so it covers
    any client built on httpx2 -- including ones openai.OpenAI wraps under a differently-named
    but structurally-compatible httpx2 fork (see src/ogx/testing/providers/openai.py).

    Any keyword arguments accepted by httpx2.Client() may be passed through, e.g. to combine
    with a caller's own event_hooks.
    """
    event_hooks = dict(kwargs.pop("event_hooks", None) or {})
    event_hooks["request"] = [*event_hooks.get("request", []), _inject_test_id]
    return httpx2.Client(event_hooks=event_hooks, **kwargs)


def build_test_id_async_http_client(**kwargs: Any) -> httpx2.AsyncClient:
    """Async counterpart of build_test_id_http_client(); pass as ``http_client=`` to
    openai.AsyncOpenAI, or as ``http_async_client=`` to langchain's ChatOpenAI."""
    event_hooks = dict(kwargs.pop("event_hooks", None) or {})
    event_hooks["request"] = [*event_hooks.get("request", []), _inject_test_id_async]
    return httpx2.AsyncClient(event_hooks=event_hooks, **kwargs)


def patch_httpx_for_test_id():
    """Patch OgxClient._prepare_request to inject the current test's ID into requests.

    The test ID must be transported from client to server via HTTP headers whenever the
    request crosses a process boundary. OgxClient's in-process library-client subclasses
    bypass _prepare_request entirely for their in-process calls (see library_client.py), so
    this patch only ever fires for real HTTP requests.

    OgxClient._prepare_request is our own generated client's documented hook for mutating
    requests after construction but before sending (not a private SDK internal). openai.OpenAI
    / AsyncOpenAI clients are not patched here -- construct them with
    http_client=build_test_id_http_client() (or build_test_id_async_http_client() for the
    async client / langchain's ChatOpenAI) instead.
    """
    try:
        from ogx_client import OgxClient
    except ImportError as e:
        raise ImportError("OgxClient was not found, install with `uv pip install ogx[client]`") from e

    if _prepare_request_originals:
        return

    original = OgxClient._prepare_request

    def patched_prepare_request(self, request):
        original(self, request)
        _inject_test_id(request)
        return None

    _prepare_request_originals[OgxClient] = original
    OgxClient._prepare_request = patched_prepare_request


def get_api_recording_mode() -> APIRecordingMode:
    """Return the current API recording mode from the OGX_TEST_INFERENCE_MODE environment variable.

    Returns:
        The active APIRecordingMode, defaulting to REPLAY if not set.
    """
    return APIRecordingMode(os.environ.get("OGX_TEST_INFERENCE_MODE", "replay").lower())


def setup_api_recording():
    """
    Returns a context manager that can be used to record or replay API requests (inference and tools).
    This is to be used in tests to increase their reliability and reduce reliance on expensive, external services.

    Currently supports:
    - Inference: OpenAI client (the Ollama provider also goes through its OpenAI-compatible surface)
    - Tools: Search providers (Tavily)

    Two environment variables are supported:
    - OGX_TEST_INFERENCE_MODE: The mode to run in. Must be 'live', 'record', 'replay', or 'record-if-missing'. Default is 'replay'.
      - 'live': Make all requests live without recording
      - 'record': Record all requests (overwrites existing recordings)
      - 'replay': Use only recorded responses (fails if recording not found)
      - 'record-if-missing': Use recorded responses when available, record new ones when not found
    - OGX_TEST_RECORDING_DIR: The directory to store the recordings in. Default is 'tests/integration/recordings'.

    The recordings are stored as JSON files.
    """
    mode = get_api_recording_mode()
    if mode == APIRecordingMode.LIVE:
        return None

    storage_dir = os.environ.get("OGX_TEST_RECORDING_DIR", DEFAULT_STORAGE_DIR)
    return api_recording(mode=mode, storage_dir=storage_dir)


def _normalize_response(data: dict[str, Any], request_hash: str) -> dict[str, Any]:
    """Normalize fields that change between recordings but don't affect functionality.

    This reduces noise in git diffs by making IDs deterministic and timestamps constant.
    """
    # Only normalize ID for completion/chat responses, not for model objects
    # Model objects have "object": "model" and the ID is the actual model identifier
    if "id" in data and data.get("object") != "model":
        data["id"] = f"rec-{request_hash[:12]}"

    # Normalize timestamp to epoch (0) (for OpenAI-style responses)
    # Model objects included: for providers like Ollama, "created" is the model
    # file's mtime in an ephemeral container, so it changes on every record run.
    if "created" in data:
        data["created"] = 0

    # Normalize Ollama-specific timestamp fields
    if "created_at" in data:
        data["created_at"] = "1970-01-01T00:00:00.000000Z"

    # Normalize Ollama-specific duration fields (these vary based on system load)
    if "total_duration" in data and data["total_duration"] is not None:
        data["total_duration"] = 0
    if "load_duration" in data and data["load_duration"] is not None:
        data["load_duration"] = 0
    if "prompt_eval_duration" in data and data["prompt_eval_duration"] is not None:
        data["prompt_eval_duration"] = 0
    if "eval_duration" in data and data["eval_duration"] is not None:
        data["eval_duration"] = 0

    return data


def _serialize_response(response: Any, request_hash: str = "") -> Any:
    if hasattr(response, "model_dump"):
        data = response.model_dump(mode="json")
        # Normalize fields to reduce noise
        data = _normalize_response(data, request_hash)
        return {
            "__type__": f"{response.__class__.__module__}.{response.__class__.__qualname__}",
            "__data__": data,
        }
    elif hasattr(response, "__dict__"):
        return dict(response.__dict__)
    else:
        return response


def _deserialize_response(data: dict[str, Any]) -> Any:
    # Check if this is a serialized Pydantic model with type information
    if isinstance(data, dict) and "__type__" in data and "__data__" in data:
        try:
            # Import the original class and reconstruct the object
            module_path, class_name = data["__type__"].rsplit(".", 1)
            module = __import__(module_path, fromlist=[class_name])
            cls = getattr(module, class_name)

            if not hasattr(cls, "model_validate"):
                raise ValueError(f"Pydantic class {cls} does not support model_validate?")

            return cls.model_validate(data["__data__"])
        except (ImportError, AttributeError, TypeError, ValueError) as e:
            logger.warning(f"Failed to deserialize object of type {data['__type__']} with model_validate: {e}")
            try:
                return cls.model_construct(**data["__data__"])
            except Exception as e:
                logger.warning(f"Failed to deserialize object of type {data['__type__']} with model_construct: {e}")
                return data["__data__"]

    return data


class ResponseStorage:
    """Handles SQLite index + JSON file storage/retrieval for inference recordings."""

    def __init__(self, base_dir: Path):
        self.base_dir = base_dir
        # Don't create responses_dir here - determine it per-test at runtime

    def _get_test_dir(self) -> Path:
        """Get the recordings directory in the test file's parent directory.

        For test at "tests/integration/inference/test_foo.py::test_bar",
        returns "tests/integration/inference/recordings/".
        """
        test_id = _get_test_context_with_fallback()
        if test_id:
            # Extract the directory path from the test nodeid
            # e.g., "tests/integration/inference/test_basic.py::test_foo[params]"
            # -> get "tests/integration/inference"
            test_file = test_id.split("::")[0]  # Remove test function part
            test_dir = Path(test_file).parent  # Get parent directory

            if self.base_dir.is_absolute():
                repo_root = self.base_dir.parent.parent.parent
                result = repo_root / test_dir / "recordings"
                if is_debug_mode():
                    logger.info("[RECORDING DEBUG] Path resolution (absolute base_dir):")
                    logger.info(f"  Test ID: {test_id}")
                    logger.info(f"  Base dir: {self.base_dir}")
                    logger.info(f"  Repo root: {repo_root}")
                    logger.info(f"  Test file: {test_file}")
                    logger.info(f"  Test dir: {test_dir}")
                    logger.info(f"  Recordings dir: {result}")
                return result
            else:
                result = test_dir / "recordings"
                if is_debug_mode():
                    logger.info("[RECORDING DEBUG] Path resolution (relative base_dir):")
                    logger.info(f"  Test ID: {test_id}")
                    logger.info(f"  Base dir: {self.base_dir}")
                    logger.info(f"  Test dir: {test_dir}")
                    logger.info(f"  Recordings dir: {result}")
                return result
        else:
            # Fallback for non-test contexts
            result = self.base_dir / "recordings"
            if is_debug_mode():
                logger.info("[RECORDING DEBUG] Path resolution (no test context):")
                logger.info(f"  Base dir: {self.base_dir}")
                logger.info(f"  Recordings dir: {result}")
            return result

    def _ensure_directory(self):
        """Ensure test-specific directories exist."""
        test_dir = self._get_test_dir()
        test_dir.mkdir(parents=True, exist_ok=True)
        return test_dir

    def store_recording(self, request_hash: str, request: dict[str, Any], response: dict[str, Any]):
        """Store a request/response pair."""
        responses_dir = self._ensure_directory()

        # Use FULL hash (not truncated)
        response_file = f"{request_hash}.json"

        # Serialize response body if needed
        serialized_response = dict(response)
        if "body" in serialized_response:
            if isinstance(serialized_response["body"], list):
                # Handle streaming responses (list of chunks)
                serialized_response["body"] = [
                    _serialize_response(chunk, request_hash) for chunk in serialized_response["body"]
                ]
            else:
                # Handle single response
                serialized_response["body"] = _serialize_response(serialized_response["body"], request_hash)

        # For model-list endpoints, include digest in filename to distinguish different model sets
        endpoint = str(request.get("endpoint") or "")
        if _is_model_list_endpoint(endpoint):
            digest = _model_identifiers_digest(response)
            response_file = f"models-{request_hash}-{digest}.json"

        response_path = responses_dir / response_file

        if is_debug_mode():
            logger.info("[RECORDING DEBUG] Storing recording:")
            logger.info(f"  Request hash: {request_hash}")
            logger.info(f"  File: {response_path}")
            logger.info(f"  Test ID: {_get_test_context_with_fallback()}")
            logger.info(f"  Endpoint: {endpoint}")

        # Save response to JSON file with metadata
        with open(response_path, "w") as f:
            json.dump(
                {
                    "test_id": _get_test_context_with_fallback(),
                    "request": request,
                    "response": serialized_response,
                    "id_normalization_mapping": {},
                },
                f,
                indent=2,
                default=str,
            )
            f.write("\n")
            f.flush()

    def find_recording(self, request_hash: str) -> dict[str, Any] | None:
        """Find a recorded response by request hash.

        Uses fallback: first checks test-specific dir, then falls back to base recordings dir.
        This handles cases where recordings happen during session setup (no test context) but
        are requested during tests (with test context).
        """
        response_file = f"{request_hash}.json"

        # Try test-specific directory first
        test_dir = self._get_test_dir()
        response_path = test_dir / response_file

        if is_debug_mode():
            logger.info("[RECORDING DEBUG] Looking up recording:")
            logger.info(f"  Request hash: {request_hash}")
            logger.info(f"  Primary path: {response_path}")
            logger.info(f"  Primary exists: {response_path.exists()}")

        if response_path.exists():
            if is_debug_mode():
                logger.info("  Found in primary location")
            return _recording_from_file(response_path)

        # Fallback to base recordings directory (for session-level recordings)
        fallback_dir = self.base_dir / "recordings"
        fallback_path = fallback_dir / response_file

        if is_debug_mode():
            logger.info(f"  Fallback path: {fallback_path}")
            logger.info(f"  Fallback exists: {fallback_path.exists()}")

        if fallback_path.exists():
            if is_debug_mode():
                logger.info("  Found in fallback location")
            return _recording_from_file(fallback_path)

        if is_debug_mode():
            logger.info("  Recording not found in either location")

        return None

    def _model_list_responses(self, request_hash: str) -> list[dict[str, Any]]:
        """Find all model-list recordings with the given hash (different digests)."""
        results: list[dict[str, Any]] = []

        # Check test-specific directory first
        test_dir = self._get_test_dir()
        if test_dir.exists():
            for path in test_dir.glob(f"models-{request_hash}-*.json"):
                data = _recording_from_file(path)
                results.append(data)

        # Also check fallback directory
        fallback_dir = self.base_dir / "recordings"
        if fallback_dir.exists():
            for path in fallback_dir.glob(f"models-{request_hash}-*.json"):
                data = _recording_from_file(path)
                results.append(data)

        return results

    def _has_model_list_recording(self, request_hash: str, response: dict[str, Any]) -> bool:
        """Return True if a model-list recording for this exact model set already exists.

        The model-list filename digest (see _model_identifiers_digest) covers only the
        model identifiers, so an existing file with the same digest means the live
        server serves the same model set as a previous record run.
        """
        digest = _model_identifiers_digest(response)
        response_file = f"models-{request_hash}-{digest}.json"
        if (self._get_test_dir() / response_file).exists():
            return True
        return (self.base_dir / "recordings" / response_file).exists()


def _recording_from_file(response_path) -> dict[str, Any]:
    with open(response_path) as f:
        data = json.load(f)

    mapping = data.get("id_normalization_mapping") or {}
    if mapping:
        serialized = json.dumps(data)
        for normalized, original in mapping.items():
            serialized = serialized.replace(original, normalized)
        data = json.loads(serialized)
        data["id_normalization_mapping"] = {}

    # Deserialize response body if needed
    if "response" in data and "body" in data["response"]:
        if isinstance(data["response"]["body"], list):
            # Handle streaming responses
            data["response"]["body"] = [_deserialize_response(chunk) for chunk in data["response"]["body"]]
        else:
            # Handle single response
            data["response"]["body"] = _deserialize_response(data["response"]["body"])

    return cast(dict[str, Any], data)


def _model_identifiers_digest(response: dict[str, Any]) -> str:
    """Generate a digest from model identifiers for distinguishing different model sets."""

    def _extract_model_identifiers():
        """Extract a stable set of identifiers for model-list endpoints.

        Supported endpoints:
        - '/v1/models' (OpenAI): response body is: [ { id: ... }, ... ]
        - '/info' (Text-Embeddings-Inference): response body is: { "model_id": ... }
        Returns a list of unique identifiers or None if structure doesn't match.
        """
        items = response["body"]
        if isinstance(items, dict):
            return [items["model_id"]]
        idents = [m.id for m in items]
        return sorted(set(idents))

    identifiers = _extract_model_identifiers()
    return hashlib.sha256(("|".join(identifiers)).encode("utf-8")).hexdigest()[:8]


def _combine_model_list_responses(endpoint: str, records: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Return a single, unioned recording for supported model-list endpoints.

    Merges multiple recordings with different model sets (from different servers) into
    a single response containing all models.
    """
    if not records:
        return None

    if endpoint == "/info":
        # TEI serves a single model, so there is nothing to union
        return records[0]

    seen: dict[str, dict[str, Any]] = {}
    for rec in records:
        body = rec["response"]["body"]
        if endpoint.endswith("/models"):
            for m in body:
                key = m.id
                seen[key] = m

    ordered = [seen[k] for k in sorted(seen.keys())]
    canonical = records[0]
    canonical_req = canonical.get("request", {})
    if isinstance(canonical_req, dict):
        canonical_req["endpoint"] = endpoint
    return {"request": canonical_req, "response": {"body": ordered, "is_streaming": False}}


async def _patched_file_processor_method(original_method, self, request, file=None):
    """Patched version of file processor process_file method.

    File processors are local, deterministic operations (no network calls)
    so they always execute the real method. Recording/replaying them is
    unreliable because file_id values are randomly generated per test run,
    making hash-based lookup fail on replay.
    """
    return await original_method(self, request, file)


def _recording_not_found_error(
    message: str,
    *,
    recording_id: str | None = None,
    method: str | None = None,
    url: str | None = None,
    endpoint: str | None = None,
    model: str | None = None,
) -> RecordingNotFoundError:
    """Emit the machine-readable miss log line and build the typed miss error.

    The "Recording not found" log line (carrying the request hash) is the
    signal CI triage uses to decide whether a red replay lane needs a targeted
    record-if-missing dispatch. The message keeps the per-site prefix that
    existing tests and operators match on.
    """
    logger.error(
        "Recording not found",
        recording_id=recording_id,
        method=method,
        url=url,
        endpoint=endpoint,
        model=model,
        test_context=get_test_context(),
    )
    return RecordingNotFoundError(message)


def _patched_aiohttp_post(original_post, session_self, url: str, **kwargs):
    """Patched version of aiohttp ClientSession.post for recording/replay of rerank requests.

    This captures HTTP requests at the aiohttp level, allowing client-side post-processing
    (like applying max_num_results) to run normally during replay.

    Returns a context manager (not a coroutine) to match aiohttp's API.
    """
    global _current_mode, _current_storage

    # Only intercept rerank endpoints
    is_rerank = "/rerank" in url

    if not is_rerank or _current_mode == APIRecordingMode.LIVE or _current_storage is None:
        return original_post(session_self, url, **kwargs)

    # Extract the JSON payload
    json_payload = kwargs.get("json", {})
    request_hash = normalize_http_request(url, "POST", json_payload)

    if _current_mode in (APIRecordingMode.REPLAY, APIRecordingMode.RECORD_IF_MISSING):
        recording = _current_storage.find_recording(request_hash)
        if recording:
            # Return a mock response object that behaves like aiohttp.ClientResponse context manager
            class MockResponse:
                def __init__(self, status, body):
                    self.status = status
                    self._body = body

                async def json(self):
                    return self._body

                async def text(self):
                    return json.dumps(self._body)

                async def __aenter__(self):
                    return self

                async def __aexit__(self, exc_type, exc_val, exc_tb):
                    pass

            return MockResponse(recording["response"]["status"], recording["response"]["body"])
        elif _current_mode == APIRecordingMode.REPLAY:
            raise _recording_not_found_error(
                f"Recording not found for rerank request | URL: {url}\n"
                f"\n"
                f"Run './scripts/integration-tests.sh --inference-mode record-if-missing' with required API keys to generate.",
                recording_id=request_hash,
                method="POST",
                url=url,
                endpoint="/rerank",
                model=json_payload.get("model") if isinstance(json_payload, dict) else None,
            )

    if _current_mode in (APIRecordingMode.RECORD, APIRecordingMode.RECORD_IF_MISSING):
        # Wrap the original context manager to capture the response
        class RecordingResponseWrapper:
            def __init__(self, original_cm, url, json_payload, request_hash):
                self._original_cm = original_cm
                self._url = url
                self._json_payload = json_payload
                self._request_hash = request_hash
                self._response = None
                self._body = None

            async def __aenter__(self):
                self._response = await self._original_cm.__aenter__()
                # Capture the response body
                self._body = await self._response.json()

                # Store the recording
                request_data = {
                    "test_id": get_test_context(),
                    "url": self._url,
                    "method": "POST",
                    "payload": self._json_payload,
                }
                response_data = {
                    "status": self._response.status,
                    "body": self._body,
                    "is_streaming": False,
                }
                _current_storage.store_recording(self._request_hash, request_data, response_data)

                # Create a mock response that returns the captured body
                class CapturedResponse:
                    def __init__(self, status, body):
                        self.status = status
                        self._body = body

                    async def json(self):
                        return self._body

                    async def text(self):
                        return json.dumps(self._body)

                return CapturedResponse(self._response.status, self._body)

            async def __aexit__(self, exc_type, exc_val, exc_tb):
                return await self._original_cm.__aexit__(exc_type, exc_val, exc_tb)

        original_cm = original_post(session_self, url, **kwargs)
        return RecordingResponseWrapper(original_cm, url, json_payload, request_hash)

    else:
        raise AssertionError(f"Invalid mode: {_current_mode}")


# URL fragments the httpx2 interceptors record and replay. Surfaces reached through a
# provider SDK are patched at the SDK level instead, so only raw-httpx2 call sites belong
# here: the Anthropic Messages and Google Interactions passthroughs, and the
# Jina-compatible /rerank endpoint the vLLM adapter posts to directly (vllm.py rerank()).
# /v1/moderations: the responses provider's guardrails call (run_guardrails), so guardrail
# tests replay without a live moderation endpoint.
_INTERCEPTED_HTTPX_PATHS = ("/v1/messages", "/interactions", "/rerank", "/v1/moderations")


def _should_intercept_httpx(url: str) -> bool:
    """Whether an httpx2 request to this URL is one the recorder records and replays.

    Shared by the post and stream patches so the two cannot drift apart.
    """
    return any(path in url for path in _INTERCEPTED_HTTPX_PATHS)


def _is_tei_model_lookup_url(url: str) -> bool:
    """Whether this URL is a Text-Embeddings-Inference GET /info model lookup.

    TEI has no /v1/models endpoint; its native GET /info endpoint at the server
    root reports the single served model. The adapter's signature checks (health
    and initialize) issue the identical request, so the same recording serves
    both the model lookup and those checks.
    """
    return urlparse(url).path == "/info"


# Web search backends called server-side by the web_search API (brave, bing,
# tavily, exa, nimble, serply, searchapi -- see
# src/ogx/providers/remote/web_search). Matched on host-anchored substrings so
# in-repo endpoints that merely contain "search" (e.g. vector store search)
# are never intercepted.
_WEB_SEARCH_ENDPOINTS = (
    "api.search.brave.com/res/v1/web/search",
    "api.bing.microsoft.com/v7.0/search",
    "api.tavily.com/search",
    "api.exa.ai/search",
    "sdk.nimbleway.com/v1/search",
    "api.serply.io/v1/search",
    "www.searchapi.io/api/v1/search",
)


def _is_web_search_url(url: str) -> bool:
    """Whether this URL targets a web search backend endpoint for recording/replay."""
    return any(endpoint in url for endpoint in _WEB_SEARCH_ENDPOINTS)


# Credential fields some backends carry in the request body: Tavily sends its
# API key in the JSON body (the other backends use headers, which the recorder
# neither hashes nor stores). The credential is config-derived, not part of
# the query, so it is redacted before hashing and storing -- committed
# recordings then never contain a live key, and the hash is independent of
# which key is configured, so a recording made under one key replays under any.
_WEB_SEARCH_CREDENTIAL_FIELDS = ("api_key",)


def _redact_web_search_credentials(payload: dict[str, Any]) -> dict[str, Any]:
    """Return the web search payload without credential fields.

    Returns a copy: the live request (built by the provider) still carries the
    real key, so redaction only affects the hash and the stored recording.
    """
    return {field: value for field, value in payload.items() if field not in _WEB_SEARCH_CREDENTIAL_FIELDS}


async def _record_replay_web_search(
    original, self, url_str: str, method: str, payload: dict[str, Any], **kwargs
) -> Any:
    """Record/replay a raw web search backend call (GET or POST).

    The request hash covers the URL, method, and exact payload (query, result
    limits, ...). That payload is deterministic per test because the model's
    tool-call arguments come from a replayed inference response.

    Credential fields in the payload (Tavily's body-borne API key) are
    redacted before hashing and storing, so recordings are key-independent
    and never store a live key.
    """
    global _current_mode, _current_storage

    redacted_payload = _redact_web_search_credentials(payload)
    request_hash = normalize_http_request(url_str, method, redacted_payload)

    if _current_mode in (APIRecordingMode.REPLAY, APIRecordingMode.RECORD_IF_MISSING):
        recording = _current_storage.find_recording(request_hash)
        if recording:
            body_bytes = json.dumps(recording["response"]["body"]).encode()
            mock_request = httpx2.Request(method, url_str)
            return httpx2.Response(
                status_code=recording["response"].get("status", 200),
                headers={"content-type": "application/json"},
                content=body_bytes,
                request=mock_request,
            )
        elif _current_mode == APIRecordingMode.REPLAY:
            raise _recording_not_found_error(
                f"Recording not found for web search {method} {url_str}\n"
                f"\n"
                f"Run './scripts/integration-tests.sh --inference-mode record-if-missing' with the "
                f"search provider's API key to generate.",
                recording_id=request_hash,
                method=method,
                url=url_str,
            )

    if _current_mode in (APIRecordingMode.RECORD, APIRecordingMode.RECORD_IF_MISSING):
        response = await original(self, url_str, **kwargs)

        try:
            body = response.json()
        except ValueError:
            # Not a usable search response (e.g. an error page); let the caller
            # surface its own error instead of recording a bad response.
            return response

        if response.status_code != 200:
            # Record runs must use a valid search key; never pin a 401/403 so a
            # bad key cannot silently become the replayed "result".
            return response

        _current_storage.store_recording(
            request_hash,
            {
                "test_id": get_test_context(),
                "url": url_str,
                "method": method,
                "payload": redacted_payload,
            },
            {
                "status": response.status_code,
                "body": body,
                "is_streaming": False,
            },
        )
        return response

    raise AssertionError(f"Invalid mode: {_current_mode}")


async def _patched_httpx_async_get(original_get, self, url, **kwargs):
    """Patched version of httpx2.AsyncClient.get for recording/replay.

    Serves the Text-Embeddings-Inference GET /info model lookup and the
    GET-based web search backends (brave, bing, serply, searchapi). All other
    GET requests pass through untouched.
    """
    url_str = str(url)
    if _current_mode == APIRecordingMode.LIVE or _current_storage is None:
        return await original_get(self, url, **kwargs)
    if _is_tei_model_lookup_url(url_str):
        return await _record_replay_tei_model_lookup(original_get, self, url_str, **kwargs)
    if _is_web_search_url(url_str):
        return await _record_replay_web_search(
            original_get, self, url_str, "GET", dict(kwargs.get("params") or {}), **kwargs
        )
    return await original_get(self, url, **kwargs)


async def _record_replay_tei_model_lookup(original_get, self, url_str: str, **kwargs):
    """Record and replay the Text-Embeddings-Inference GET /info request as a
    model-list response (models-*.json, shared across tests) so the served model
    can be discovered without a live backend.
    """
    global _current_mode, _current_storage

    headers = dict(kwargs.get("headers") or {})
    request_hash = normalize_inference_request("GET", url_str, headers, {})

    if _current_mode in (APIRecordingMode.REPLAY, APIRecordingMode.RECORD_IF_MISSING):
        records = _current_storage._model_list_responses(request_hash)
        recording = _combine_model_list_responses("/info", records)
        if recording:
            import httpx2 as _httpx

            mock_request = _httpx.Request("GET", url_str)
            return _httpx.Response(
                status_code=recording["response"].get("status", 200),
                headers={"content-type": "application/json"},
                content=json.dumps(recording["response"]["body"]).encode(),
                request=mock_request,
            )
        elif _current_mode == APIRecordingMode.REPLAY:
            raise _recording_not_found_error(
                f"Recording not found for TEI model lookup GET {url_str}\n"
                f"\n"
                f"Run './scripts/integration-tests.sh --inference-mode record-if-missing' with a running "
                f"Text-Embeddings-Inference server to generate.",
                recording_id=request_hash,
                method="GET",
                url=url_str,
                endpoint="/info",
            )

    if _current_mode in (APIRecordingMode.RECORD, APIRecordingMode.RECORD_IF_MISSING):
        response = await original_get(self, url_str, **kwargs)

        try:
            body = response.json()
        except ValueError:
            # Not a usable TEI /info response (e.g. misconfigured base_url); let
            # the caller surface its own error instead of recording a bad lookup.
            return response

        if response.status_code != 200 or not isinstance(body, dict) or not isinstance(body.get("model_id"), str):
            return response

        response_data = {
            "status": response.status_code,
            "body": body,
            "is_streaming": False,
        }
        request_data = {
            "test_id": get_test_context(),
            "url": url_str,
            "method": "GET",
            "endpoint": "/info",
            "headers": headers,
        }
        if _current_mode == APIRecordingMode.RECORD_IF_MISSING and _current_storage._has_model_list_recording(
            request_hash, response_data
        ):
            # The server reports the same model as an existing recording; skip
            # the write to avoid a git diff on every record run.
            return response
        _current_storage.store_recording(request_hash, request_data, response_data)
        return response

    raise AssertionError(f"Invalid mode: {_current_mode}")


async def _patched_httpx_async_post(original_post, self, url, **kwargs):
    """Patched version of httpx2.AsyncClient.post for recording/replay of raw-httpx2 endpoints.

    Intercepts the endpoints listed in _INTERCEPTED_HTTPX_PATHS -- the native Messages and
    Interactions passthroughs, the vLLM rerank endpoint, and guardrail moderation calls -- so
    those paths can be
    recorded and replayed without a live backend.
    """
    global _current_mode, _current_storage

    url_str = str(url)
    if (
        not (_should_intercept_httpx(url_str) or _is_web_search_url(url_str))
        or _current_mode == APIRecordingMode.LIVE
        or _current_storage is None
    ):
        return await original_post(self, url, **kwargs)

    if _is_web_search_url(url_str):
        return await _record_replay_web_search(original_post, self, url_str, "POST", kwargs.get("json") or {}, **kwargs)

    json_payload = kwargs.get("json", {})
    request_hash = normalize_http_request(url_str, "POST", json_payload)

    if _current_mode in (APIRecordingMode.REPLAY, APIRecordingMode.RECORD_IF_MISSING):
        recording = _current_storage.find_recording(request_hash)
        if recording:
            import httpx2 as _httpx

            body_bytes = json.dumps(recording["response"]["body"]).encode()
            # Create a minimal request so raise_for_status() works on the mock response
            mock_request = _httpx.Request("POST", url_str)
            mock_response = _httpx.Response(
                status_code=recording["response"].get("status", 200),
                headers={"content-type": "application/json"},
                content=body_bytes,
                request=mock_request,
            )
            return mock_response
        elif _current_mode == APIRecordingMode.REPLAY:
            raise _recording_not_found_error(
                f"Recording not found for httpx2 POST {url_str}\n"
                f"\n"
                f"Run './scripts/integration-tests.sh --inference-mode record-if-missing' with required API keys to generate.",
                recording_id=request_hash,
                method="POST",
                url=url_str,
            )

    if _current_mode in (APIRecordingMode.RECORD, APIRecordingMode.RECORD_IF_MISSING):
        response = await original_post(self, url, **kwargs)

        request_data = {
            "test_id": get_test_context(),
            "url": url_str,
            "method": "POST",
            "payload": json_payload,
        }
        response_data = {
            "status": response.status_code,
            "body": response.json(),
            "is_streaming": False,
        }
        _current_storage.store_recording(request_hash, request_data, response_data)
        return response

    raise AssertionError(f"Invalid mode: {_current_mode}")


def _patched_httpx_async_stream(original_stream, self, method, url, **kwargs):
    """Patched version of httpx2.AsyncClient.stream for recording/replay of streaming raw-httpx2 endpoints.

    Intercepts streaming requests to the endpoints listed in _INTERCEPTED_HTTPX_PATHS. Returns
    an async context manager that either replays recorded SSE events or records live ones.
    """
    global _current_mode, _current_storage

    url_str = str(url)
    if not _should_intercept_httpx(url_str) or _current_mode == APIRecordingMode.LIVE or _current_storage is None:
        return original_stream(self, method, url, **kwargs)

    json_payload = kwargs.get("json", {})
    request_hash = normalize_http_request(url_str, "POST", json_payload)

    class _ReplayStreamContext:
        """Async context manager that replays recorded SSE events as a mock httpx2 response."""

        def __init__(self, sse_lines: list[str]):
            self._sse_lines = sse_lines

        async def __aenter__(self):
            import httpx2 as _httpx

            class _MockStreamResponse:
                def __init__(self, lines):
                    self.status_code = 200
                    self.headers = _httpx.Headers(
                        {"content-type": "text/event-stream", "anthropic-version": "2023-06-01"}
                    )
                    self._lines = lines

                def raise_for_status(self):
                    pass

                async def aiter_lines(self):
                    for line in self._lines:
                        yield line

            return _MockStreamResponse(self._sse_lines)

        async def __aexit__(self, *args):
            pass

    # _RecordStreamContext is unused but kept for reference; actual recording uses _RecordCtx below

    class _RecordingStreamResponse:
        """Wraps a real httpx2 streaming response to capture SSE lines for recording."""

        def __init__(self, response, url_str, json_payload, request_hash, test_id):
            self._response = response
            self._url = url_str
            self._payload = json_payload
            self._hash = request_hash
            self._test_id = test_id
            self._recorded_lines: list[str] = []
            self.status_code = response.status_code
            self.headers = response.headers

        def raise_for_status(self):
            self._response.raise_for_status()

        async def aiter_lines(self):
            async for line in self._response.aiter_lines():
                self._recorded_lines.append(line)
                yield line

        def store(self):
            """Store the recording. Called from __aexit__ so it runs even when the generator is cancelled."""
            if not self._recorded_lines or not _current_storage:
                return
            request_data = {
                "test_id": self._test_id,
                "url": self._url,
                "method": "POST",
                "payload": self._payload,
            }
            response_data = {
                "body": self._recorded_lines,
                "is_streaming": True,
            }
            _current_storage.store_recording(self._hash, request_data, response_data)

    if _current_mode in (APIRecordingMode.REPLAY, APIRecordingMode.RECORD_IF_MISSING):
        recording = _current_storage.find_recording(request_hash)
        if recording:
            return _ReplayStreamContext(recording["response"]["body"])
        elif _current_mode == APIRecordingMode.REPLAY:
            raise _recording_not_found_error(
                f"Recording not found for httpx2 stream POST {url_str}\n"
                f"\n"
                f"Run './scripts/integration-tests.sh --inference-mode record-if-missing' with required API keys to generate.",
                recording_id=request_hash,
                method="POST",
                url=url_str,
            )

    if _current_mode in (APIRecordingMode.RECORD, APIRecordingMode.RECORD_IF_MISSING):
        # Capture test context now — StreamingResponse runs in a different
        # task where the request's test context ContextVar has been reset.
        captured_test_id = get_test_context()
        httpx_client = self

        class _RecordCtx:
            async def __aenter__(self):
                self._cm = original_stream(httpx_client, method, url, **kwargs)
                resp = await self._cm.__aenter__()
                self._wrapper = _RecordingStreamResponse(resp, url_str, json_payload, request_hash, captured_test_id)
                return self._wrapper

            async def __aexit__(self, *args):
                # Store before closing — runs even when the consumer
                # (StreamingResponse) cancels the generator early.
                # Restore the captured test context so ResponseStorage
                # resolves the correct recordings directory.
                from ogx.core.testing_context import reset_test_context, set_test_context

                token = set_test_context(captured_test_id) if captured_test_id else None
                try:
                    self._wrapper.store()
                finally:
                    if token:
                        reset_test_context(token)
                return await self._cm.__aexit__(*args)

        return _RecordCtx()

    raise AssertionError(f"Invalid mode: {_current_mode}")


# The TypeSafe SDK stamps every request with this header (typesafe_sdk._core.transport), so it
# is the reliable way to tell a TypeSafe .request() apart from the .post/.get/.stream delegates
# that also funnel through .request() in record mode. Matching the header -- rather than the
# host -- means any base_url (default, env, or provider-configured) is handled correctly.
_TYPESAFE_SDK_HEADER = "x-typesafe-sdk"


def _has_typesafe_sdk_header(headers: Any) -> bool:
    if not headers:
        return False
    if isinstance(headers, dict):
        # Plain dicts have a case-sensitive .get, so scan keys case-insensitively.
        return any(str(key).lower() == _TYPESAFE_SDK_HEADER for key in headers)
    # httpx2.Headers.get is case-insensitive.
    get = getattr(headers, "get", None)
    return bool(callable(get) and get(_TYPESAFE_SDK_HEADER) is not None)


def _is_typesafe_request(headers: Any) -> bool:
    """Whether an httpx2 .request() call is one the TypeSafe SDK issued (record/replay it).

    The SDK always sends via the generic .request() with a JSON bytes body, bypassing the
    .post/.get/.stream patches, and stamps every request with X-TypeSafe-SDK. The header alone
    identifies it, independent of the configured base_url.
    """
    return _has_typesafe_sdk_header(headers)


def _typesafe_request_hash(url: str, method: str, payload: Any) -> str:
    request_hash = normalize_http_request(url, method, payload)
    # Model discovery is shared (no test_id) so the session-setup lookup and any test-scoped
    # lookup resolve the same recording; judgment calls stay test-scoped. normalize_http_request
    # bakes in the current test_id, so recompute it for the models endpoint.
    if urlparse(url).path.rstrip("/") == "/v1/models" and get_test_context() is not None:
        normalized = {
            "test_id": None,
            "url": url,
            "method": method.upper(),
            "payload": _normalize_body_for_hash(payload),
        }
        request_hash = hashlib.sha256(json.dumps(normalized, sort_keys=True).encode()).hexdigest()
    return request_hash


async def _patched_httpx_async_request(original_request, self, method, url, **kwargs):
    """Patched version of httpx2.AsyncClient.request for recording/replay of the TypeSafe SDK.

    The SDK sends via the generic .request() with the body as JSON bytes in ``content``
    (typesafe_sdk._core.transport.send_async), not .post/.get/.stream, so this is the only
    seam that reaches it. Non-TypeSafe .request() calls (including the .post/.get/.stream
    delegates, which land here in record mode) pass straight through.
    """
    global _current_mode, _current_storage

    url_str = str(url)
    headers = kwargs.get("headers")
    if not _is_typesafe_request(headers) or _current_mode == APIRecordingMode.LIVE or _current_storage is None:
        return await original_request(self, method, url, **kwargs)

    content = kwargs.get("content")
    if content:
        payload: Any = json.loads(content) if isinstance(content, str | bytes | bytearray) else content
    else:
        payload = kwargs.get("json") or {}

    request_hash = _typesafe_request_hash(url_str, method, payload)

    if _current_mode in (APIRecordingMode.REPLAY, APIRecordingMode.RECORD_IF_MISSING):
        recording = _current_storage.find_recording(request_hash)
        if recording:
            import httpx2 as _httpx

            body_bytes = json.dumps(recording["response"]["body"]).encode()
            mock_response = _httpx.Response(
                status_code=recording["response"].get("status", 200),
                headers={"content-type": "application/json", "x-typesafe-request-id": "recording"},
                content=body_bytes,
                request=_httpx.Request(method, url_str),
            )
            return mock_response
        elif _current_mode == APIRecordingMode.REPLAY:
            raise _recording_not_found_error(
                f"Recording not found for TypeSafe request | Method: {method} URL: {url_str}\n"
                f"\n"
                f"Run './scripts/integration-tests.sh --inference-mode record-if-missing' with a "
                f"TYPESAFE_API_KEY to generate.",
                recording_id=request_hash,
                method=method,
                url=url_str,
            )

    if _current_mode in (APIRecordingMode.RECORD, APIRecordingMode.RECORD_IF_MISSING):
        response = await original_request(self, method, url, **kwargs)
        _current_storage.store_recording(
            request_hash,
            {"test_id": get_test_context(), "url": url_str, "method": method, "payload": payload},
            {"status": response.status_code, "body": response.json(), "is_streaming": False},
        )
        return response

    raise AssertionError(f"Invalid mode: {_current_mode}")


_cached_provider_metadata: dict[str, dict[str, str]] = {}


def _extract_provider_metadata(client: Any, client_type: str, base_url: str = "") -> dict[str, str]:
    """Extract version and configuration metadata from the inference client.

    This captures provider-specific version info that helps track which API
    versions were used during test recordings (e.g., Azure API version, vLLM
    server version).

    Results are cached per base_url to avoid repeated HTTP calls.
    """
    cache_key = f"{client_type}:{base_url}"
    if cache_key in _cached_provider_metadata:
        return _cached_provider_metadata[cache_key]

    metadata: dict[str, str] = {}

    if client_type == "openai":
        try:
            import openai

            metadata["openai_sdk_version"] = openai.__version__
        except (ImportError, AttributeError):
            pass

        # For Azure: capture api_version from env (same source as AzureConfig)
        azure_api_version = os.environ.get("AZURE_API_VERSION")
        if azure_api_version:
            metadata["azure_api_version"] = azure_api_version

        # For vLLM: query the /version endpoint to get server version
        if base_url:
            try:
                import urllib.request

                # Strip /v1 suffix to get the base server URL
                server_url = base_url.rstrip("/")
                if server_url.endswith("/v1"):
                    server_url = server_url[:-3]
                version_url = server_url + "/version"
                with urllib.request.urlopen(version_url, timeout=5) as resp:
                    version_data = json.loads(resp.read().decode())
                    if "version" in version_data:
                        metadata["vllm_server_version"] = version_data["version"]
            except Exception:
                pass

    _cached_provider_metadata[cache_key] = metadata
    return metadata


async def _patched_inference_method(original_method, self, client_type, endpoint, *args, **kwargs):
    global _current_mode, _current_storage

    mode = _current_mode
    storage = _current_storage

    if is_debug_mode():
        logger.info("[RECORDING DEBUG] Entering inference method:")
        logger.info(f"  Mode: {mode}")
        logger.info(f"  Client type: {client_type}")
        logger.info(f"  Endpoint: {endpoint}")
        logger.info(f"  Test context: {get_test_context()}")

    if mode == APIRecordingMode.LIVE or storage is None:
        if _is_model_list_endpoint(endpoint):
            return original_method(self, *args, **kwargs)
        else:
            return await original_method(self, *args, **kwargs)

    # Get base URL based on client type
    if client_type == "openai":
        base_url = str(self._client.base_url)

        # the OpenAI client methods may pass NOT_GIVEN for unset parameters; filter these out
        kwargs = {k: v for k, v in kwargs.items() if v is not NOT_GIVEN}
    elif client_type == "ollama":
        # Get base URL from the client (Ollama client uses host attribute)
        base_url = getattr(self, "host", "http://localhost:11434")
        if not base_url.startswith("http"):
            base_url = f"http://{base_url}"
    else:
        raise ValueError(f"Unknown client type: {client_type}")

    url = base_url.rstrip("/") + endpoint
    # Special handling for Databricks URLs to avoid leaking workspace info
    # e.g. https://adb-1234567890123456.7.cloud.databricks.com -> https://...cloud.databricks.com
    if "cloud.databricks.com" in url:
        url = "__databricks__" + url.split("cloud.databricks.com")[-1]
    method = "POST"
    headers = {}
    body = kwargs

    if client_type == "openai" and _is_ogx_test_server_model_list_url(url):
        response = original_method(self, *args, **kwargs)
        return [m async for m in response]

    request_hash = normalize_inference_request(method, url, headers, body)

    # Try to find existing recording for REPLAY or RECORD_IF_MISSING modes
    recording = None
    if mode == APIRecordingMode.REPLAY or mode == APIRecordingMode.RECORD_IF_MISSING:
        # Model-list responses reflect which models are available in the current
        # environment (e.g. which models were pulled), so only REPLAY may use the
        # recorded union. In RECORD_IF_MISSING we must fetch live (and re-record
        # when the model set changed -- see the write-skip below), otherwise a
        # stale union would hide newly pulled models.
        if _is_model_list_endpoint(endpoint) and mode == APIRecordingMode.REPLAY:
            records = storage._model_list_responses(request_hash)
            recording = _combine_model_list_responses(endpoint, records)
        elif not _is_model_list_endpoint(endpoint):
            recording = storage.find_recording(request_hash)

        if recording:
            response_data = recording["response"]

            # Handle recorded exceptions
            if response_data.get("is_exception", False):
                exc_data = response_data.get("exception_data")
                if exc_data:
                    raise deserialize_exception(exc_data)
                else:
                    # Legacy format or unknown exception
                    raise Exception(response_data.get("exception_message", "Unknown error"))

            response_body = response_data["body"]

            if response_data.get("is_streaming", False):

                async def replay_stream():
                    for chunk in response_body:
                        yield chunk

                return replay_stream()
            else:
                return response_body
        elif mode == APIRecordingMode.REPLAY:
            # REPLAY mode requires recording to exist
            raise _recording_not_found_error(
                f"Recording not found for request hash: {request_hash}\n"
                f"Model: {body.get('model', 'unknown')} | Request: {method} {url}\n"
                f"\n"
                f"Run './scripts/integration-tests.sh --inference-mode record-if-missing' with required API keys to generate.",
                recording_id=request_hash,
                method=method,
                url=url,
                endpoint=endpoint,
                model=body.get("model"),
            )

    if mode == APIRecordingMode.RECORD or (mode == APIRecordingMode.RECORD_IF_MISSING and not recording):
        request_data = {
            "method": method,
            "url": url,
            "headers": headers,
            "body": body,
            "endpoint": endpoint,
            "model": body.get("model", ""),
            "provider_metadata": _extract_provider_metadata(self, client_type, base_url),
        }

        try:
            if endpoint == "/v1/models":
                response = original_method(self, *args, **kwargs)
            else:
                response = await original_method(self, *args, **kwargs)

            # we want to store the result of the iterator, not the iterator itself
            if endpoint == "/v1/models":
                response = [m async for m in response]

        except Exception as exc:
            # Record the exception
            response_data = {
                "body": None,
                "is_streaming": False,
                "is_exception": True,
                "exception_data": serialize_exception(exc),
                "exception_message": str(exc),
            }
            storage.store_recording(request_hash, request_data, response_data)
            raise  # Re-raise so recording mode still fails as expected

        # Determine if this is a streaming request based on request parameters
        is_streaming = body.get("stream", False)

        if is_streaming:
            # For streaming responses, we need to collect all chunks immediately before yielding
            # This ensures the recording is saved even if the generator isn't fully consumed
            chunks: list[Any] = []
            try:
                async for chunk in response:
                    chunks.append(chunk)
            except Exception as exc:
                # Exception during streaming - record what we got plus the exception
                response_data = {
                    "body": chunks,
                    "is_streaming": True,
                    "is_exception": True,
                    "exception_data": serialize_exception(exc),
                    "exception_message": str(exc),
                }
                storage.store_recording(request_hash, request_data, response_data)
                raise

            # Store the recording immediately
            response_data = {"body": chunks, "is_streaming": True}
            storage.store_recording(request_hash, request_data, response_data)

            # Return a generator that replays the stored chunks
            async def replay_recorded_stream():
                for chunk in chunks:
                    yield chunk

            return replay_recorded_stream()
        else:
            response_data = {"body": response, "is_streaming": False}
            if (
                mode == APIRecordingMode.RECORD_IF_MISSING
                and endpoint == "/v1/models"
                and storage._has_model_list_recording(request_hash, response_data)
            ):
                # Model-list endpoints are always fetched live in record-if-missing mode
                # (see the lookup block above) so newly pulled models are picked up.
                # But providers like vLLM embed per-server-startup values in model
                # objects that _normalize_response does not cover -- vLLM adds a nested
                # permission[] array with a fresh random id and created timestamp on
                # every start, plus vLLM-specific fields such as root. Unconditionally
                # re-writing the recording then produces a git diff on every record run
                # even for an unchanged model set, and the commit-recordings workflow
                # commits that diff every time, looping "Recordings update from CI"
                # (observed in #6635). The filename digest covers exactly the model
                # set, so when a recording for this set already exists we serve the
                # live response and skip the write; a changed model set still records
                # a new file.
                return response
            storage.store_recording(request_hash, request_data, response_data)
            return response

    else:
        raise AssertionError(f"Invalid mode: {mode}")


def _get_test_context_with_fallback() -> str | None:
    """Get test context, falling back to provider data header.

    In server mode, ContextVars may not propagate through all async boundaries
    (e.g., google-genai SDK may create internal async tasks). We fall back to
    the provider data header (set by middleware).
    """
    ctx = get_test_context()
    if ctx:
        return ctx

    try:
        from ogx.core.request_headers import PROVIDER_DATA_VAR

        provider_data = PROVIDER_DATA_VAR.get()
        if provider_data and "__test_id" in provider_data:
            return provider_data["__test_id"]
    except (LookupError, ImportError):
        pass

    return None


async def _patched_genai_method(original_method, self, endpoint, *args, **kwargs):
    """Patched version of google-genai async methods for recording/replay."""
    global _current_mode, _current_storage

    mode = _current_mode
    storage = _current_storage

    if is_debug_mode():
        logger.info("[RECORDING DEBUG] Entering genai method:")
        logger.info(f"  Mode: {mode}")
        logger.info(f"  Endpoint: {endpoint}")
        logger.info(f"  Test context: {_get_test_context_with_fallback()}")

    if mode == APIRecordingMode.LIVE or storage is None:
        return await original_method(self, *args, **kwargs)

    # Ensure test context is set for recording path resolution
    test_id = _get_test_context_with_fallback()
    context_token = None
    if test_id and not get_test_context():
        context_token = set_test_context(test_id)

    try:
        return await _genai_record_replay(original_method, self, endpoint, mode, storage, *args, **kwargs)
    finally:
        if context_token:
            from ogx.core.testing_context import reset_test_context

            reset_test_context(context_token)


async def _genai_record_replay(original_method, self, endpoint, mode, storage, *args, **kwargs):
    """Core record/replay logic for google-genai methods."""
    from google.genai import types as genai_types

    # Serialize request parameters
    model = kwargs.get("model", "")
    body = {}
    for k, v in kwargs.items():
        if hasattr(v, "model_dump"):
            body[k] = v.model_dump(mode="json", exclude_none=True)
        elif isinstance(v, list):
            serialized = []
            for item in v:
                if hasattr(item, "model_dump"):
                    serialized.append(item.model_dump(mode="json", exclude_none=True))
                else:
                    serialized.append(str(item) if not isinstance(item, dict | str | int | float | bool) else item)
            body[k] = serialized
        elif isinstance(v, dict | str | int | float | bool | type(None)):
            body[k] = v
        else:
            body[k] = str(v)

    url = f"vertexai://{endpoint}"
    method = "POST"
    request_hash = normalize_inference_request(method, url, {}, body)

    # Try replay
    if mode in (APIRecordingMode.REPLAY, APIRecordingMode.RECORD_IF_MISSING):
        recording = storage.find_recording(request_hash)
        if recording:
            response_data = recording["response"]
            if response_data.get("is_exception", False):
                exc_data = response_data.get("exception_data")
                if exc_data:
                    raise deserialize_exception(exc_data)
                raise Exception(response_data.get("exception_message", "Unknown error"))

            response_body = response_data["body"]
            if response_data.get("is_streaming", False):
                response_type = genai_types.GenerateContentResponse

                async def replay_genai_stream():
                    for chunk_data in response_body:
                        yield response_type.model_validate(chunk_data)

                return replay_genai_stream()
            else:
                if endpoint == "/embed_content":
                    return genai_types.EmbedContentResponse.model_validate(response_body)
                return genai_types.GenerateContentResponse.model_validate(response_body)
        elif mode == APIRecordingMode.REPLAY:
            raise _recording_not_found_error(
                f"Recording not found for genai request hash: {request_hash}\n"
                f"Model: {model} | Endpoint: {endpoint}\n"
                f"\n"
                f"Run './scripts/integration-tests.sh --inference-mode record-if-missing' with required API keys.",
                recording_id=request_hash,
                method=method,
                url=url,
                endpoint=endpoint,
                model=model,
            )

    # Record
    if mode in (APIRecordingMode.RECORD, APIRecordingMode.RECORD_IF_MISSING):
        request_data = {
            "method": method,
            "url": url,
            "headers": {},
            "body": body,
            "endpoint": endpoint,
            "model": model,
            "provider_metadata": {"provider": "vertexai"},
        }

        is_streaming = endpoint == "/generate_content_stream"

        try:
            response = await original_method(self, *args, **kwargs)
        except Exception as exc:
            response_data = {
                "body": None,
                "is_streaming": is_streaming,
                "is_exception": True,
                "exception_data": serialize_exception(exc),
                "exception_message": str(exc),
            }
            storage.store_recording(request_hash, request_data, response_data)
            raise

        if is_streaming:
            # For streaming, yield chunks as they arrive and save recording afterward.
            # We wrap the original stream to collect chunks transparently.
            original_response = response

            async def recording_genai_stream():
                chunks = []
                try:
                    async for chunk in original_response:
                        chunks.append(chunk)
                        yield chunk
                finally:
                    if chunks:
                        rec_data = {
                            "body": [c.model_dump(mode="json", exclude_none=True) for c in chunks],
                            "is_streaming": True,
                        }
                        storage.store_recording(request_hash, request_data, rec_data)

            return recording_genai_stream()
        else:
            response_data = {
                "body": response.model_dump(mode="json", exclude_none=True),
                "is_streaming": False,
            }
            storage.store_recording(request_hash, request_data, response_data)
            return response

    raise AssertionError(f"Invalid mode: {mode}")


def patch_inference_clients():
    """Install monkey patches for OpenAI client methods, google-genai methods, file processor methods, and aiohttp for rerank."""
    global _original_methods

    import aiohttp
    import httpx2
    from openai.resources.chat.completions import AsyncCompletions as AsyncChatCompletions
    from openai.resources.completions import AsyncCompletions
    from openai.resources.embeddings import AsyncEmbeddings
    from openai.resources.models import AsyncModels
    from openai.resources.responses import AsyncResponses

    from ogx.providers.inline.file_processor.pypdf.adapter import PyPDFFileProcessorAdapter

    # Store original methods for OpenAI clients, file processors, aiohttp, and httpx2
    _original_methods = {
        "chat_completions_create": AsyncChatCompletions.create,
        "completions_create": AsyncCompletions.create,
        "embeddings_create": AsyncEmbeddings.create,
        "models_list": AsyncModels.list,
        "responses_create": AsyncResponses.create,
        "pypdf_process_file": PyPDFFileProcessorAdapter.process_file,
        "aiohttp_post": aiohttp.ClientSession.post,
        "httpx_async_post": httpx2.AsyncClient.post,
        "httpx_async_stream": httpx2.AsyncClient.stream,
        "httpx_async_get": httpx2.AsyncClient.get,
        "httpx_async_request": httpx2.AsyncClient.request,
    }

    # Google genai patching (optional - only if google-genai is installed)
    try:
        from google.genai import models as genai_models

        _original_methods["genai_generate_content"] = genai_models.AsyncModels.generate_content
        _original_methods["genai_generate_content_stream"] = genai_models.AsyncModels.generate_content_stream
        _original_methods["genai_embed_content"] = genai_models.AsyncModels.embed_content
    except ImportError:
        pass

    # Create patched methods for OpenAI client
    async def patched_chat_completions_create(self, *args, **kwargs):
        return await _patched_inference_method(
            _original_methods["chat_completions_create"], self, "openai", "/v1/chat/completions", *args, **kwargs
        )

    async def patched_completions_create(self, *args, **kwargs):
        return await _patched_inference_method(
            _original_methods["completions_create"], self, "openai", "/v1/completions", *args, **kwargs
        )

    async def patched_embeddings_create(self, *args, **kwargs):
        return await _patched_inference_method(
            _original_methods["embeddings_create"], self, "openai", "/v1/embeddings", *args, **kwargs
        )

    def patched_models_list(self, *args, **kwargs):
        async def _iter():
            for item in await _patched_inference_method(
                _original_methods["models_list"], self, "openai", "/v1/models", *args, **kwargs
            ):
                yield item

        return _iter()

    async def patched_responses_create(self, *args, **kwargs):
        return await _patched_inference_method(
            _original_methods["responses_create"], self, "openai", "/v1/responses", *args, **kwargs
        )

    # Apply OpenAI patches
    AsyncChatCompletions.create = patched_chat_completions_create
    AsyncCompletions.create = patched_completions_create
    AsyncEmbeddings.create = patched_embeddings_create
    AsyncModels.list = patched_models_list
    AsyncResponses.create = patched_responses_create

    # Create patched methods for file processors
    async def patched_pypdf_process_file(self, request, file=None):
        return await _patched_file_processor_method(_original_methods["pypdf_process_file"], self, request, file)

    # Apply file processor patches
    PyPDFFileProcessorAdapter.process_file = patched_pypdf_process_file

    # Create patched method for aiohttp rerank requests
    def patched_aiohttp_session_post(self, url, **kwargs):
        return _patched_aiohttp_post(_original_methods["aiohttp_post"], self, url, **kwargs)

    # Apply aiohttp patch
    aiohttp.ClientSession.post = patched_aiohttp_session_post

    # Create patched methods for httpx2 AsyncClient (Messages API passthrough)
    async def patched_httpx_async_post(self, url, **kwargs):
        return await _patched_httpx_async_post(_original_methods["httpx_async_post"], self, url, **kwargs)

    def patched_httpx_async_stream(self, method, url, **kwargs):
        return _patched_httpx_async_stream(_original_methods["httpx_async_stream"], self, method, url, **kwargs)

    # Create patched method for httpx2 AsyncClient GET (TEI model lookup)
    async def patched_httpx_async_get(self, url, **kwargs):
        return await _patched_httpx_async_get(_original_methods["httpx_async_get"], self, url, **kwargs)

    # Create patched method for httpx2 AsyncClient.request (TypeSafe SDK)
    async def patched_httpx_async_request(self, method, url, **kwargs):
        return await _patched_httpx_async_request(_original_methods["httpx_async_request"], self, method, url, **kwargs)

    # Apply httpx2 patches
    httpx2.AsyncClient.post = patched_httpx_async_post
    httpx2.AsyncClient.stream = patched_httpx_async_stream
    httpx2.AsyncClient.get = patched_httpx_async_get
    httpx2.AsyncClient.request = patched_httpx_async_request

    # Apply google-genai patches (if available)
    if "genai_generate_content" in _original_methods:
        from google.genai import models as genai_models

        async def patched_genai_generate_content(self, *args, **kwargs):
            return await _patched_genai_method(
                _original_methods["genai_generate_content"], self, "/generate_content", *args, **kwargs
            )

        async def patched_genai_generate_content_stream(self, *args, **kwargs):
            return await _patched_genai_method(
                _original_methods["genai_generate_content_stream"],
                self,
                "/generate_content_stream",
                *args,
                **kwargs,
            )

        async def patched_genai_embed_content(self, *args, **kwargs):
            return await _patched_genai_method(
                _original_methods["genai_embed_content"], self, "/embed_content", *args, **kwargs
            )

        genai_models.AsyncModels.generate_content = patched_genai_generate_content
        genai_models.AsyncModels.generate_content_stream = patched_genai_generate_content_stream
        genai_models.AsyncModels.embed_content = patched_genai_embed_content


def unpatch_inference_clients():
    """Remove monkey patches and restore original OpenAI client, file processor, and aiohttp methods."""
    global _original_methods

    if not _original_methods:
        return

    # Import here to avoid circular imports
    import aiohttp
    import httpx2
    from openai.resources.chat.completions import AsyncCompletions as AsyncChatCompletions
    from openai.resources.completions import AsyncCompletions
    from openai.resources.embeddings import AsyncEmbeddings
    from openai.resources.models import AsyncModels
    from openai.resources.responses import AsyncResponses

    from ogx.providers.inline.file_processor.pypdf.adapter import PyPDFFileProcessorAdapter

    # Restore OpenAI client methods
    AsyncChatCompletions.create = _original_methods["chat_completions_create"]
    AsyncCompletions.create = _original_methods["completions_create"]
    AsyncEmbeddings.create = _original_methods["embeddings_create"]
    AsyncModels.list = _original_methods["models_list"]
    AsyncResponses.create = _original_methods["responses_create"]

    # Restore file processor methods
    PyPDFFileProcessorAdapter.process_file = _original_methods["pypdf_process_file"]

    # Restore aiohttp method
    aiohttp.ClientSession.post = _original_methods["aiohttp_post"]

    # Restore httpx2 methods
    httpx2.AsyncClient.post = _original_methods["httpx_async_post"]
    httpx2.AsyncClient.stream = _original_methods["httpx_async_stream"]
    httpx2.AsyncClient.get = _original_methods["httpx_async_get"]
    httpx2.AsyncClient.request = _original_methods["httpx_async_request"]

    # Restore google-genai methods (if they were patched)
    if "genai_generate_content" in _original_methods:
        from google.genai import models as genai_models

        genai_models.AsyncModels.generate_content = _original_methods["genai_generate_content"]
        genai_models.AsyncModels.generate_content_stream = _original_methods["genai_generate_content_stream"]
        genai_models.AsyncModels.embed_content = _original_methods["genai_embed_content"]

    _original_methods.clear()


@contextmanager
def api_recording(mode: str, storage_dir: str | Path | None = None) -> Generator[None]:
    """Context manager for API recording/replaying (inference and tools)."""
    global _current_mode, _current_storage

    # Store previous state
    prev_mode = _current_mode
    prev_storage = _current_storage
    previous_override = None

    try:
        _current_mode = mode

        if mode in ["record", "replay", "record-if-missing"]:
            if storage_dir is None:
                raise ValueError("storage_dir is required for record, replay, and record-if-missing modes")
            _current_storage = ResponseStorage(Path(storage_dir))
            _id_counters.clear()
            patch_inference_clients()
            previous_override = set_id_override(_deterministic_id_override)

        yield

    finally:
        # Restore previous state
        if mode in ["record", "replay", "record-if-missing"]:
            unpatch_inference_clients()
            reset_id_override(previous_override)

        _current_mode = prev_mode
        _current_storage = prev_storage
