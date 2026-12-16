#!/usr/bin/env python3
# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""Plain-HTTP mock model backend for OGX.

A deterministic stand-in for a model server, used by CI (the mock test setup)
so client smoke tests can drive OGX end to end without downloading or
generating with a real model. It serves just enough of the OpenAI-compatible
wire protocol for OGX's remote::llama-cpp-server provider:

  - GET  /props              llama.cpp server signature for the health check
  - GET  /v1/models          one chat model plus one embedding model
  - POST /v1/chat/completions  fixed sentinel, JSON or SSE
  - POST /v1/embeddings        a deterministic per-input vector, so vector
    store setup and search work (see deterministic_embedding)

Every chat completion replies with the same fixed SENTINEL string, which
tests assert on to prove the request round-tripped mock -> OGX -> client.
When the request carries system messages, their content is appended after
the sentinel, so tests can assert on what OGX actually sent to the model
(e.g. that a Responses-API prompt template was expanded into a system
message) without any model in the loop.
A request that offers the file_search tool drives a deterministic tool loop:
the mock calls the tool with the last user message as the query, and once
OGX feeds the retrieval back as a tool message the mock echoes that content
after the sentinel, so tests can assert what the vector-store search
actually returned.
The chat and embedding model ids are models.dev-known names so the
llama-cpp-server adapter classifies them (and picks up the embedding
dimension) without extra configuration.

Run it standalone with: python3 scripts/mock_backend.py --port 8090
"""

import argparse
import hashlib
import http.server
import json
import random
import threading
import time

# Keep in sync with the "sentinel" default of the "mock" setup in
# tests/integration/suites.py.
SENTINEL = "OGX-E2E-SENTINEL-42"
# Model ids are names the llama-cpp-server adapter's models.dev lookup knows:
# the embedding name classifies with its dimension, the chat name classifies
# as a plain LLM.
CHAT_MODEL = "Llama-3.1-8B-Instruct"
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSION = 1536

_log_lock = threading.Lock()


def log_request(line: str) -> None:
    with _log_lock:
        print(f"mock-backend: {time.strftime('%Y-%m-%dT%H:%M:%S')} {line}", flush=True)


def deterministic_embedding(text: str) -> list[float]:
    """A deterministic per-input embedding: the fixed 0.1 base plus a tiny
    content-derived jitter.

    A single fixed vector would make every embedding identical, giving
    zero-distance (infinite-score) searches and indistinguishable chunks; the
    jitter keeps every distinct input distinct while all inputs stay
    near-parallel, so any query retrieves every chunk — a degenerate
    all-match index, deterministic from end to end.
    """
    seed = hashlib.sha256(text.encode("utf-8")).digest()
    rng = random.Random(seed)  # noqa: S311 - deterministic mock data, not cryptographic
    return [0.1 + 0.001 * rng.uniform(-1.0, 1.0) for _ in range(EMBEDDING_DIMENSION)]


def system_message_contents(body: dict) -> list[str]:
    """The text content of every system message in a chat-completions request.

    Content may be a plain string or a list of typed parts (text parts only
    are echoed; media parts are ignored for the purposes of the echo).
    """
    contents: list[str] = []
    for message in body.get("messages") or []:
        if not isinstance(message, dict) or message.get("role") != "system":
            continue
        content = message.get("content")
        if isinstance(content, str):
            contents.append(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text" and part.get("text"):
                    contents.append(str(part["text"]))
    return contents


def completion_content(body: dict) -> str:
    """The fixed sentinel, plus the echoed system content and any fed-back
    file_search tool results when the request carries them."""
    echoed = system_message_contents(body) + tool_message_contents(body)
    if not echoed:
        return SENTINEL
    return SENTINEL + "\n" + "\n".join(echoed)


def _message_text(message: dict) -> str:
    """The text of a message, whether its content is a string or typed parts."""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            str(part["text"])
            for part in content
            if isinstance(part, dict) and part.get("type") == "text" and part.get("text")
        )
    return ""


def tool_message_contents(body: dict) -> list[str]:
    """The content of every tool message in a chat-completions request.

    These carry the results OGX fed back after executing a tool (e.g. a
    file_search retrieval); echoing them lets tests assert what the search
    actually returned.
    """
    contents: list[str] = []
    for message in body.get("messages") or []:
        if isinstance(message, dict) and message.get("role") == "tool":
            contents.append(_message_text(message))
    return contents


def file_search_tool_call(body: dict) -> dict | None:
    """The deterministic file_search tool call for a request that offers the
    tool and has not been fed its results back yet, or None otherwise.

    A request that offers the tool gets the call (the mock never declines a
    tool, unlike weak real models); a request that already carries the tool
    message is the follow-up, which completion_content answers by echoing
    the retrieval.
    """
    tools = body.get("tools") or []
    offered = any(
        isinstance(tool, dict)
        and tool.get("type") == "function"
        and (tool.get("function") or {}).get("name") == "file_search"
        for tool in tools
    )
    if not offered:
        return None
    if any(isinstance(m, dict) and m.get("role") == "tool" for m in body.get("messages") or []):
        return None
    last_user = ""
    for message in reversed(body.get("messages") or []):
        if isinstance(message, dict) and message.get("role") == "user":
            last_user = _message_text(message)
            break
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_mock_file_search",
                "type": "function",
                "function": {"name": "file_search", "arguments": json.dumps({"query": last_user})},
            }
        ],
    }


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a: object) -> None:
        pass

    def _read_body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        try:
            return json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            return {}

    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        path = self.path.split("?")[0]
        log_request(f"GET {self.path}")
        if path == "/props":
            self._send_json({"total_slots": 1, "default_generation_settings": {}})
        elif path == "/v1/models":
            self._send_json(
                {
                    "data": [
                        {"id": CHAT_MODEL, "object": "model", "owned_by": "ogx-mock"},
                        {"id": EMBEDDING_MODEL, "object": "model", "owned_by": "ogx-mock"},
                    ]
                }
            )
        else:
            self._send_json({"error": "not found"}, 404)

    def do_POST(self) -> None:  # noqa: N802 - http.server API
        body = self._read_body()
        path = self.path.split("?")[0]
        log_request(f"POST {self.path} model={body.get('model')} stream={body.get('stream')}")
        if path == "/v1/chat/completions":
            model = body.get("model") or CHAT_MODEL
            tool_call = file_search_tool_call(body)
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                chunk = {"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": model}
                if tool_call:
                    first_delta = {"role": "assistant", "tool_calls": tool_call["tool_calls"]}
                    finish_reason = "tool_calls"
                else:
                    first_delta = {"role": "assistant", "content": completion_content(body)}
                    finish_reason = "stop"
                self.wfile.write(
                    f"data: {json.dumps({**chunk, 'choices': [{'index': 0, 'delta': first_delta, 'finish_reason': None}]})}\n\n".encode()
                )
                self.wfile.write(
                    f"data: {json.dumps({**chunk, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': finish_reason}]})}\n\n".encode()
                )
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                self.close_connection = True
            elif tool_call:
                self._send_json(
                    {
                        "id": "c1",
                        "object": "chat.completion",
                        "created": 1,
                        "model": model,
                        "choices": [{"index": 0, "message": tool_call, "finish_reason": "tool_calls"}],
                        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                    }
                )
            else:
                self._send_json(
                    {
                        "id": "c1",
                        "object": "chat.completion",
                        "created": 1,
                        "model": model,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": completion_content(body)},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                    }
                )
        elif path == "/v1/embeddings":
            raw_input = body.get("input", "")
            text = raw_input if isinstance(raw_input, str) else json.dumps(raw_input)
            self._send_json(
                {
                    "object": "list",
                    "data": [{"object": "embedding", "index": 0, "embedding": deterministic_embedding(text)}],
                    "model": body.get("model") or EMBEDDING_MODEL,
                    "usage": {"prompt_tokens": 1, "total_tokens": 1},
                }
            )
        else:
            self._send_json({"error": "not found"}, 404)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, required=True)
    args = p.parse_args()
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"mock backend on {args.port}", flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
