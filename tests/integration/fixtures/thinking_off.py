# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""Suite blanket: thinking is off in every non-reasoning test.

Reasoning models spend their output budget on reasoning when the caller
sends no effort, so the suite defaults every responses create request to
``reasoning={"effort": "none"}`` unless the test sets ``reasoning``
itself (the reasoning tests do) -- an explicit value always wins. The
gpt-5 and gpt-4o families are the exceptions: the gpt-5 wires reject
``"none"`` and ``"minimal"`` suppresses its tool calls, and the gpt-4o
wire (azure) rejects the argument outright, so the blanket sends no
reasoning parameter at all for those families (see
``blanket_reasoning_effort``).

The blanket is applied at the two client origins in ``fixtures/common.py``
(``ogx_client`` in server mode, ``openai_client``) via a transparent
wrapper; the alice/bob access-control clients and the live-OpenAI item-id
client wrap themselves the same way. The chat-completions surface gets the
same default from ``reasoning_effort_steering`` in
``tests/integration/helpers.py``, and the langchain path from the
``extra_body`` threading in ``tests/integration/responses/helpers.py``.

Mode checks use ``is_library_client``. Raw ``isinstance`` checks of a
client against ``OGXAsLibraryClient`` are a hard error in the suite (the
collection-time guard below): tests that need a server take the
``server_client`` fixture instead, and mode branches use the helper.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest
from ogx_client import OgxClient
from openai import OpenAI

from ogx.core.library_client import OGXAsLibraryClient
from tests.integration.helpers import blanket_reasoning_effort

_THINKING_OFF_WRAPPED = "_thinking_off_wrapped"


class _ThinkingOffResponses:
    """Wraps a responses client, defaulting create() to thinking off.

    An explicit ``reasoning`` argument wins (setdefault); everything else
    passes through to the inner client.
    """

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def create(self, *args: Any, **kwargs: Any) -> Any:
        model = kwargs.get("model")
        if model is None and args:
            model = args[0]
        effort = blanket_reasoning_effort(model)
        if effort is not None:
            kwargs.setdefault("reasoning", {"effort": effort})
        return self._inner.create(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _ThinkingOffClient:
    """Transparent proxy that defaults the responses surface to thinking off.

    Everything except ``.responses`` (and the wrapper marker) forwards to
    the inner client, so base_url, api_key, close(), and any other surface
    the tests use keeps working.
    """

    _thinking_off_wrapped = True

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    @property
    def responses(self) -> _ThinkingOffResponses:
        return _ThinkingOffResponses(self._inner.responses)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _ThinkingOffOpenAI(_ThinkingOffClient, OpenAI):
    """Wrapper for OpenAI SDK clients; keeps isinstance(x, OpenAI) working."""


class _ThinkingOffOgx(_ThinkingOffClient, OgxClient):
    """Wrapper for OGX clients; keeps isinstance(x, OgxClient) working."""


def with_thinking_off(client: Any) -> _ThinkingOffClient:
    """Wrap a client so its responses.create calls default to thinking off.

    The wrapper subclasses the wrapped client's type so the suite's
    isinstance() checks on clients (OpenAI, OgxClient) behave exactly as
    they do for the raw client.
    """
    if isinstance(client, OpenAI):
        return _ThinkingOffOpenAI(client)
    return _ThinkingOffOgx(client)


def is_library_client(client: Any) -> bool:
    """Whether the client runs the stack in-process as a library.

    The wrapper marker short-circuits before the type check, so a wrapped
    (server-mode) client is never isinstance-checked.
    """
    if getattr(client, _THINKING_OFF_WRAPPED, False):
        return False
    return isinstance(client, OGXAsLibraryClient)


def _forbidden_isinstance_lines(source: str) -> list[int]:
    """Line numbers of isinstance() calls that check against OGXAsLibraryClient."""
    try:
        tree = ast.parse(source)
    except (ValueError, SyntaxError):
        return []
    lines: list[int] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if not (isinstance(node.func, ast.Name) and node.func.id == "isinstance"):
            continue
        for arg in node.args:
            for sub in ast.walk(arg):
                if (isinstance(sub, ast.Name) and sub.id == "OGXAsLibraryClient") or (
                    isinstance(sub, ast.Attribute) and sub.attr == "OGXAsLibraryClient"
                ):
                    lines.append(node.lineno)
                    break
    return lines


def check_for_isinstance_library_client() -> None:
    """Fail the run if any suite file type-checks a client against the library client.

    The per-test ``isinstance(client, OGXAsLibraryClient)`` gate pattern has
    been replaced by the ``server_client`` fixture (server-only tests) and
    ``is_library_client`` (mode branches), so it is a hard error anywhere in
    the suite tree. Called from the integration conftest at session start,
    before a single test runs; the only legitimate isinstance is in this
    module's own helper and is exempted by file.
    """
    root = Path(__file__).resolve().parent.parent
    here = Path(__file__).resolve()
    offenders: list[str] = []
    for path in sorted(root.rglob("*.py")):
        if path == here or "__pycache__" in path.parts:
            continue
        lines = _forbidden_isinstance_lines(path.read_text())
        if lines:
            offenders.append(f"{path.relative_to(root)}:{', '.join(str(line) for line in lines)}")
    if offenders:
        pytest.fail(
            "Forbidden isinstance() on OGXAsLibraryClient at "
            + "; ".join(offenders)
            + ". The per-test library-client gate has been replaced: take the "
            "server_client fixture for server-only tests, or use "
            "is_library_client() from tests.integration.fixtures.thinking_off "
            "for mode branches.",
            pytrace=False,
        )
