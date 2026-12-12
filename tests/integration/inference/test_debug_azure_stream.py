# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""Temporary diagnostic for the azure inference streaming record-run failures.

Eight streaming tests in the azure inference record run failed with
``AttributeError: 'dict' object has no attribute 'choices'`` (or ``'id'``):
the generated OGX client's SSE decoder falls back to the raw event dict when
``OpenAIChatCompletionChunk.from_dict`` raises, and only logs it at DEBUG
level, so the offending event is invisible in normal runs.

This test issues the two failing request shapes against the live server via
the OGX client, prints every event the client yields (type + repr), captures
the decoder's DEBUG-level failure messages and the recorder's warnings, then
dumps relevant ``server-main.log`` excerpts into a report file under this
directory's ``recordings/`` folder (uploaded with the record-run artifacts).
It always passes so the lane succeeds and artifacts are uploaded.

Delete this file (and its commit) once the failures are root-caused.
"""

from __future__ import annotations

import contextlib
import logging  # allow-direct-logging :: capturing records from the generated client's logger
import traceback
from pathlib import Path
from typing import Any

import pytest

from ..helpers import reasoning_effort_steering
from ..test_cases.test_case import TestCase

REPORT_PATH = Path(__file__).parent / "recordings" / "azure-stream-debug-report.txt"

# Loggers that surface the two silent failure modes: the generated client's
# SSE decoder (logger named after the ChatCompletionsApi class) and the
# recorder's deserialize fallback (module logger under ogx.testing).
_CAPTURED_LOGGER_NAMES = ("ChatCompletionsApi", "ogx.testing.api_recorder")


class _RecordCollector(logging.Handler):
    """Collects log records so the debug test can print them in its report."""

    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)

    def render(self) -> str:
        if not self.records:
            return "(no log records captured)"
        lines = []
        for rec in self.records:
            lines.append(f"[{rec.levelname}] {rec.name}: {rec.getMessage()}")
            if rec.exc_info:
                lines.append("".join(traceback.format_exception(*rec.exc_info)))
        return "\n".join(lines)


@contextlib.contextmanager
def _capture_decoder_logs():
    collector = _RecordCollector()
    saved_levels: dict[logging.Logger, int] = {}
    for name in _CAPTURED_LOGGER_NAMES:
        logger = logging.getLogger(name)
        saved_levels[logger] = logger.level
        logger.setLevel(logging.DEBUG)
        logger.addHandler(collector)
    try:
        yield collector
    finally:
        for logger, level in saved_levels.items():
            logger.removeHandler(collector)
            logger.setLevel(level)


def _describe_event(index: int, chunk: Any) -> str:
    kind = "dict" if isinstance(chunk, dict) else type(chunk).__name__
    origin = type(chunk).__module__
    is_dict = isinstance(chunk, dict)
    payload = repr(chunk)
    if len(payload) > 2000:
        payload = payload[:2000] + "...(truncated)"
    return f"event {index}: kind={kind} origin={origin} dict={is_dict}\n  {payload}"


def _drain_stream(label: str, stream: Any, report: list[str]) -> None:
    report.append(f"--- {label}: draining stream ---")
    count = 0
    for index, chunk in enumerate(stream):
        count = index + 1
        line = _describe_event(index, chunk)
        report.append(line)
        print(line, flush=True)
    report.append(f"--- {label}: stream ended after {count} events ---")
    print(f"{label}: stream ended after {count} events", flush=True)


def _find_server_log() -> Path | None:
    candidates = [Path.cwd() / "server-main.log", Path(__file__).resolve().parents[3] / "server-main.log"]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _server_log_excerpt() -> str:
    server_log = _find_server_log()
    if server_log is None:
        return "(server-main.log not found from cwd or repo root)"

    text = server_log.read_text(errors="replace")
    lines = text.splitlines()
    sections = [f"server-main.log: {server_log} ({len(lines)} lines)"]

    # Tracebacks from the server's SSE error path, with following context.
    for marker in ("Error in inference SSE generator", "Traceback (most recent call last)"):
        matches = [i for i, line in enumerate(lines) if marker in line]
        sections.append(f"== {marker!r} occurrences: {len(matches)} ==")
        for start in matches[:5]:
            window = lines[start : start + 40]
            sections.append(f"-- match at line {start + 1} --")
            sections.extend(window)

    # Any explicit ERROR lines (capped) plus the tail of the log.
    error_lines = [f"{i + 1}: {line}" for i, line in enumerate(lines) if " ERROR " in f" {line} "]
    sections.append(f"== ERROR lines: {len(error_lines)} (showing last 40) ==")
    sections.extend(error_lines[-40:])
    sections.append("== tail of log (last 40 lines) ==")
    sections.extend(lines[-40:])
    return "\n".join(sections)


def test_debug_azure_stream(client_with_models, text_model_id, vision_model_id) -> None:
    if not text_model_id or not text_model_id.startswith("azure/"):
        pytest.skip("debug test is targeted at the azure inference lane only")

    report: list[str] = [f"text_model_id={text_model_id}", f"vision_model_id={vision_model_id}"]

    tc = TestCase("inference:chat_completion:streaming_01")
    text_request = {
        "model": text_model_id,
        "messages": [{"role": "user", "content": tc["question"]}],
        "stream": True,
        **reasoning_effort_steering(text_model_id),
    }
    vision_request = {
        "model": vision_model_id,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "https://raw.githubusercontent.com/ogx-ai/ogx/main/tests/integration/inference/dog.png"
                        },
                    },
                    {"type": "text", "text": "Describe what is in this image."},
                ],
            }
        ],
        "stream": True,
        **reasoning_effort_steering(vision_model_id or text_model_id),
    }

    with _capture_decoder_logs() as collector:
        for label, request in (("text-streaming_01", text_request), ("vision-streaming", vision_request)):
            report.append(f"=== {label} request: {request} ===")
            try:
                stream = client_with_models.chat.completions.create(**request)
            except Exception:
                report.append(f"!!! {label}: create() raised:\n{traceback.format_exc()}")
                print(f"!!! {label}: create() raised:\n{traceback.format_exc()}", flush=True)
                continue
            try:
                _drain_stream(label, stream, report)
            except Exception:
                report.append(f"!!! {label}: iteration raised:\n{traceback.format_exc()}")
                print(f"!!! {label}: iteration raised:\n{traceback.format_exc()}", flush=True)

        report.append("=== live model listing (client.models.list()) ===")
        try:
            models = client_with_models.models.list()
            model_ids = sorted(model.id for model in models.data)
            report.append(f"{len(model_ids)} models:")
            report.extend(model_ids)
        except Exception:
            report.append("!!! models.list() raised:\n" + traceback.format_exc())

        report.append("=== captured client/recorder log records ===")
        report.append(collector.render())

    report.append("=== server-main.log excerpt ===")
    report.append(_server_log_excerpt())

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(report) + "\n")
    print(f"\n[azure-stream-debug] wrote report to {REPORT_PATH}", flush=True)
    print("\n".join(report), flush=True)
