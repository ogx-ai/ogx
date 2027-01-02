# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

import json
import logging  # allow-direct-logging

import pytest

from ogx.log import _reset_logging_state, get_logger, setup_logging


@pytest.fixture(autouse=True)
def _clean_logging_state():
    _reset_logging_state()
    yield
    _reset_logging_state()


@pytest.mark.parametrize("source", ["structlog_exception", "structlog_error", "stdlib", "stdlib_tuple"])
@pytest.mark.parametrize("log_format", ["json", "console"])
def test_exception_tracebacks_in_console_and_file(monkeypatch, capsys, tmp_path, source, log_format):
    monkeypatch.setenv("OGX_LOG_FORMAT", log_format)
    log_file = tmp_path / "ogx.log"
    setup_logging(log_file=str(log_file))

    private_local = "private-local-value"
    try:
        raise ValueError("private-exception-message")
    except ValueError as exc:
        if source == "stdlib":
            logging.getLogger("test.traceback.stdlib").exception(
                "Failed to process item", extra={"prompt": "private-prompt-value"}
            )
        elif source == "stdlib_tuple":
            logging.getLogger("test.traceback.stdlib").error(
                "Failed to process item", exc_info=(type(exc), exc, exc.__traceback__)
            )
        else:
            logger = get_logger("test.traceback.structlog", category="providers::utils")
            if source == "structlog_exception":
                logger.exception("Failed to process item", prompt="private-prompt-value")
            else:
                logger.error("Failed to process item", exc_info=True, prompt="private-prompt-value")

    output = capsys.readouterr().err
    if log_format == "json":
        entry = json.loads(output)
        assert entry["event"] == "Failed to process item"
        assert "Traceback (most recent call last)" in entry["exception"]
        assert "test_exception_tracebacks_in_console_and_file" in entry["exception"]
        assert "ValueError" in entry["exception"]
        assert "exc_info" not in entry
        if source != "stdlib_tuple":
            assert entry["prompt"] == "<REDACTED>"
    else:
        assert output.count("Traceback (most recent call last)") == 1
        assert "ValueError" in output

    file_output = log_file.read_text()
    assert file_output.count("Traceback (most recent call last)") == 1
    assert "ValueError" in file_output
    for rendered in (output, file_output):
        assert "private-exception-message" not in rendered
        assert private_local not in rendered
        assert "private-prompt-value" not in rendered
        assert "raise ValueError" not in rendered


@pytest.mark.parametrize("log_format", ["json", "console"])
def test_exception_chain_only_contains_types_and_locations(monkeypatch, capsys, tmp_path, log_format):
    monkeypatch.setenv("OGX_LOG_FORMAT", log_format)
    log_file = tmp_path / "ogx.log"
    setup_logging(log_file=str(log_file))

    try:
        try:
            raise ValueError("private-inner")
        except ValueError as exc:
            raise RuntimeError("private-outer") from exc
    except RuntimeError:
        get_logger("test.traceback.chain", category="core").exception("Failed to process item")

    for output in (capsys.readouterr().err, log_file.read_text()):
        assert output.index("ValueError") < output.index("RuntimeError")
        assert "private-inner" not in output
        assert "private-outer" not in output
        assert "raise ValueError" not in output
        assert "raise RuntimeError" not in output


def test_exception_instance_outside_except_and_suppressed_context(monkeypatch, capsys):
    monkeypatch.setenv("OGX_LOG_FORMAT", "json")
    setup_logging()
    try:
        try:
            raise ValueError("private-inner")
        except ValueError:
            raise RuntimeError("private-outer") from None
    except RuntimeError as exc:
        exception = exc

    get_logger("test.traceback.instance", category="core").error("Failed to process item", exc_info=exception)
    entry = json.loads(capsys.readouterr().err)
    assert "RuntimeError" in entry["exception"]
    assert "ValueError" not in entry["exception"]
    assert "private-" not in entry["exception"]


def test_json_event_without_exception(monkeypatch, capsys):
    monkeypatch.setenv("OGX_LOG_FORMAT", "json")
    setup_logging()
    get_logger("test.traceback.normal", category="core").error("Failed to process item", prompt="private")

    entry = json.loads(capsys.readouterr().err)
    assert entry["prompt"] == "<REDACTED>"
    assert "exception" not in entry
    assert "exc_info" not in entry
