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


@pytest.mark.parametrize("source", ["structlog_exception", "structlog_error", "stdlib"])
@pytest.mark.parametrize("log_format", ["json", "console"])
def test_exception_tracebacks_in_console_and_file(monkeypatch, capsys, tmp_path, source, log_format):
    monkeypatch.setenv("OGX_LOG_FORMAT", log_format)
    log_file = tmp_path / "ogx.log"
    setup_logging(log_file=str(log_file))

    try:
        raise ValueError("traceback test cause")
    except ValueError:
        if source == "stdlib":
            logging.getLogger("test.traceback.stdlib").exception("Failed to process item")
        else:
            logger = get_logger("test.traceback.structlog", category="providers::utils")
            if source == "structlog_exception":
                logger.exception("Failed to process item")
            else:
                logger.error("Failed to process item", exc_info=True)

    output = capsys.readouterr().err
    if log_format == "json":
        entry = json.loads(output)
        assert entry["event"] == "Failed to process item"
        assert "Traceback (most recent call last)" in entry["exception"]
        assert "ValueError: traceback test cause" in entry["exception"]
        assert "exc_info" not in entry
    else:
        assert output.count("Traceback (most recent call last)") == 1
        assert "ValueError: traceback test cause" in output

    file_output = log_file.read_text()
    assert file_output.count("Traceback (most recent call last)") == 1
    assert "ValueError: traceback test cause" in file_output


def test_json_event_without_exception(monkeypatch, capsys):
    monkeypatch.setenv("OGX_LOG_FORMAT", "json")
    setup_logging()
    get_logger("test.traceback.normal", category="core").error("Failed to process item", prompt="private")

    entry = json.loads(capsys.readouterr().err)
    assert entry["prompt"] == "<REDACTED>"
    assert "exception" not in entry
    assert "exc_info" not in entry
