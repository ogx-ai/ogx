# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""Unit tests for the localfs provider's _make_file_object row-to-model builder.

The builder accepts raw store row values (``SqlValue``), so these cover the
happy path, the ignored storage-only fields, and the narrowing errors raised
when a row value is not the expected type.
"""

import pytest

from ogx.providers.inline.files.localfs.files import _make_file_object
from ogx_api.files.models import OpenAIFileObject


def _row(**overrides) -> dict[str, object]:
    row: dict[str, object] = {
        "id": "file-" + "a" * 32,
        "filename": "report.txt",
        "purpose": "assistants",
        "bytes": 42,
        "created_at": 1700000000,
        "expires_at": 1700003600,
        "file_path": "/storage/" + "file-" + "a" * 32,
    }
    row.update(overrides)
    return row


def test_make_file_object_builds_from_row():
    obj = _make_file_object(**_row())
    assert isinstance(obj, OpenAIFileObject)
    assert obj.id == "file-" + "a" * 32
    assert obj.filename == "report.txt"
    assert obj.purpose == "assistants"
    assert obj.bytes == 42
    assert obj.created_at == 1700000000
    assert obj.expires_at == 1700003600


def test_make_file_object_ignores_storage_only_fields():
    """Storage-only row columns (e.g. file_path) are swallowed, not validated."""
    obj = _make_file_object(**_row(file_path="/elsewhere/entirely"))
    assert obj.id == "file-" + "a" * 32
    assert obj.filename == "report.txt"


def test_make_file_object_rejects_non_string_id():
    with pytest.raises(ValueError, match="must all be strings"):
        _make_file_object(**_row(id=123))


def test_make_file_object_rejects_non_integer_bytes():
    with pytest.raises(ValueError, match="must all be integers"):
        _make_file_object(**_row(bytes="big"))
