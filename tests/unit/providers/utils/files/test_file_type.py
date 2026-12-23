# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

import io
import mimetypes
import zipfile

import pytest

from ogx.providers.utils.files.file_type import detect_mime_type, mime_type_from_extension

DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
PPTX = "application/vnd.openxmlformats-officedocument.presentationml.presentation"
XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
EPUB = "application/epub+zip"


def _zip(entries: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    return buffer.getvalue()


@pytest.fixture
def empty_os_mime_database(monkeypatch):
    """Simulate a host with no MIME database, where mimetypes knows nothing."""
    monkeypatch.setattr(mimetypes, "guess_type", lambda *args, **kwargs: (None, None))
    monkeypatch.setattr(mimetypes, "types_map", {})


@pytest.mark.parametrize(
    "filename,expected",
    [
        ("report.docx", DOCX),
        ("deck.pptx", PPTX),
        ("sheet.xlsx", XLSX),
        ("book.epub", EPUB),
        ("feed.rss", "application/rss+xml"),
        ("notes.rtf", "application/rtf"),
        ("clip.wav", "audio/x-wav"),
        ("REPORT.PDF", "application/pdf"),
        ("data.csv", "text/csv"),
        ("README.md", "text/markdown"),
    ],
)
def test_extension_table_is_independent_of_os_database(empty_os_mime_database, filename, expected):
    assert detect_mime_type(filename) == expected


def test_extension_table_uses_processor_spellings():
    # Python 3.14's built-in table says text/rtf and audio/vnd.wave, which no processor declares.
    assert mime_type_from_extension(".rtf") == "application/rtf"
    assert mime_type_from_extension(".wav") == "audio/x-wav"


def test_unknown_extension_without_content_is_none():
    assert detect_mime_type("archive.xyz") is None
    assert detect_mime_type(None) is None
    assert detect_mime_type("no_extension") is None


def test_builtin_fallback_ignores_host_registrations():
    mimetypes.add_type("application/x-host-only", ".hostonly")
    assert detect_mime_type("file.hostonly") is None


@pytest.mark.parametrize(
    "entries,expected",
    [
        ({"[Content_Types].xml": b"", "word/document.xml": b""}, DOCX),
        ({"[Content_Types].xml": b"", "xl/workbook.xml": b""}, XLSX),
        ({"[Content_Types].xml": b"", "ppt/presentation.xml": b""}, PPTX),
        ({"mimetype": EPUB.encode(), "META-INF/container.xml": b""}, EPUB),
        ({"readme.txt": b"hi"}, "application/zip"),
    ],
)
def test_zip_containers_are_identified_by_their_entries(entries, expected):
    assert detect_mime_type("upload.bin", _zip(entries)) == expected


def test_content_wins_over_misleading_extension():
    assert detect_mime_type("scan.txt", b"%PDF-1.7\n...") == "application/pdf"
    docx = _zip({"word/document.xml": b""})
    assert detect_mime_type("report.zip", docx) == DOCX


def test_unidentified_zip_falls_back_to_container_extension():
    assert detect_mime_type("report.docx", b"PK\x03\x04truncated") == DOCX
    assert detect_mime_type("bundle.zip", b"PK\x03\x04truncated") == "application/zip"


@pytest.mark.parametrize(
    "content,expected",
    [
        (b"\x89PNG\r\n\x1a\n\x00\x00", "image/png"),
        (b"\xff\xd8\xff\xe0\x00\x10JFIF", "image/jpeg"),
        (b"GIF89a\x01\x00", "image/gif"),
        (b"BM\x46\x00\x00\x00\x00\x00\x00\x00\x36\x00\x00\x00", "image/bmp"),
        (b"II*\x00\x08\x00", "image/tiff"),
        (b"RIFF\x24\x00\x00\x00WEBPVP8 ", "image/webp"),
        (b"RIFF\x24\x00\x00\x00WAVEfmt ", "audio/x-wav"),
        (b"ID3\x04\x00\x00\x00\x00\x00\x00", "audio/mpeg"),
        (b"\xff\xfb\x90\x00", "audio/mpeg"),
        (b"\x00\x00\x00\x20ftypM4A \x00\x00", "audio/mp4"),
        (b"{\\rtf1\\ansi hello}", "application/rtf"),
    ],
)
def test_magic_numbers(empty_os_mime_database, content, expected):
    assert detect_mime_type(None, content) == expected


def test_bmp_signature_requires_zero_reserved_field():
    assert detect_mime_type(None, b"BMW drivers handbook, chapter one") == "text/plain"


def test_ole_container_needs_a_matching_extension():
    ole = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 32
    assert detect_mime_type("legacy.doc", ole) == "application/msword"
    assert detect_mime_type("legacy.xls", ole) == "application/vnd.ms-excel"
    assert detect_mime_type("legacy.txt", ole) is None


def test_text_content_under_binary_extension_is_text():
    assert detect_mime_type("0b7c2f.pdf", b"Just plain text.") == "text/plain"
    assert detect_mime_type("photo.png", b"not really an image") == "text/plain"


def test_binary_content_without_signature_keeps_binary_extension():
    assert detect_mime_type("broken.pdf", b"\x00\x01garbage") == "application/pdf"


def test_text_content_uses_extension_for_subtype():
    assert detect_mime_type("data.csv", b"a,b\n1,2") == "text/csv"
    assert detect_mime_type("page.html", b"<html></html>") == "text/html"


@pytest.mark.parametrize(
    "content,expected",
    [
        (b"plain words", "text/plain"),
        (b"<!DOCTYPE html><html></html>", "text/html"),
        (b'<?xml version="1.0"?><rss version="2.0"></rss>', "application/rss+xml"),
        (b'\xef\xbb\xbf<?xml version="1.0"?><root/>', "application/xml"),
    ],
)
def test_text_sniffing_without_known_extension(content, expected):
    assert detect_mime_type("upload", content) == expected


def test_binary_content_without_signature_or_extension_is_none():
    assert detect_mime_type("blob", b"\x00\x01\x02\x03") is None
