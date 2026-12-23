# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""Host-independent file type detection for file processors.

``mimetypes.guess_type`` consults the operating system's MIME database, so the
same upload can resolve to different types (or to nothing) depending on the
host image and Python version. File processors dispatch on the detected type,
so they use this module instead: magic-number sniffing of the content first,
then an in-repo extension table, then Python's built-in table without any
system files.
"""

import io
import mimetypes
import zipfile
from pathlib import PurePath

_DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
_PPTX = "application/vnd.openxmlformats-officedocument.presentationml.presentation"
_XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
_EPUB = "application/epub+zip"

# Spelled the way the file processors' supported_mime_types() spell them.
EXTENSION_MIME_TYPES: dict[str, str] = {
    ".pdf": "application/pdf",
    ".docx": _DOCX,
    ".pptx": _PPTX,
    ".xlsx": _XLSX,
    ".doc": "application/msword",
    ".ppt": "application/vnd.ms-powerpoint",
    ".xls": "application/vnd.ms-excel",
    ".msg": "application/vnd.ms-outlook",
    ".epub": _EPUB,
    ".rtf": "application/rtf",
    ".zip": "application/zip",
    ".eml": "message/rfc822",
    ".json": "application/json",
    ".xml": "application/xml",
    ".rss": "application/rss+xml",
    ".txt": "text/plain",
    ".text": "text/plain",
    ".log": "text/plain",
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".rst": "text/x-rst",
    ".csv": "text/csv",
    ".tsv": "text/tab-separated-values",
    ".html": "text/html",
    ".htm": "text/html",
    ".css": "text/css",
    ".js": "text/javascript",
    ".py": "text/x-python",
    ".yaml": "text/yaml",
    ".yml": "text/yaml",
    ".toml": "text/x-toml",
    ".ini": "text/plain",
    ".sh": "text/x-sh",
    ".sql": "text/x-sql",
    ".c": "text/x-c",
    ".h": "text/x-c",
    ".cpp": "text/x-c++",
    ".java": "text/x-java",
    ".go": "text/x-go",
    ".rs": "text/x-rust",
    ".ts": "text/x-typescript",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
    ".webp": "image/webp",
    ".mp3": "audio/mpeg",
    ".wav": "audio/x-wav",
    ".m4a": "audio/mp4",
}

_OLE_MIME_TYPES = {
    "application/msword",
    "application/vnd.ms-powerpoint",
    "application/vnd.ms-excel",
    "application/vnd.ms-outlook",
}

_ZIP_CONTAINER_MIME_TYPES = {_DOCX, _PPTX, _XLSX, _EPUB}

# Formats _sniff_binary recognizes by signature. Text content carrying one of
# these extensions is mislabeled, not a damaged binary.
_SIGNATURE_MIME_TYPES = {
    "application/pdf",
    "application/zip",
    *_ZIP_CONTAINER_MIME_TYPES,
    *_OLE_MIME_TYPES,
    "image/png",
    "image/jpeg",
    "image/gif",
    "image/bmp",
    "image/tiff",
    "image/webp",
    "audio/mpeg",
    "audio/x-wav",
    "audio/mp4",
}

_TEXT_SNIFF_BYTES = 8192

# Built from the in-module default table only, so the host's MIME files never
# influence the result.
_BUILTIN_MIME_TYPES = mimetypes.MimeTypes(filenames=())


def detect_mime_type(filename: str | None, content: bytes | None = None) -> str | None:
    """Determine a file's MIME type from its content, falling back to its name.

    :param filename: the file's name, used for the extension fallback
    :param content: the file's bytes, when available
    :returns: the MIME type, or None when it cannot be determined
    """
    extension = PurePath(filename).suffix.lower() if filename else ""
    extension_type = mime_type_from_extension(extension)

    if content:
        sniffed = _sniff_binary(content)
        if sniffed == "application/x-ole-storage":
            # .doc, .xls, .ppt and .msg share the OLE container; telling them apart
            # needs a directory walk, so trust the extension when it names one.
            return extension_type if extension_type in _OLE_MIME_TYPES else None
        if sniffed == "application/zip" and extension_type in _ZIP_CONTAINER_MIME_TYPES:
            # An archive whose entries did not identify it (truncated or unusually laid out).
            return extension_type
        if sniffed is not None:
            return sniffed
        if extension_type is not None and extension_type not in _SIGNATURE_MIME_TYPES:
            return extension_type
        text_type = _sniff_text(content)
        if text_type is not None:
            return text_type
        return extension_type

    return extension_type


def mime_type_from_extension(extension: str) -> str | None:
    """Look up a MIME type for a file extension (including the leading dot)."""
    if not extension:
        return None
    extension = extension.lower()
    known = EXTENSION_MIME_TYPES.get(extension)
    if known is not None:
        return known
    builtin, _ = _BUILTIN_MIME_TYPES.guess_type(f"file{extension}")
    return builtin


def _sniff_binary(content: bytes) -> str | None:
    if content.startswith(b"%PDF-"):
        return "application/pdf"
    if content.startswith(b"PK\x03\x04"):
        return _sniff_zip(content)
    if content.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):
        return "application/x-ole-storage"
    if content.startswith(b"{\\rtf"):
        return "application/rtf"
    if content.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if content.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if content.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    # "BM" alone is too common at the start of text; the header's reserved field is zero.
    if content.startswith(b"BM") and len(content) >= 14 and content[6:10] == b"\x00\x00\x00\x00":
        return "image/bmp"
    if content.startswith((b"II*\x00", b"MM\x00*")):
        return "image/tiff"
    if content.startswith(b"RIFF") and content[8:12] == b"WEBP":
        return "image/webp"
    if content.startswith(b"RIFF") and content[8:12] == b"WAVE":
        return "audio/x-wav"
    if content.startswith(b"ID3") and len(content) >= 4 and content[3] in (2, 3, 4):
        return "audio/mpeg"
    if len(content) >= 2 and content[0] == 0xFF and content[1] in (0xFB, 0xF3, 0xF2):
        return "audio/mpeg"
    if content[4:8] == b"ftyp" and content[8:12] in (b"M4A ", b"M4B "):
        return "audio/mp4"
    return None


def _sniff_zip(content: bytes) -> str:
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            names = set(archive.namelist())
            if "mimetype" in names and archive.read("mimetype").strip() == _EPUB.encode():
                return _EPUB
    except (zipfile.BadZipFile, KeyError, OSError):
        return "application/zip"

    if "word/document.xml" in names:
        return _DOCX
    if "xl/workbook.xml" in names:
        return _XLSX
    if "ppt/presentation.xml" in names:
        return _PPTX
    return "application/zip"


def _sniff_text(content: bytes) -> str | None:
    head = content[:_TEXT_SNIFF_BYTES]
    if b"\x00" in head:
        return None
    lowered = head.lstrip(b"\xef\xbb\xbf \t\r\n").lower()
    if lowered.startswith((b"<!doctype html", b"<html")):
        return "text/html"
    if lowered.startswith((b"<?xml", b"<rss")):
        return "application/rss+xml" if b"<rss" in lowered else "application/xml"
    return "text/plain"
