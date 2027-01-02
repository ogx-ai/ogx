# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

import io
import mimetypes
from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException, UploadFile
from pypdf import PdfReader

from ogx.providers.inline.file_processor.pypdf.config import PyPDFFileProcessorConfig
from ogx.providers.inline.file_processor.pypdf.pypdf import PyPDFFileProcessor


@pytest.fixture
def pypdf_processor():
    config = PyPDFFileProcessorConfig()
    files_api = MagicMock()
    return PyPDFFileProcessor(config, files_api)


async def test_rejects_docx_with_422(pypdf_processor):
    docx_bytes = b"PK\x03\x04fake_docx_content"
    file = UploadFile(filename="test.docx", file=io.BytesIO(docx_bytes))

    with pytest.raises(HTTPException) as exc_info:
        await pypdf_processor.process_file(file=file)

    assert exc_info.value.status_code == 422
    assert "not supported" in exc_info.value.detail.lower()


async def test_rejects_pptx_with_422(pypdf_processor):
    pptx_bytes = b"PK\x03\x04fake_pptx_content"
    file = UploadFile(filename="presentation.pptx", file=io.BytesIO(pptx_bytes))

    with pytest.raises(HTTPException) as exc_info:
        await pypdf_processor.process_file(file=file)

    assert exc_info.value.status_code == 422
    assert "not supported" in exc_info.value.detail.lower()


async def test_rejects_xlsx_with_422(pypdf_processor):
    xlsx_bytes = b"PK\x03\x04fake_xlsx_content"
    file = UploadFile(filename="data.xlsx", file=io.BytesIO(xlsx_bytes))

    with pytest.raises(HTTPException) as exc_info:
        await pypdf_processor.process_file(file=file)

    assert exc_info.value.status_code == 422
    assert "not supported" in exc_info.value.detail.lower()


async def test_allows_pdf(pypdf_processor):
    pdf_bytes = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n2 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>\nendobj\nxref\n0 3\n0000000000 65535 f \n0000000009 00000 n \n0000000058 00000 n \ntrailer\n<< /Size 3 /Root 1 0 R >>\nstartxref\n115\n%%EOF"
    file = UploadFile(filename="test.pdf", file=io.BytesIO(pdf_bytes))

    result = await pypdf_processor.process_file(file=file)
    assert result is not None


async def test_allows_text_files(pypdf_processor):
    text_bytes = b"Hello, this is plain text content for testing."
    file = UploadFile(filename="readme.txt", file=io.BytesIO(text_bytes))

    result = await pypdf_processor.process_file(file=file)
    assert result is not None
    assert len(result.chunks) >= 1


async def test_allows_csv_files(pypdf_processor):
    csv_bytes = b"name,age\nAlice,30\nBob,25"
    file = UploadFile(filename="data.csv", file=io.BytesIO(csv_bytes))

    result = await pypdf_processor.process_file(file=file)
    assert result is not None
    assert len(result.chunks) >= 1


async def test_allows_markdown_files(pypdf_processor):
    md_bytes = b"# Hello\n\nThis is markdown."
    file = UploadFile(filename="README.md", file=io.BytesIO(md_bytes))

    result = await pypdf_processor.process_file(file=file)
    assert result is not None
    assert len(result.chunks) >= 1


async def test_rejects_password_protected_pdf(pypdf_processor):
    pdf_bytes = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n2 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>\nendobj\nxref\n0 3\n0000000000 65535 f \n0000000009 00000 n \n0000000058 00000 n \ntrailer\n<< /Size 3 /Root 1 0 R >>\nstartxref\n115\n%%EOF"
    file = UploadFile(filename="secret.pdf", file=io.BytesIO(pdf_bytes))

    mock_reader = MagicMock(spec=PdfReader)
    mock_reader.is_encrypted = True
    mock_reader.decrypt.return_value = 0

    with patch("ogx.providers.inline.file_processor.pypdf.pypdf.PdfReader", return_value=mock_reader):
        with pytest.raises(HTTPException) as exc_info:
            await pypdf_processor.process_file(file=file)

    assert exc_info.value.status_code == 422
    assert "Password-protected" in exc_info.value.detail


async def test_rejects_corrupted_encrypted_pdf(pypdf_processor):
    pdf_bytes = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n2 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>\nendobj\nxref\n0 3\n0000000000 65535 f \n0000000009 00000 n \n0000000058 00000 n \ntrailer\n<< /Size 3 /Root 1 0 R >>\nstartxref\n115\n%%EOF"
    file = UploadFile(filename="corrupted.pdf", file=io.BytesIO(pdf_bytes))

    mock_reader = MagicMock(spec=PdfReader)
    mock_reader.is_encrypted = True
    mock_reader.decrypt.side_effect = Exception("corrupted encryption metadata")

    with patch("ogx.providers.inline.file_processor.pypdf.pypdf.PdfReader", return_value=mock_reader):
        with pytest.raises(HTTPException) as exc_info:
            await pypdf_processor.process_file(file=file)

    assert exc_info.value.status_code == 422
    assert "Password-protected" in exc_info.value.detail


async def test_allows_owner_encrypted_pdf(pypdf_processor):
    pdf_bytes = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n2 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>\nendobj\nxref\n0 3\n0000000000 65535 f \n0000000009 00000 n \n0000000058 00000 n \ntrailer\n<< /Size 3 /Root 1 0 R >>\nstartxref\n115\n%%EOF"
    file = UploadFile(filename="ibm-earnings.pdf", file=io.BytesIO(pdf_bytes))

    mock_page = MagicMock()
    mock_page.extract_text.return_value = "IBM quarterly earnings results"

    mock_reader = MagicMock(spec=PdfReader)
    mock_reader.is_encrypted = True
    mock_reader.decrypt.return_value = 2
    mock_reader.pages = [mock_page]
    mock_reader.metadata = None

    with patch("ogx.providers.inline.file_processor.pypdf.pypdf.PdfReader", return_value=mock_reader):
        result = await pypdf_processor.process_file(file=file)

    assert result is not None
    assert len(result.chunks) >= 1


async def test_text_without_filename_is_sniffed_as_text(pypdf_processor):
    # A nameless upload used to be named "<uuid>.pdf" and dispatched as a PDF.
    file = UploadFile(filename=None, file=io.BytesIO(b"Just some plain text."))
    result = await pypdf_processor.process_file(file=file)
    assert len(result.chunks) >= 1


async def test_text_dispatch_does_not_depend_on_os_mime_database(pypdf_processor, monkeypatch):
    monkeypatch.setattr(mimetypes, "guess_type", lambda *args, **kwargs: (None, None))
    file = UploadFile(filename="README.md", file=io.BytesIO(b"# Title\n\nBody text."))
    result = await pypdf_processor.process_file(file=file)
    assert len(result.chunks) >= 1
