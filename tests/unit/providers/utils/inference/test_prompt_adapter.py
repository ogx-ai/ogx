# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

from unittest.mock import AsyncMock, patch

import httpx2
import pytest

from ogx.providers.utils.common.url_validation import PinnedIPTransport
from ogx.providers.utils.inference.prompt_adapter import localize_image_content
from ogx_api.common.errors import ImageFetchError


class TestLocalizeImageContentSSRF:
    async def test_rejects_loopback_url(self):
        with pytest.raises(ValueError, match="private IP"):
            await localize_image_content("http://127.0.0.1/image.png")

    async def test_rejects_metadata_url(self):
        with pytest.raises(ValueError, match="private IP"):
            await localize_image_content("http://169.254.169.254/latest/meta-data/")

    @patch("ogx.providers.utils.common.url_validation.socket.getaddrinfo")
    async def test_rejects_hostname_resolving_to_private(self, mock_getaddrinfo):
        mock_getaddrinfo.return_value = [
            (2, 1, 6, "", ("10.0.0.1", 0)),
        ]
        with pytest.raises(ValueError, match="private IP"):
            await localize_image_content("http://rebind.example.com/image.png")

    @patch("ogx.providers.utils.common.url_validation.socket.getaddrinfo")
    async def test_fetches_public_url_through_pinned_transport(self, mock_getaddrinfo):
        mock_getaddrinfo.return_value = [
            (2, 1, 6, "", ("93.184.216.34", 0)),
        ]

        captured: dict = {}

        class FakeClient:
            def __init__(self, **kwargs):
                captured.update(kwargs)

            async def __aenter__(self):
                self.get = AsyncMock(
                    return_value=httpx2.Response(200, content=b"img", headers={"content-type": "image/png"})
                )
                return self

            async def __aexit__(self, *exc):
                return False

        with patch("ogx.providers.utils.inference.prompt_adapter.httpx2.AsyncClient", FakeClient):
            content, fmt = await localize_image_content("http://example.com/image.png")

        assert (content, fmt) == (b"img", "png")
        transport = captured["transport"]
        assert isinstance(transport, PinnedIPTransport)
        assert transport._pins == {"example.com": ["93.184.216.34"]}

    @pytest.mark.parametrize(
        ("status", "expected_code"),
        [
            (403, "failed_to_download_image"),
            (404, "image_file_not_found"),
            (500, "failed_to_download_image"),
        ],
    )
    @patch("ogx.providers.utils.common.url_validation.socket.getaddrinfo")
    async def test_error_response_raises_instead_of_returning_body(self, mock_getaddrinfo, status, expected_code):
        mock_getaddrinfo.return_value = [
            (2, 1, 6, "", ("93.184.216.34", 0)),
        ]

        class FakeClient:
            def __init__(self, **kwargs):
                pass

            async def __aenter__(self):
                self.get = AsyncMock(
                    return_value=httpx2.Response(
                        status,
                        content=b"Please set a user-agent and respect our robot policy",
                        headers={"content-type": "text/plain"},
                    )
                )
                return self

            async def __aexit__(self, *exc):
                return False

        with patch("ogx.providers.utils.inference.prompt_adapter.httpx2.AsyncClient", FakeClient):
            with pytest.raises(ImageFetchError, match=f"Failed to fetch image: HTTP {status}") as exc_info:
                await localize_image_content("http://example.com/image.jpg")
            assert exc_info.value.code == expected_code

    @patch("ogx.providers.utils.common.url_validation.socket.getaddrinfo")
    async def test_non_image_content_type_raises(self, mock_getaddrinfo):
        mock_getaddrinfo.return_value = [
            (2, 1, 6, "", ("93.184.216.34", 0)),
        ]

        class FakeClient:
            def __init__(self, **kwargs):
                pass

            async def __aenter__(self):
                self.get = AsyncMock(
                    return_value=httpx2.Response(
                        200, content=b"<html>not an image</html>", headers={"content-type": "text/html"}
                    )
                )
                return self

            async def __aexit__(self, *exc):
                return False

        with patch("ogx.providers.utils.inference.prompt_adapter.httpx2.AsyncClient", FakeClient):
            with pytest.raises(ImageFetchError, match=r"not an image") as exc_info:
                await localize_image_content("http://example.com/image.png")
            assert exc_info.value.code == "invalid_image_format"

    @patch("ogx.providers.utils.common.url_validation.socket.getaddrinfo")
    async def test_empty_body_raises(self, mock_getaddrinfo):
        mock_getaddrinfo.return_value = [
            (2, 1, 6, "", ("93.184.216.34", 0)),
        ]

        class FakeClient:
            def __init__(self, **kwargs):
                pass

            async def __aenter__(self):
                self.get = AsyncMock(
                    return_value=httpx2.Response(204, content=b"", headers={"content-type": "image/png"})
                )
                return self

            async def __aexit__(self, *exc):
                return False

        with patch("ogx.providers.utils.inference.prompt_adapter.httpx2.AsyncClient", FakeClient):
            with pytest.raises(ImageFetchError, match="empty response body") as exc_info:
                await localize_image_content("http://example.com/image.png")
            assert exc_info.value.code == "empty_image_file"

    @patch("ogx.providers.utils.common.url_validation.socket.getaddrinfo")
    async def test_network_error_raises_typed_error(self, mock_getaddrinfo):
        mock_getaddrinfo.return_value = [
            (2, 1, 6, "", ("93.184.216.34", 0)),
        ]

        class FakeClient:
            def __init__(self, **kwargs):
                pass

            async def __aenter__(self):
                self.get = AsyncMock(side_effect=httpx2.ConnectError("connection refused"))
                return self

            async def __aexit__(self, *exc):
                return False

        with patch("ogx.providers.utils.inference.prompt_adapter.httpx2.AsyncClient", FakeClient):
            with pytest.raises(ImageFetchError, match="Failed to fetch image") as exc_info:
                await localize_image_content("http://example.com/image.jpg")
            assert exc_info.value.code == "failed_to_download_image"

    @patch("ogx.providers.utils.common.url_validation.socket.getaddrinfo")
    async def test_sends_user_agent(self, mock_getaddrinfo):
        mock_getaddrinfo.return_value = [
            (2, 1, 6, "", ("93.184.216.34", 0)),
        ]

        captured: dict = {}

        class FakeClient:
            def __init__(self, **kwargs):
                captured.update(kwargs)

            async def __aenter__(self):
                self.get = AsyncMock(
                    return_value=httpx2.Response(200, content=b"img", headers={"content-type": "image/jpeg"})
                )
                return self

            async def __aexit__(self, *exc):
                return False

        with patch("ogx.providers.utils.inference.prompt_adapter.httpx2.AsyncClient", FakeClient):
            content, fmt = await localize_image_content("http://example.com/image.jpg")

        assert (content, fmt) == (b"img", "jpeg")
        assert captured["headers"]["User-Agent"].startswith("ogx/")


class TestLocalizeImageContentDataURL:
    async def test_valid_data_url_decodes(self):
        # 1x1 PNG-like payload ("img" -> aW1n)
        content, fmt = await localize_image_content("data:image/png;base64,aW1n")
        assert (content, fmt) == (b"img", "png")

    @pytest.mark.parametrize(
        "uri",
        [
            "data:text/plain;base64,xyz",
            "data:image/png;base64,AAAAA",
            "data:image/png;base64,not_valid_base64_data!!!",
            "data:image/png;base64,!!!",
            "data:image/png;base64,",
        ],
    )
    async def test_invalid_data_url_raises_invalid_base64_image(self, uri):
        with pytest.raises(ImageFetchError) as exc_info:
            await localize_image_content(uri)
        assert exc_info.value.code == "invalid_base64_image"
