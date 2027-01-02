# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

import base64
import binascii
import re
from typing import Any

import httpx2

from ogx.log import get_logger
from ogx.providers.utils.common.url_validation import PinnedIPTransport, pin_url
from ogx_api import (
    ImageContentItem,
    OpenAIChatCompletionContentPartImageParam,
    OpenAIChatCompletionContentPartTextParam,
    OpenAIFile,
    TextContentItem,
)
from ogx_api.common.errors import ImageFetchError

log = get_logger(name=__name__, category="providers::utils")


def interleaved_content_as_str(
    content: Any,
    sep: str = " ",
) -> str:
    """Convert interleaved content items to a single string.

    Args:
        content: string, content item, or list of content items
        sep: separator between items when content is a list

    Returns:
        Concatenated string representation of the content
    """
    if content is None:
        return ""

    def _process(c) -> str:
        if isinstance(c, str):
            return c
        elif isinstance(c, TextContentItem) or isinstance(c, OpenAIChatCompletionContentPartTextParam):
            return c.text
        elif isinstance(c, ImageContentItem) or isinstance(c, OpenAIChatCompletionContentPartImageParam):
            return "<image>"
        elif isinstance(c, OpenAIFile):
            return "<file>"
        else:
            raise ValueError(f"Unsupported content type: {type(c)}")

    if isinstance(content, list):
        return sep.join(_process(c) for c in content)
    else:
        return _process(content)


async def localize_image_content(uri: str) -> tuple[bytes, str] | None:
    """Download or decode image content from a URI.

    Args:
        uri: HTTP URL or data URI containing the image

    Returns:
        Tuple of (raw_bytes, format_string) or None if URI scheme is unsupported
    """
    if uri.startswith("http"):
        # Pin the connection to the validated IP so a DNS-rebinding swap
        # between the check and the connect cannot redirect the fetch to a
        # private address (GHSA-hxrg-29j5-8xxg, GHSA-9c9j-hmr4-rfvm).
        pins = pin_url(uri)
        # A descriptive User-Agent: hosts like Wikimedia reject requests with
        # a library default (403) and the policy asks for an identifying one.
        async with httpx2.AsyncClient(
            timeout=httpx2.Timeout(30.0, connect=10.0),
            transport=PinnedIPTransport(pins),
            headers={"User-Agent": "ogx/2.0 (image fetch; +https://github.com/ogx-ai/ogx)"},
        ) as client:
            try:
                r = await client.get(uri)
            except httpx2.HTTPError as e:
                # A fetch failure is the client's URL problem, not a server
                # fault: surface it with a machine-readable code so the
                # caller (client or responses loop) can remediate it.
                raise ImageFetchError(f"Failed to fetch image: {e} for {uri[:80]}") from e
            # Validate the response before treating its body as image data:
            # an error page (403/404/5xx) must not become a base64 "image".
            if r.status_code == 404:
                raise ImageFetchError(f"Failed to fetch image: HTTP 404 for {uri[:80]}", code="image_file_not_found")
            if r.status_code >= 400:
                raise ImageFetchError(f"Failed to fetch image: HTTP {r.status_code} for {uri[:80]}")
            content = r.content
            if not content:
                raise ImageFetchError(
                    f"Failed to fetch image: empty response body for {uri[:80]}", code="empty_image_file"
                )
            content_type = r.headers.get("content-type")
            if content_type:
                format = content_type.split("/")[-1]
                if not content_type.startswith("image/"):
                    raise ImageFetchError(
                        f"Failed to fetch image: response was {content_type!r}, not an image, for {uri[:80]}",
                        code="invalid_image_format",
                    )
            else:
                format = "png"

        return content, format
    elif uri.startswith("data"):
        # data:image/{format};base64,{data}
        match = re.match(r"data:image/(\w+);base64,(.+)", uri)
        if not match:
            raise ImageFetchError(f"Failed to parse image data URL: {uri[:40]}...", code="invalid_base64_image")
        fmt, image_data = match.groups()
        try:
            content = base64.b64decode(image_data, validate=True)
        except binascii.Error as e:
            raise ImageFetchError(
                f"Failed to decode base64 image data: {e}", code="invalid_base64_image"
            ) from e
        if not content:
            raise ImageFetchError(
                f"Failed to parse image data URL: empty image data for {uri[:40]}...",
                code="empty_image_file",
            )
        return content, fmt
    else:
        return None
