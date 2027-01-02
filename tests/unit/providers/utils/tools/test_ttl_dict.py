# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

from unittest.mock import patch

from ogx.providers.utils.tools.ttl_dict import TTLDict


def test_repr_drops_expired_entries_and_keeps_live_ones():
    with patch("ogx.providers.utils.tools.ttl_dict.time.monotonic") as clock:
        clock.return_value = 0.0
        cache = TTLDict(ttl_seconds=10)
        cache["expired-1"] = 1
        cache["expired-2"] = 2

        clock.return_value = 8.0
        cache["live"] = 3

        clock.return_value = 11.0
        assert repr(cache) == "TTLDict(10, {'live': 3})"
        assert list(cache) == ["live"]


def test_repr_without_expired_entries():
    cache = TTLDict(ttl_seconds=3600)
    cache["a"] = 1

    assert repr(cache) == "TTLDict(3600, {'a': 1})"
