# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

import os
from datetime import datetime

from redis.asyncio import Redis

from ogx_api.internal.kvstore import KVStore

from ..config import RedisKVStoreConfig


class RedisKVStoreImpl(KVStore):
    """Redis-backed key-value store implementation."""

    def __init__(self, config: RedisKVStoreConfig):
        self.config = config
        self._redis: Redis | None = None

    async def initialize(self) -> None:
        self._redis = Redis.from_url(self.config.url)

    def _client(self) -> Redis:
        if self._redis is None:
            raise RuntimeError("Redis client not initialized")
        return self._redis

    def _namespaced_key(self, key: str) -> str:
        if not self.config.namespace:
            return key
        return f"{self.config.namespace}:{key}"

    def _strip_namespace(self, key: str) -> str:
        if self.config.namespace and key.startswith(f"{self.config.namespace}:"):
            return key[len(self.config.namespace) + 1 :]
        return key

    async def set(self, key: str, value: str, expiration: datetime | None = None) -> None:
        key = self._namespaced_key(key)
        client = self._client()
        await client.set(key, value)
        if expiration:
            await client.expireat(key, expiration)

    async def get(self, key: str) -> str | None:
        key = self._namespaced_key(key)
        client = self._client()
        value = await client.get(key)
        if value is None:
            return None
        if isinstance(value, bytes):
            return value.decode("utf-8")
        if isinstance(value, str):
            return value
        return str(value)

    async def delete(self, key: str) -> None:
        key = self._namespaced_key(key)
        await self._client().delete(key)

    async def _namespaced_keys_in_range(self, start_key: str, end_key: str) -> list[str]:
        """Return sorted namespaced keys k with start_key <= k < end_key (half-open, like other backends)."""
        start_key = self._namespaced_key(start_key)
        end_key = self._namespaced_key(end_key)
        # Every key in [start_key, end_key) shares their common prefix, so SCAN only that prefix.
        prefix = os.path.commonprefix([start_key, end_key])
        pattern = "".join(f"\\{c}" if c in "\\*?[]" else c for c in prefix) + "*"  # escape glob metacharacters
        result: list[str] = []
        async for key in self._client().scan_iter(match=pattern, count=1000):
            key_str = key.decode("utf-8") if isinstance(key, bytes) else str(key)
            if start_key <= key_str < end_key:
                result.append(key_str)
        return sorted(result)

    async def values_in_range(self, start_key: str, end_key: str) -> list[str]:
        keys = await self._namespaced_keys_in_range(start_key, end_key)
        if not keys:
            return []
        values = await self._client().mget(keys)
        return [value.decode("utf-8") if isinstance(value, bytes) else value for value in values if value is not None]

    async def keys_in_range(self, start_key: str, end_key: str) -> list[str]:
        """Get all keys in the given range, with the namespace prefix removed."""
        keys = await self._namespaced_keys_in_range(start_key, end_key)
        return [self._strip_namespace(key) for key in keys]

    async def shutdown(self) -> None:
        if self._redis:
            await self._redis.close()
            self._redis = None
