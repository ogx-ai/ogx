# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Literal, Protocol

from pydantic import BaseModel

from ogx_api import PaginatedResponse

# A recursive JSON-compatible value: a scalar, a sequence, or a mapping of the same.
# Sequence/Mapping (not list/dict) so the recursive alias stays covariant and accepts
# the list[X] / dict[X, Y] literals callers actually construct.
# A PEP 695 ``type`` statement is required: an implicit recursive alias of the form
# ``X = ... X ...`` blows Pydantic's schema generator into a RecursionError.
type JsonValue = str | int | float | bool | None | Sequence["JsonValue"] | Mapping[str, "JsonValue"]
# A value storable in a SQL column: a JSON value, plus datetime for DATETIME columns.
type SqlValue = JsonValue | datetime


class ColumnType(Enum):
    """Supported SQL column data types for table schema definitions."""

    INTEGER = "INTEGER"
    STRING = "STRING"
    TEXT = "TEXT"
    FLOAT = "FLOAT"
    BOOLEAN = "BOOLEAN"
    JSON = "JSON"
    DATETIME = "DATETIME"


class ColumnDefinition(BaseModel):
    """Schema definition for a single SQL table column."""

    type: ColumnType
    primary_key: bool = False
    nullable: bool = True
    default: SqlValue | None = None


@dataclass(frozen=True)
class DeleteOperation:
    """A single SQL delete operation."""

    table: str
    where: Mapping[str, SqlValue]
    where_sql: str | None = None
    where_sql_params: Mapping[str, SqlValue] | None = None


@dataclass(frozen=True)
class JsonField:
    """Reference to a top-level field inside a JSON column."""

    column: str
    key: str
    value_type: Literal["string", "integer"] = "string"
    alias: str | None = None


@dataclass(frozen=True)
class Aggregate:
    """An aggregate expression for grouped SQL queries."""

    func: Literal["count", "sum"]
    alias: str
    column: str | JsonField | None = None


class SqlStore(Protocol):
    """Protocol for common SQL-store functionality."""

    async def create_table(self, table: str, schema: Mapping[str, ColumnType | ColumnDefinition]) -> None: ...

    async def create_index(self, index_name: str, table: str, columns: Sequence[str]) -> None: ...

    async def insert(self, table: str, data: Mapping[str, SqlValue] | Sequence[Mapping[str, SqlValue]]) -> None: ...

    async def upsert(
        self,
        table: str,
        data: Mapping[str, SqlValue],
        conflict_columns: list[str],
        update_columns: list[str] | None = None,
        update_where_sql: str | None = None,
        update_where_sql_params: Mapping[str, SqlValue] | None = None,
    ) -> None: ...

    async def insert_do_nothing(
        self, table: str, data: Mapping[str, SqlValue] | Sequence[Mapping[str, SqlValue]]
    ) -> None: ...

    async def fetch_all(
        self,
        table: str,
        where: Mapping[str, SqlValue] | None = None,
        where_sql: str | None = None,
        where_sql_params: Mapping[str, SqlValue] | None = None,
        limit: int | None = None,
        order_by: list[tuple[str, Literal["asc", "desc"]]] | None = None,
        cursor: tuple[str, str] | None = None,
    ) -> PaginatedResponse: ...

    async def fetch_one(
        self,
        table: str,
        where: Mapping[str, SqlValue] | None = None,
        where_sql: str | None = None,
        where_sql_params: Mapping[str, SqlValue] | None = None,
        order_by: list[tuple[str, Literal["asc", "desc"]]] | None = None,
    ) -> dict[str, SqlValue] | None: ...

    async def aggregate(
        self,
        table: str,
        group_by: Sequence[str | JsonField],
        aggregates: Sequence[Aggregate],
        where: Mapping[str, SqlValue] | None = None,
        where_sql: str | None = None,
        where_sql_params: Mapping[str, SqlValue] | None = None,
    ) -> list[dict[str, SqlValue]]: ...

    async def update(
        self,
        table: str,
        data: Mapping[str, SqlValue],
        where: Mapping[str, SqlValue],
        where_sql: str | None = None,
        where_sql_params: Mapping[str, SqlValue] | None = None,
    ) -> None: ...

    async def delete(
        self,
        table: str,
        where: Mapping[str, SqlValue],
        where_sql: str | None = None,
        where_sql_params: Mapping[str, SqlValue] | None = None,
    ) -> None: ...

    async def delete_many(self, operations: Sequence[DeleteOperation]) -> None: ...

    async def add_column_if_not_exists(
        self,
        table: str,
        column_name: str,
        column_type: ColumnType,
        nullable: bool = True,
    ) -> None: ...

    async def table_exists(self, table: str) -> bool: ...

    async def primary_key_columns(self, table: str) -> list[str] | None: ...

    async def rename_table(self, table: str, new_name: str) -> None: ...

    async def copy_missing_rows(self, source_table: str, target_table: str, key_columns: Sequence[str]) -> int: ...

    async def shutdown(self) -> None: ...


__all__ = [
    "Aggregate",
    "ColumnDefinition",
    "ColumnType",
    "DeleteOperation",
    "JsonField",
    "JsonValue",
    "SqlStore",
    "SqlValue",
]
