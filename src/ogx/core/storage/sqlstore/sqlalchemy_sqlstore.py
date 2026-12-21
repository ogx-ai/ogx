# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.
import sqlite3
import ssl
from collections.abc import Mapping, Sequence
from typing import Any, Literal, cast

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    Column,
    DateTime,
    Delete,
    Float,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    and_,
    event,
    exists,
    func,
    inspect,
    or_,
    select,
    text,
)
from sqlalchemy import cast as sql_cast
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.postgresql.dml import Insert as PostgresqlInsert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.dialects.sqlite.dml import Insert as SqliteInsert
from sqlalchemy.engine import Connection
from sqlalchemy.exc import NoSuchTableError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.ext.asyncio.engine import AsyncEngine
from sqlalchemy.ext.asyncio.session import AsyncSession
from sqlalchemy.sql.elements import ColumnElement
from sqlalchemy.types import TypeEngine

from ogx.core.storage.datatypes import PostgresSqlStoreConfig, SqlAlchemySqlStoreConfig, SqliteSqlStoreConfig
from ogx.log import get_logger
from ogx_api import PaginatedResponse
from ogx_api.internal.sqlstore import (
    Aggregate,
    ColumnDefinition,
    ColumnType,
    DeleteOperation,
    JsonField,
    SqlStore,
    SqlValue,
)

logger = get_logger(name=__name__, category="providers::utils")

TYPE_MAPPING: dict[ColumnType, type[TypeEngine[Any]]] = {
    ColumnType.INTEGER: Integer,
    ColumnType.STRING: String,
    ColumnType.FLOAT: Float,
    ColumnType.BOOLEAN: Boolean,
    ColumnType.DATETIME: DateTime,
    ColumnType.TEXT: Text,
    ColumnType.JSON: JSON,
}


def _sqlalchemy_column(
    column_name: str,
    column_type: ColumnType,
    primary_key: bool = False,
    nullable: bool = True,
) -> Column[Any]:
    sqlalchemy_type = TYPE_MAPPING.get(column_type)
    if not sqlalchemy_type:
        raise ValueError(f"Unsupported column type '{column_type}' for column '{column_name}'.")

    return Column(column_name, sqlalchemy_type, primary_key=primary_key, nullable=nullable)


def _build_where_expr(column: ColumnElement[Any], value: Any) -> ColumnElement[Any]:
    """Return a SQLAlchemy expression for a where condition.

    `value` may be a simple scalar (equality) or a mapping like {">": 123}.
    The returned expression is a SQLAlchemy ColumnElement usable in query.where(...).
    """
    if isinstance(value, Mapping):
        if len(value) != 1:
            raise ValueError(f"Operator mapping must have a single operator, got: {value}")
        op, operand = next(iter(value.items()))
        if op == "==" or op == "=":
            return cast(ColumnElement[Any], column == operand)
        if op == ">":
            return cast(ColumnElement[Any], column > operand)
        if op == "<":
            return cast(ColumnElement[Any], column < operand)
        if op == ">=":
            return cast(ColumnElement[Any], column >= operand)
        if op == "<=":
            return cast(ColumnElement[Any], column <= operand)
        if op == "in":
            if isinstance(operand, str | bytes) or not isinstance(operand, Sequence):
                raise ValueError(f"'in' operator requires a sequence operand, got: {operand!r}")
            return cast(ColumnElement[Any], column.in_(operand))
        raise ValueError(f"Unsupported operator '{op}' in where mapping")
    return cast(ColumnElement[Any], column == value)


def _column_or_json_expr(table_obj: Table, ref: str | JsonField) -> ColumnElement[Any]:
    if isinstance(ref, JsonField):
        if ref.column not in table_obj.c:
            raise ValueError(f"Column '{ref.column}' not found in table '{table_obj.name}'")
        col = table_obj.c[ref.column]
        if ref.value_type == "string":
            return cast(ColumnElement[Any], col[ref.key].as_string())
        if ref.value_type == "integer":
            return cast(ColumnElement[Any], sql_cast(col[ref.key].as_string(), BigInteger))
        raise ValueError(f"Unsupported JSON field value_type '{ref.value_type}'")
    if ref not in table_obj.c:
        raise ValueError(f"Column '{ref}' not found in table '{table_obj.name}'")
    return cast(ColumnElement[Any], table_obj.c[ref])


class SqlAlchemySqlStoreImpl(SqlStore):
    """SQLAlchemy-based SQL store implementation supporting SQLite and PostgreSQL backends."""

    def __init__(self, config: SqlAlchemySqlStoreConfig) -> None:
        self.config = config
        self._is_sqlite_backend = isinstance(self.config, SqliteSqlStoreConfig)
        self._engine: AsyncEngine | None = None  # Lazy initialization
        self.async_session: async_sessionmaker[AsyncSession] | None = None
        self.metadata = MetaData()
        self._pending_columns: dict[
            str, list[tuple[str, ColumnType, bool]]
        ] = {}  # table -> [(col_name, col_type, nullable)]

    async def _ensure_engine(self) -> None:
        """Lazy initialization: create engine on first use in the current event loop.

        This fixes event loop mismatch issues when Stack is initialized in a different
        event loop (e.g., ThreadPoolExecutor) than request handling (uvicorn's loop).
        """
        if self._engine is None:
            # Create engine in the current running event loop
            self._engine = self.create_engine()
            self.async_session = async_sessionmaker(self._engine)

            # Create all tables that were registered during initialization
            if self.metadata.tables:
                async with self._engine.begin() as conn:
                    await conn.run_sync(self.metadata.create_all, checkfirst=True)

            # Add all pending columns that were queued during initialization
            for table_name, columns in self._pending_columns.items():
                for col_name, col_type, nullable in columns:
                    await self._add_column_now(table_name, col_name, col_type, nullable)
            self._pending_columns.clear()

    async def shutdown(self) -> None:
        """Dispose of the async engine and close all connections."""
        if self._engine:
            await self._engine.dispose()
            self._engine = None

    def _build_ssl(self) -> ssl.SSLContext | str | None:
        assert isinstance(self.config, PostgresSqlStoreConfig)
        if self.config.ssl_mode in ("verify-full", "verify-ca") and self.config.ca_cert_path:
            ctx = ssl.create_default_context(cafile=self.config.ca_cert_path)
            if self.config.ssl_mode == "verify-ca":
                ctx.check_hostname = False
            return ctx
        if self.config.ssl_mode and self.config.ssl_mode != "disable":
            return self.config.ssl_mode
        return None

    def create_engine(self) -> AsyncEngine:
        # Configure connection args for better concurrency support
        connect_args: dict[str, Any] = {}
        engine_kwargs: dict[str, Any] = {"pool_pre_ping": self.config.pool_pre_ping}
        if self._is_sqlite_backend:
            # SQLite-specific optimizations for concurrent access
            # With WAL mode, most locks resolve in milliseconds, but allow up to 5s for edge cases
            connect_args["timeout"] = 5.0
            connect_args["check_same_thread"] = False  # Allow usage across asyncio tasks
        elif isinstance(self.config, PostgresSqlStoreConfig):
            engine_kwargs["pool_size"] = self.config.pool_size
            engine_kwargs["max_overflow"] = self.config.max_overflow
            if self.config.pool_recycle >= 0:
                engine_kwargs["pool_recycle"] = self.config.pool_recycle
            if self.config.connection_string is not None:
                connect_args["dsn"] = self.config.connection_string.get_secret_value()
            ssl_context = self._build_ssl()
            if ssl_context is not None:
                connect_args["ssl"] = ssl_context

        engine = create_async_engine(
            self.config.engine_str,
            connect_args=connect_args,
            **engine_kwargs,
        )

        # Enable WAL mode for SQLite to support concurrent readers and writers
        if self._is_sqlite_backend:

            @event.listens_for(engine.sync_engine, "connect")
            def set_sqlite_pragma(dbapi_conn: sqlite3.Connection, connection_record: Any) -> None:
                cursor = dbapi_conn.cursor()
                # Enable Write-Ahead Logging for better concurrency
                cursor.execute("PRAGMA journal_mode=WAL")
                # Set busy timeout to 5 seconds (retry instead of immediate failure)
                # With WAL mode, locks should be brief; if we hit 5s there's a bigger issue
                cursor.execute("PRAGMA busy_timeout=5000")
                # Use NORMAL synchronous mode for better performance (still safe with WAL)
                cursor.execute("PRAGMA synchronous=NORMAL")
                cursor.close()

        return engine

    async def create_table(
        self,
        table: str,
        schema: Mapping[str, ColumnType | ColumnDefinition],
    ) -> None:
        # Don't create engine yet - just store table metadata
        # Engine will be created on first data operation
        if not schema:
            raise ValueError(f"No columns defined for table '{table}'.")

        sqlalchemy_columns: list[Column[Any]] = []

        for col_name, col_props in schema.items():
            col_type = None
            is_primary_key = False
            is_nullable = True

            if isinstance(col_props, ColumnType):
                col_type = col_props
            elif isinstance(col_props, ColumnDefinition):
                col_type = col_props.type
                is_primary_key = col_props.primary_key
                is_nullable = col_props.nullable

            sqlalchemy_columns.append(
                _sqlalchemy_column(col_name, col_type, primary_key=is_primary_key, nullable=is_nullable)
            )

        # Register table in metadata - actual creation happens in _ensure_engine()
        if table not in self.metadata.tables:
            Table(table, self.metadata, *sqlalchemy_columns)

            # If engine is already running, create the new table immediately.
            # _ensure_engine() only calls create_all once, so tables registered
            # after that first call would never be physically created.
            if self._engine is not None:
                async with self._engine.begin() as conn:
                    await conn.run_sync(self.metadata.create_all, checkfirst=True)

    async def create_index(self, index_name: str, table: str, columns: Sequence[str]) -> None:
        """Create an index if it does not already exist."""
        if table not in self.metadata.tables:
            raise ValueError(f"Failed to create index '{index_name}': table '{table}' is not registered.")
        table_obj = self.metadata.tables[table]
        missing = [column for column in columns if column not in table_obj.c]
        if missing:
            raise ValueError(
                f"Failed to create index '{index_name}': columns {missing} are not registered on table '{table}'."
            )
        index = next((candidate for candidate in table_obj.indexes if candidate.name == index_name), None)
        if index is None:
            index = Index(index_name, *(table_obj.c[column] for column in columns))
        await self._ensure_engine()
        assert self._engine is not None
        async with self._engine.begin() as connection:
            await connection.run_sync(lambda sync_connection: index.create(sync_connection, checkfirst=True))

    async def insert(self, table: str, data: Mapping[str, SqlValue] | Sequence[Mapping[str, SqlValue]]) -> None:
        await self._ensure_engine()  # Lazy init in current event loop
        assert self.async_session is not None  # _ensure_engine guarantees this
        async with self.async_session() as session:
            await session.execute(self.metadata.tables[table].insert(), data)
            await session.commit()

    async def upsert(
        self,
        table: str,
        data: Mapping[str, SqlValue],
        conflict_columns: list[str],
        update_columns: list[str] | None = None,
        update_where_sql: str | None = None,
        update_where_sql_params: Mapping[str, SqlValue] | None = None,
    ) -> None:
        await self._ensure_engine()  # Lazy init in current event loop
        assert self.async_session is not None  # _ensure_engine guarantees this
        table_obj = self.metadata.tables[table]
        dialect_insert = self._get_dialect_insert(table_obj)
        insert_stmt = dialect_insert.values(**data)

        if update_columns is None:
            update_columns = [col for col in data.keys() if col not in conflict_columns]

        update_mapping = {col: getattr(insert_stmt.excluded, col) for col in update_columns}
        conflict_cols = [table_obj.c[col] for col in conflict_columns]

        update_where = None
        if update_where_sql:
            update_where = text(update_where_sql)
            if update_where_sql_params:
                update_where = update_where.bindparams(**update_where_sql_params)

        stmt = insert_stmt.on_conflict_do_update(
            index_elements=conflict_cols,
            set_=update_mapping,
            where=update_where,
        )

        async with self.async_session() as session:
            await session.execute(stmt)
            await session.commit()

    async def insert_do_nothing(
        self, table: str, data: Mapping[str, SqlValue] | Sequence[Mapping[str, SqlValue]]
    ) -> None:
        """Insert rows, skipping any that would violate a unique constraint.

        Unlike insert, a conflicting row is dropped silently instead of raising, so it is safe
        when several workers race to write the same row (e.g. a one-time migration flag).
        """
        await self._ensure_engine()  # Lazy init in current event loop
        assert self.async_session is not None  # _ensure_engine guarantees this
        table_obj = self.metadata.tables[table]
        stmt = self._get_dialect_insert(table_obj).values(data).on_conflict_do_nothing()
        async with self.async_session() as session:
            await session.execute(stmt)
            await session.commit()

    async def fetch_all(
        self,
        table: str,
        where: Mapping[str, SqlValue] | None = None,
        where_sql: str | None = None,
        where_sql_params: Mapping[str, SqlValue] | None = None,
        limit: int | None = None,
        order_by: list[tuple[str, Literal["asc", "desc"]]] | None = None,
        cursor: tuple[str, str] | None = None,
    ) -> PaginatedResponse:
        await self._ensure_engine()  # Lazy init in current event loop
        assert self.async_session is not None  # _ensure_engine guarantees this
        async with self.async_session() as session:
            table_obj = self.metadata.tables[table]
            query = select(table_obj)

            if where:
                for key, value in where.items():
                    query = query.where(_build_where_expr(table_obj.c[key], value))

            if where_sql:
                clause = text(where_sql)
                if where_sql_params:
                    clause = clause.bindparams(**where_sql_params)
                query = query.where(clause)

            # Handle cursor-based pagination
            if cursor:
                # Validate cursor tuple format
                if not isinstance(cursor, tuple) or len(cursor) != 2:
                    raise ValueError(f"Cursor must be a tuple of (key_column, cursor_id), got: {cursor}")

                # Require order_by for cursor pagination
                if not order_by:
                    raise ValueError("order_by is required when using cursor pagination")

                # Only support single-column ordering for cursor pagination
                if len(order_by) != 1:
                    raise ValueError(
                        f"Cursor pagination only supports single-column ordering, got {len(order_by)} columns"
                    )

                cursor_key_column, cursor_id = cursor
                order_column, order_direction = order_by[0]

                # Verify cursor_key_column exists
                if cursor_key_column not in table_obj.c:
                    raise ValueError(f"Cursor key column '{cursor_key_column}' not found in table '{table}'")

                # Get cursor value for the order column, scoped by the same
                # filters as the main query so the cursor row is the one this page
                # would return (the key column need not be unique across filters)
                cursor_query = select(table_obj.c[order_column]).where(table_obj.c[cursor_key_column] == cursor_id)
                if where:
                    for key, value in where.items():
                        cursor_query = cursor_query.where(_build_where_expr(table_obj.c[key], value))
                if where_sql:
                    cursor_clause = text(where_sql)
                    if where_sql_params:
                        cursor_clause = cursor_clause.bindparams(**where_sql_params)
                    cursor_query = cursor_query.where(cursor_clause)
                cursor_result = await session.execute(cursor_query)
                cursor_row = cursor_result.fetchone()

                if not cursor_row:
                    raise ValueError(f"Record with {cursor_key_column}='{cursor_id}' not found in table '{table}'")

                cursor_value = cursor_row[0]

                # Apply cursor condition based on sort direction. Break ties on the
                # unique cursor key so rows that share the cursor row's order value
                # are not skipped across pages.
                if order_direction == "desc":
                    query = query.where(
                        or_(
                            table_obj.c[order_column] < cursor_value,
                            and_(
                                table_obj.c[order_column] == cursor_value,
                                table_obj.c[cursor_key_column] > cursor_id,
                            ),
                        )
                    )
                else:
                    query = query.where(
                        or_(
                            table_obj.c[order_column] > cursor_value,
                            and_(
                                table_obj.c[order_column] == cursor_value,
                                table_obj.c[cursor_key_column] > cursor_id,
                            ),
                        )
                    )

            # Apply ordering
            if order_by:
                if not isinstance(order_by, list):
                    raise ValueError(
                        f"order_by must be a list of tuples (column, order={['asc', 'desc']}), got {order_by}"
                    )
                for order in order_by:
                    if not isinstance(order, tuple):
                        raise ValueError(
                            f"order_by must be a list of tuples (column, order={['asc', 'desc']}), got {order_by}"
                        )
                    name, order_type = order
                    if name not in table_obj.c:
                        raise ValueError(f"Column '{name}' not found in table '{table}'")
                    if order_type == "asc":
                        query = query.order_by(table_obj.c[name].asc())
                    elif order_type == "desc":
                        query = query.order_by(table_obj.c[name].desc())
                    else:
                        raise ValueError(f"Invalid order '{order_type}' for column '{name}'")

            # Append a unique tiebreaker to the ORDER BY so rows that share the
            # primary order value have a stable total order across pages. On cursor
            # pages this is the cursor key; otherwise the table's primary key.
            tiebreaker_column = None
            if cursor:
                tiebreaker_column = cursor[0]
            else:
                primary_key_columns = list(table_obj.primary_key.columns)
                if len(primary_key_columns) == 1:
                    tiebreaker_column = primary_key_columns[0].name
            if (
                tiebreaker_column is not None
                and order_by
                and tiebreaker_column not in [column_name for column_name, _ in order_by]
            ):
                query = query.order_by(table_obj.c[tiebreaker_column].asc())

            # Fetch limit + 1 to determine has_more
            fetch_limit = limit
            if limit:
                fetch_limit = limit + 1

            if fetch_limit:
                query = query.limit(fetch_limit)

            result = await session.execute(query)
            # Iterate directly - if no rows, list comprehension yields empty list
            rows = [dict(row._mapping) for row in result]

            # Always return pagination result
            has_more = False
            if limit and len(rows) > limit:
                has_more = True
                rows = rows[:limit]

            return PaginatedResponse(data=rows, has_more=has_more)

    async def fetch_one(
        self,
        table: str,
        where: Mapping[str, SqlValue] | None = None,
        where_sql: str | None = None,
        where_sql_params: Mapping[str, SqlValue] | None = None,
        order_by: list[tuple[str, Literal["asc", "desc"]]] | None = None,
    ) -> dict[str, SqlValue] | None:
        result = await self.fetch_all(table, where, where_sql, where_sql_params, limit=1, order_by=order_by)
        if not result.data:
            return None
        return result.data[0]

    async def aggregate(
        self,
        table: str,
        group_by: Sequence[str | JsonField],
        aggregates: Sequence[Aggregate],
        where: Mapping[str, SqlValue] | None = None,
        where_sql: str | None = None,
        where_sql_params: Mapping[str, SqlValue] | None = None,
    ) -> list[dict[str, SqlValue]]:
        if not aggregates:
            raise ValueError("aggregates must be non-empty")
        await self._ensure_engine()  # Lazy init in current event loop
        assert self.async_session is not None  # _ensure_engine guarantees this
        async with self.async_session() as session:
            table_obj = self.metadata.tables[table]

            select_cols: list[Any] = []
            group_exprs: list[ColumnElement[Any]] = []
            for ref in group_by:
                expr = _column_or_json_expr(table_obj, ref)
                label = (ref.alias or ref.key) if isinstance(ref, JsonField) else ref
                select_cols.append(expr.label(label))
                group_exprs.append(expr)

            for agg in aggregates:
                if agg.func == "count":
                    agg_expr: Any = (
                        func.count() if agg.column is None else func.count(_column_or_json_expr(table_obj, agg.column))
                    )
                elif agg.func == "sum":
                    if agg.column is None:
                        raise ValueError(f"Aggregate '{agg.alias}' with func='sum' requires a column")
                    sum_target = _column_or_json_expr(table_obj, agg.column)
                    agg_expr = func.coalesce(func.sum(sum_target), 0)
                    if (isinstance(agg.column, JsonField) and agg.column.value_type == "integer") or (
                        isinstance(agg.column, str) and isinstance(table_obj.c[agg.column].type, Integer)
                    ):
                        agg_expr = sql_cast(agg_expr, BigInteger)
                else:
                    raise ValueError(f"Unsupported aggregate function '{agg.func}'")
                select_cols.append(agg_expr.label(agg.alias))

            query = select(*select_cols).select_from(table_obj)
            if where:
                for key, value in where.items():
                    query = query.where(_build_where_expr(table_obj.c[key], value))
            if where_sql:
                clause = text(where_sql)
                if where_sql_params:
                    clause = clause.bindparams(**where_sql_params)
                query = query.where(clause)
            if group_exprs:
                query = query.group_by(*group_exprs)

            result = await session.execute(query)
            return [dict(row._mapping) for row in result]

    async def update(
        self,
        table: str,
        data: Mapping[str, SqlValue],
        where: Mapping[str, SqlValue],
        where_sql: str | None = None,
        where_sql_params: Mapping[str, SqlValue] | None = None,
    ) -> None:
        await self._ensure_engine()  # Lazy init in current event loop
        assert self.async_session is not None  # _ensure_engine guarantees this
        if not where:
            raise ValueError("where is required for update")

        async with self.async_session() as session:
            stmt = self.metadata.tables[table].update()
            for key, value in where.items():
                stmt = stmt.where(_build_where_expr(self.metadata.tables[table].c[key], value))
            if where_sql:
                clause = text(where_sql)
                if where_sql_params:
                    clause = clause.bindparams(**where_sql_params)
                stmt = stmt.where(clause)
            await session.execute(stmt, data)
            await session.commit()

    def _build_delete_statement(
        self,
        table: str,
        where: Mapping[str, SqlValue],
        where_sql: str | None = None,
        where_sql_params: Mapping[str, SqlValue] | None = None,
    ) -> tuple[Delete, Mapping[str, SqlValue] | None]:
        if not where:
            raise ValueError("where is required for delete")

        stmt = self.metadata.tables[table].delete()
        for key, value in where.items():
            stmt = stmt.where(_build_where_expr(self.metadata.tables[table].c[key], value))
        if where_sql:
            clause = text(where_sql)
            if where_sql_params:
                clause = clause.bindparams(**where_sql_params)
            stmt = stmt.where(clause)
        return stmt, where_sql_params

    async def delete(
        self,
        table: str,
        where: Mapping[str, SqlValue],
        where_sql: str | None = None,
        where_sql_params: Mapping[str, SqlValue] | None = None,
    ) -> None:
        await self._ensure_engine()  # Lazy init in current event loop
        assert self.async_session is not None  # _ensure_engine guarantees this
        async with self.async_session() as session:
            stmt, params = self._build_delete_statement(table, where, where_sql, where_sql_params)
            await session.execute(stmt, params)
            await session.commit()

    async def delete_many(self, operations: Sequence[DeleteOperation]) -> None:
        await self._ensure_engine()  # Lazy init in current event loop
        assert self.async_session is not None  # _ensure_engine guarantees this
        if not operations:
            return

        async with self.async_session() as session:
            async with session.begin():
                for operation in operations:
                    stmt, params = self._build_delete_statement(
                        operation.table,
                        operation.where,
                        operation.where_sql,
                        operation.where_sql_params,
                    )
                    await session.execute(stmt, params)

    async def add_column_if_not_exists(
        self,
        table: str,
        column_name: str,
        column_type: ColumnType,
        nullable: bool = True,
    ) -> None:
        """Queue a column to be added when engine is created, or add it now if engine exists."""
        self._add_column_to_metadata(table, column_name, column_type, nullable)
        if self._engine is None:
            # Engine not created yet - queue this column addition for later
            if table not in self._pending_columns:
                self._pending_columns[table] = []
            self._pending_columns[table].append((column_name, column_type, nullable))
        else:
            # Engine already exists - add column immediately
            await self._add_column_now(table, column_name, column_type, nullable)

    def _add_column_to_metadata(
        self,
        table: str,
        column_name: str,
        column_type: ColumnType,
        nullable: bool = True,
    ) -> None:
        if table in self.metadata.tables and column_name not in self.metadata.tables[table].c:
            self.metadata.tables[table].append_column(_sqlalchemy_column(column_name, column_type, nullable=nullable))

    async def _add_column_now(
        self,
        table: str,
        column_name: str,
        column_type: ColumnType,
        nullable: bool = True,
    ) -> None:
        """Actually add a column to an existing table if the column doesn't already exist."""
        assert self._engine is not None  # Only called when engine exists
        try:
            async with self._engine.begin() as conn:

                def check_column_exists(sync_conn: Connection) -> tuple[bool, bool]:
                    inspector = inspect(sync_conn)

                    table_names = inspector.get_table_names()
                    if table not in table_names:
                        return False, False  # table doesn't exist, column doesn't exist

                    existing_columns = inspector.get_columns(table)
                    column_names = [col["name"] for col in existing_columns]

                    return True, column_name in column_names  # table exists, column exists or not

                table_exists, column_exists = await conn.run_sync(check_column_exists)
                if not table_exists or column_exists:
                    return

                # Create the ALTER TABLE statement
                # Note: We need to get the dialect-specific type name
                dialect = self._engine.dialect
                type_impl = TYPE_MAPPING[column_type]()
                compiled_type = type_impl.compile(dialect=dialect)

                nullable_clause = "" if nullable else " NOT NULL"
                quoted_table = f'"{table}"' if not self._is_sqlite_backend else table
                quoted_column = f'"{column_name}"' if not self._is_sqlite_backend else column_name
                add_column_sql = text(
                    f"ALTER TABLE {quoted_table} ADD COLUMN {quoted_column} {compiled_type}{nullable_clause}"
                )

                await conn.execute(add_column_sql)
        except Exception as e:
            error_msg = str(e).lower()
            if "already exists" in error_msg or "duplicate column" in error_msg:
                logger.debug("Column already exists, skipping", table=table, column=column_name)
            else:
                raise RuntimeError(f"Failed to add column {column_name} to {table}") from e

    async def table_exists(self, table: str) -> bool:
        """Return whether ``table`` is present in the database, registered with this store or not."""
        await self._ensure_engine()  # Lazy init in current event loop
        assert self._engine is not None  # _ensure_engine guarantees this
        async with self._engine.connect() as conn:
            return bool(await conn.run_sync(lambda sync_conn: inspect(sync_conn).has_table(table)))

    async def primary_key_columns(self, table: str) -> list[str] | None:
        """Return the primary key columns of ``table`` as the database has them, or None if it is absent."""
        await self._ensure_engine()  # Lazy init in current event loop
        assert self._engine is not None  # _ensure_engine guarantees this

        def read_primary_key(sync_conn: Connection) -> list[str] | None:
            inspector = inspect(sync_conn)
            if not inspector.has_table(table):
                return None
            try:
                return list(inspector.get_pk_constraint(table)["constrained_columns"])
            except NoSuchTableError:
                # The table was renamed or dropped between the existence check and this read.
                return None

        async with self._engine.connect() as conn:
            primary_key: list[str] | None = await conn.run_sync(read_primary_key)
            return primary_key

    async def rename_table(self, table: str, new_name: str) -> None:
        """Rename ``table`` to ``new_name`` in its own transaction, freeing the old name for a replacement.

        Any registration of ``table`` with this store is dropped so that ``create_table`` can
        register a table of a different shape under the old name afterwards.
        """
        await self._ensure_engine()  # Lazy init in current event loop
        assert self._engine is not None  # _ensure_engine guarantees this
        quote = self._engine.dialect.identifier_preparer.quote
        async with self._engine.begin() as conn:
            await conn.execute(text(f"ALTER TABLE {quote(table)} RENAME TO {quote(new_name)}"))
        if table in self.metadata.tables:
            self.metadata.remove(self.metadata.tables[table])

    async def copy_missing_rows(self, source_table: str, target_table: str, key_columns: Sequence[str]) -> int:
        """Insert every row of ``source_table`` whose key is absent from ``target_table``.

        Only columns present in both tables are copied, so the tables may differ in
        shape. Returns the number of rows inserted, or 0 when ``source_table`` does
        not exist. Safe to run on every startup, which makes it usable for carrying
        data over to a replacement table.
        """
        await self._ensure_engine()  # Lazy init in current event loop
        assert self._engine is not None  # _ensure_engine guarantees this
        target = self.metadata.tables[target_table]

        async with self._engine.begin() as conn:

            def reflect_source(sync_conn: Connection) -> Table | None:
                inspector = inspect(sync_conn)
                if source_table not in inspector.get_table_names():
                    return None
                return Table(source_table, MetaData(), autoload_with=sync_conn)

            source = await conn.run_sync(reflect_source)
            if source is None:
                return 0

            columns = [column.name for column in source.columns if column.name in target.c]
            missing_keys = [key for key in key_columns if key not in columns]
            if missing_keys:
                raise ValueError(
                    f"Failed to copy rows from {source_table} to {target_table}: key columns {missing_keys} "
                    "are not present in both tables"
                )

            already_present = exists().where(and_(*(target.c[key] == source.c[key] for key in key_columns)))
            select_missing = select(*(source.c[name] for name in columns)).where(~already_present)
            # ON CONFLICT DO NOTHING makes the copy safe under concurrent workers that start
            # migrating the same database at once: a row a sibling inserts first is skipped,
            # not an error.
            insert_missing = (
                self._get_dialect_insert(target).from_select(columns, select_missing).on_conflict_do_nothing()
            )
            result = await conn.execute(insert_missing)
            return int(result.rowcount or 0)

    def _get_dialect_insert(self, table: Table) -> PostgresqlInsert | SqliteInsert:
        if self._is_sqlite_backend:
            return sqlite_insert(table)
        else:
            return pg_insert(table)
