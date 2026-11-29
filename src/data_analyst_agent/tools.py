"""Warehouse clients used by the graph.

`MCPWarehouseClient` talks to the MCP server over stdio (the production path). It keeps one
MCP session open on a background event loop, so the synchronous LangGraph nodes can call it
like a normal object. `LocalWarehouseClient` calls DuckDB directly and is used in fast tests.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import os
import sys
import threading
from pathlib import Path
from typing import Any, Protocol

from .warehouse import QueryError, UnsafeSQLError, Warehouse


class ToolError(RuntimeError):
    """A warehouse tool call failed (bad SQL, unsafe SQL, unknown table...)."""


class WarehouseClient(Protocol):
    def list_tables(self) -> list[dict[str, Any]]: ...

    def describe_table(self, table: str) -> dict[str, Any]: ...

    def run_query(self, sql: str, max_rows: int = 500) -> dict[str, Any]: ...

    def estimate_cost(self, sql: str) -> dict[str, Any]: ...

    def close(self) -> None: ...


class LocalWarehouseClient:
    """Direct DuckDB access with the same interface and error type as the MCP client."""

    def __init__(self, db_path: str):
        self._wh = Warehouse(db_path)

    def _call(self, fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except (QueryError, UnsafeSQLError) as exc:
            raise ToolError(str(exc)) from exc

    def list_tables(self) -> list[dict[str, Any]]:
        return self._call(self._wh.list_tables)

    def describe_table(self, table: str) -> dict[str, Any]:
        return self._call(self._wh.describe_table, table)

    def run_query(self, sql: str, max_rows: int = 500) -> dict[str, Any]:
        return self._call(self._wh.run_query, sql, max_rows=max_rows)

    def estimate_cost(self, sql: str) -> dict[str, Any]:
        return self._call(self._wh.estimate_cost, sql)

    def close(self) -> None:
        self._wh.close()


class MCPWarehouseClient:
    """Synchronous wrapper around an MCP client session running on a background thread."""

    def __init__(self, db_path: str, timeout_s: float = 60.0, python: str | None = None):
        from mcp import Client, StdioServerParameters

        self._timeout = timeout_s
        # Make sure the server subprocess can import this package even without `pip install -e`.
        src_dir = str(Path(__file__).resolve().parents[1])
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(p for p in (src_dir, env.get("PYTHONPATH", "")) if p)
        params = StdioServerParameters(
            command=python or sys.executable,
            args=["-m", "data_analyst_agent.mcp_server", "--db", db_path],
            env=env,
        )
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True, name="mcp-client")
        self._thread.start()
        self._ready: concurrent.futures.Future[bool] = concurrent.futures.Future()
        self._client: Any = None
        self._stop: asyncio.Event | None = None

        async def serve() -> None:
            try:
                async with Client(params, read_timeout_seconds=timeout_s) as client:
                    self._client = client
                    self._stop = asyncio.Event()
                    self._ready.set_result(True)
                    await self._stop.wait()
            except Exception as exc:  # surface start-up failures to the caller
                if not self._ready.done():
                    self._ready.set_exception(exc)

        self._serve_future = asyncio.run_coroutine_threadsafe(serve(), self._loop)
        self._ready.result(timeout=timeout_s)

    def _call(self, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        future = asyncio.run_coroutine_threadsafe(self._client.call_tool(tool, arguments), self._loop)
        result = future.result(timeout=self._timeout)
        text = "".join(getattr(block, "text", "") for block in result.content)
        if result.is_error:
            raise ToolError(text or f"{tool} failed")
        return json.loads(text)

    def list_tables(self) -> list[dict[str, Any]]:
        return self._call("list_tables", {})["tables"]

    def describe_table(self, table: str) -> dict[str, Any]:
        return self._call("describe_table", {"table": table})

    def run_query(self, sql: str, max_rows: int = 500) -> dict[str, Any]:
        return self._call("run_query", {"sql": sql, "max_rows": max_rows})

    def estimate_cost(self, sql: str) -> dict[str, Any]:
        return self._call("estimate_cost", {"sql": sql})

    def close(self) -> None:
        if self._stop is not None:
            self._loop.call_soon_threadsafe(self._stop.set)
            try:
                self._serve_future.result(timeout=10)
            except Exception:
                pass
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5)


def schema_text(client: WarehouseClient) -> str:
    """Build the schema description the planner and SQL writer see."""
    lines = []
    for info in client.list_tables():
        detail = client.describe_table(info["table"])
        lines.append(f"### {info['table']} ({info['rows']:,} rows): {info['description']}")
        for col in detail["columns"]:
            lines.append(f"- {col['name']} ({col['type']}): {col['description']}")
    return "\n".join(lines)
