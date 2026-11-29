"""MCP server that exposes the warehouse as read-only tools.

Any MCP-compatible client (this agent, Claude Desktop, an IDE) can connect to it:

    python -m data_analyst_agent.mcp_server --db data/warehouse.duckdb
"""

from __future__ import annotations

import argparse
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from .config import load_settings
from .warehouse import QueryError, UnsafeSQLError, Warehouse

READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False)


def _safely(fn, *args, **kwargs):
    """Turn expected failures into MCP tool errors whose text reaches the client.

    The agent needs the database's error message to correct its own SQL.
    """
    try:
        return fn(*args, **kwargs)
    except (QueryError, UnsafeSQLError) as exc:
        raise ToolError(str(exc)) from exc


def create_server(db_path: str, max_rows_cap: int = 2000) -> MCPServer:
    """Build the MCP server. Kept as a factory so tests can run it in-process."""
    warehouse = Warehouse(db_path)
    server = MCPServer(
        "acme-warehouse",
        instructions=(
            "Read-only SQL access to the Acme Outdoor Co. analytics warehouse (DuckDB dialect). "
            "Call list_tables and describe_table before writing queries."
        ),
    )

    @server.tool(annotations=READ_ONLY)
    def list_tables() -> dict[str, Any]:
        """List every table with its row count and description."""
        return {"tables": warehouse.list_tables()}

    @server.tool(annotations=READ_ONLY)
    def describe_table(table: str) -> dict[str, Any]:
        """Columns, types, descriptions and three sample rows for one table."""
        return _safely(warehouse.describe_table, table)

    @server.tool(annotations=READ_ONLY)
    def run_query(sql: str, max_rows: int = 500) -> dict[str, Any]:
        """Run one read-only DuckDB SELECT and return columns and rows (capped)."""
        return _safely(warehouse.run_query, sql, max_rows=min(int(max_rows), max_rows_cap))

    @server.tool(annotations=READ_ONLY)
    def estimate_cost(sql: str) -> dict[str, Any]:
        """Estimate how many rows a query would scan, so callers can ask for approval first."""
        return _safely(warehouse.estimate_cost, sql)

    @server.resource("warehouse://schema")
    def schema() -> str:
        """The full warehouse schema as markdown."""
        return warehouse.schema_markdown()

    return server


def main() -> None:
    settings = load_settings()
    parser = argparse.ArgumentParser(description="Acme warehouse MCP server (stdio)")
    parser.add_argument("--db", default=str(settings.resolve(settings.warehouse.path)))
    parser.add_argument("--max-rows", type=int, default=settings.agent.max_result_rows)
    args = parser.parse_args()
    create_server(args.db, args.max_rows).run("stdio")


if __name__ == "__main__":
    main()
