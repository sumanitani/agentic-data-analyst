import asyncio
import json

import pytest
from mcp import Client

from data_analyst_agent.mcp_server import create_server
from data_analyst_agent.tools import MCPWarehouseClient, ToolError


def test_in_process_server_tools(small_warehouse):
    async def run():
        async with Client(create_server(str(small_warehouse))) as client:
            names = {t.name for t in (await client.list_tools()).tools}
            ok = await client.call_tool("run_query", {"sql": "SELECT count(*) AS n FROM suppliers"})
            bad = await client.call_tool("run_query", {"sql": "DROP TABLE orders"})
            schema = await client.read_resource("warehouse://schema")
            return names, ok, bad, schema

    names, ok, bad, schema = asyncio.run(run())
    assert names == {"list_tables", "describe_table", "run_query", "estimate_cost"}
    assert not ok.is_error and json.loads(ok.content[0].text)["rows"] == [[8]]
    assert bad.is_error and "Only SELECT queries are allowed" in bad.content[0].text
    assert "order_items" in schema.contents[0].text


def test_stdio_client_round_trip(small_warehouse):
    client = MCPWarehouseClient(str(small_warehouse))
    try:
        tables = {t["table"] for t in client.list_tables()}
        assert "orders" in tables
        result = client.run_query("SELECT region, count(*) AS n FROM customers GROUP BY 1 ORDER BY 1")
        assert result["columns"] == ["region", "n"] and result["row_count"] == 5
        assert client.estimate_cost("SELECT * FROM suppliers")["estimated_rows_scanned"] == 8
        with pytest.raises(ToolError, match="missing_table"):
            client.run_query("SELECT * FROM missing_table")
    finally:
        client.close()
