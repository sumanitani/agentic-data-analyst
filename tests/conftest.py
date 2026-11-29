from __future__ import annotations

import pytest

from data_analyst_agent.config import AgentConfig, Settings, WarehouseConfig
from data_analyst_agent.tools import LocalWarehouseClient
from data_analyst_agent.warehouse import build_warehouse


@pytest.fixture(scope="session")
def small_warehouse(tmp_path_factory):
    """A small but complete warehouse (same generator, fewer customers and orders)."""
    path = tmp_path_factory.mktemp("wh") / "warehouse.duckdb"
    cfg = WarehouseConfig(n_customers=600, daily_orders_base=12, seed=7)
    build_warehouse(path, cfg)
    return path


@pytest.fixture
def settings(small_warehouse, tmp_path):
    return Settings(
        warehouse=WarehouseConfig(path=str(small_warehouse), n_customers=600, daily_orders_base=12, seed=7),
        agent=AgentConfig(approval_row_threshold=10_000_000),
        mcp_transport="local",
        runs_dir=str(tmp_path / "runs"),
        checkpoint_db=str(tmp_path / "runs" / "checkpoints.sqlite"),
        reports_dir=str(tmp_path / "reports"),
    )


@pytest.fixture
def client(small_warehouse):
    c = LocalWarehouseClient(str(small_warehouse))
    yield c
    c.close()
