# Data

`warehouse.duckdb` is generated, not downloaded, so it is not committed. Build it with:

```bash
make data        # or: python -m data_analyst_agent build-warehouse
```

The generator (`src/data_analyst_agent/warehouse.py`) is deterministic for a given seed
(`warehouse.seed` in `configs/config.yaml`). It creates seven tables for the fictional retailer
Acme Outdoor Co. covering 2024-01-01 to 2025-12-31, with growth, weekly and yearly seasonality,
regional tastes, promotions and three planted business events (a Q3 2025 supplier stockout,
a jacket sizing problem from March 2025, and a steady shift to mobile orders).
Every table and column has a description stored as a DuckDB comment, which the MCP server
returns to the agent.
