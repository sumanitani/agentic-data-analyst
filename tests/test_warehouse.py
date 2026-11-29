import pytest

from data_analyst_agent.config import WarehouseConfig
from data_analyst_agent.warehouse import (
    QueryError,
    UnsafeSQLError,
    Warehouse,
    generate_data,
    validate_sql,
)

EXPECTED_TABLES = {"customers", "suppliers", "products", "orders", "order_items", "returns", "marketing_spend"}


def test_generation_is_deterministic():
    cfg = WarehouseConfig(n_customers=200, daily_orders_base=5, seed=3)
    a, b = generate_data(cfg), generate_data(cfg)
    assert set(a) == EXPECTED_TABLES
    assert a["order_items"]["revenue"].sum() == pytest.approx(b["order_items"]["revenue"].sum())


def test_tables_and_comments(small_warehouse):
    wh = Warehouse(str(small_warehouse))
    tables = {t["table"]: t for t in wh.list_tables()}
    assert set(tables) == EXPECTED_TABLES
    assert all(t["description"] for t in tables.values())
    detail = wh.describe_table("orders")
    assert {"order_id", "order_date", "status"} <= {c["name"] for c in detail["columns"]}
    assert len(detail["sample_rows"]) == 3


def test_planted_climbing_stockout(small_warehouse):
    wh = Warehouse(str(small_warehouse))
    r = wh.run_query(
        """SELECT year(o.order_date) AS yr, sum(i.revenue) AS rev
           FROM orders o JOIN order_items i USING (order_id) JOIN products p USING (product_id)
           WHERE p.category = 'Climbing' AND quarter(o.order_date) = 3 GROUP BY 1 ORDER BY 1"""
    )
    rev_2024, rev_2025 = r["rows"][0][1], r["rows"][1][1]
    assert rev_2025 < 0.5 * rev_2024


def test_planted_jacket_returns(small_warehouse):
    wh = Warehouse(str(small_warehouse))
    r = wh.run_query(
        """SELECT o.order_date >= DATE '2025-03-01' AS after_change,
                  count(rt.return_id) * 1.0 / count(*) AS rate
           FROM order_items i JOIN orders o USING (order_id) JOIN products p USING (product_id)
           LEFT JOIN returns rt USING (order_item_id)
           WHERE p.subcategory = 'Jackets' AND p.supplier_id = 8 AND o.status = 'completed'
           GROUP BY 1 ORDER BY 1"""
    )
    before, after = r["rows"][0][1], r["rows"][1][1]
    assert after > 2.5 * before


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE orders",
        "SELECT 1; DROP TABLE orders",
        "SELECT * FROM read_csv('/etc/passwd')",
        "ATTACH 'x.db' AS x",
        "INSERT INTO orders VALUES (1)",
        "PRAGMA database_list",
        "SELECT getenv('HOME')",
    ],
)
def test_unsafe_sql_rejected(sql):
    with pytest.raises(UnsafeSQLError):
        validate_sql(sql)


def test_safe_sql_allowed_with_keywords_in_strings():
    assert validate_sql("SELECT 'drop table' AS note;") == "SELECT 'drop table' AS note"
    assert validate_sql("WITH t AS (SELECT 1 AS x) SELECT x FROM t")


def test_query_truncation_and_errors(small_warehouse):
    wh = Warehouse(str(small_warehouse))
    r = wh.run_query("SELECT order_id FROM orders", max_rows=10)
    assert r["row_count"] == 10 and r["truncated"] is True
    with pytest.raises(QueryError):
        wh.run_query("SELECT no_such_column FROM orders")


def test_estimate_cost_counts_referenced_tables(small_warehouse):
    wh = Warehouse(str(small_warehouse))
    counts = wh.row_counts()
    cost = wh.estimate_cost("SELECT * FROM orders o JOIN customers c USING (customer_id)")
    assert set(cost["tables"]) == {"orders", "customers"}
    assert cost["estimated_rows_scanned"] == counts["orders"] + counts["customers"]
