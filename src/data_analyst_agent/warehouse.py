"""Synthetic analytics warehouse for "Acme Outdoor Co." plus safe, read-only query access.

The data is synthetic but realistic: growth, weekly and yearly seasonality, regional tastes,
promotions, and three planted business events that the agent should be able to discover:

1. Climbing stockout: supplier "Summit Gear Ltd" could not deliver from 2025-07-01 to
   2025-09-30, so its Climbing products sold far less. The West, which buys the most
   Climbing gear, sees the biggest revenue hit.
2. Jacket sizing problem: jackets from "EverDry Apparel" changed sizing on 2025-03-01, and
   their return rate jumped, mostly with the reason "Size issue".
3. Mobile shift: the share of orders placed on the mobile app grows steadily over the two years.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from .config import WarehouseConfig

REGIONS: dict[str, list[str]] = {
    "Northeast": ["NY", "MA", "PA", "NJ", "NH"],
    "Southeast": ["FL", "GA", "NC", "VA", "TN"],
    "Midwest": ["IL", "OH", "MI", "MN", "WI"],
    "Southwest": ["TX", "AZ", "NM", "OK", "NV"],
    "West": ["CA", "WA", "OR", "CO", "UT"],
}
REGION_WEIGHTS = np.array([0.22, 0.20, 0.18, 0.17, 0.23])

CATEGORIES = ["Camping", "Hiking", "Climbing", "Water Sports", "Apparel"]
CATEGORY_BASE = np.array([0.22, 0.24, 0.14, 0.15, 0.25])
# How much each region over- or under-buys each category (rows: regions, cols: categories).
REGION_AFFINITY = np.array(
    [
        [0.9, 1.2, 0.7, 0.8, 1.4],  # Northeast
        [1.0, 0.9, 0.5, 1.8, 0.9],  # Southeast
        [1.5, 1.0, 0.6, 0.9, 1.0],  # Midwest
        [1.0, 1.4, 0.9, 0.8, 0.8],  # Southwest
        [0.7, 0.9, 6.0, 1.2, 0.8],  # West
    ]
)

SUBCATEGORIES: dict[str, list[tuple[str, float, float]]] = {
    "Camping": [("Tents", 150, 600), ("Sleeping Bags", 80, 350), ("Stoves", 40, 180), ("Lanterns", 20, 80)],
    "Hiking": [("Backpacks", 60, 300), ("Boots", 90, 250), ("Trekking Poles", 30, 150), ("Hydration", 15, 60)],
    "Climbing": [("Harnesses", 50, 150), ("Ropes", 120, 350), ("Carabiners", 8, 30), ("Climbing Shoes", 80, 200)],
    "Water Sports": [("Kayaks", 400, 1500), ("Paddles", 50, 250), ("Life Jackets", 40, 150), ("Wetsuits", 100, 400)],
    "Apparel": [("Jackets", 80, 400), ("Base Layers", 30, 120), ("Hats", 15, 50), ("Gloves", 20, 90)],
}

SUPPLIERS = [
    (1, "Summit Gear Ltd", "Canada", 21),
    (2, "TrailCraft Inc", "USA", 10),
    (3, "BlueWave Marine", "USA", 14),
    (4, "Alpine Textiles", "Italy", 35),
    (5, "Northern Outfitters", "USA", 12),
    (6, "Pacific Paddle Co", "USA", 9),
    (7, "Granite Holds", "Germany", 28),
    (8, "EverDry Apparel", "Vietnam", 45),
]
# Which suppliers make each subcategory.
SUBCATEGORY_SUPPLIER = {
    "Tents": 2, "Sleeping Bags": 5, "Stoves": 2, "Lanterns": 5,
    "Backpacks": 2, "Boots": 5, "Trekking Poles": 2, "Hydration": 5,
    "Harnesses": 1, "Ropes": 1, "Carabiners": 7, "Climbing Shoes": 1,
    "Kayaks": 3, "Paddles": 6, "Life Jackets": 3, "Wetsuits": 6,
    "Jackets": 8, "Base Layers": 4, "Hats": 4, "Gloves": 8,
}
NAME_WORDS = ["Ridge", "Summit", "Canyon", "Trail", "Glacier", "Cedar"]

STOCKOUT_START, STOCKOUT_END = pd.Timestamp("2025-07-01"), pd.Timestamp("2025-09-30")
SIZING_CHANGE = pd.Timestamp("2025-03-01")

TABLE_DOCS: dict[str, tuple[str, dict[str, str]]] = {
    "customers": (
        "One row per customer.",
        {
            "customer_id": "Primary key.",
            "customer_name": "Display name.",
            "segment": "Consumer, Small Business or Enterprise.",
            "region": "US sales region: Northeast, Southeast, Midwest, Southwest or West.",
            "state": "Two-letter US state code.",
            "signup_date": "Date the customer created an account.",
            "acquisition_channel": "Marketing channel that brought the customer in.",
        },
    ),
    "suppliers": (
        "One row per supplier.",
        {
            "supplier_id": "Primary key.",
            "supplier_name": "Supplier company name.",
            "country": "Supplier country.",
            "lead_time_days": "Typical days from purchase order to delivery.",
        },
    ),
    "products": (
        "Product catalog. One row per product.",
        {
            "product_id": "Primary key.",
            "product_name": "Product name.",
            "category": "Camping, Hiking, Climbing, Water Sports or Apparel.",
            "subcategory": "Finer product group, e.g. Tents or Jackets.",
            "supplier_id": "Foreign key to suppliers.supplier_id.",
            "unit_cost": "Cost to Acme per unit in USD.",
            "list_price": "Standard selling price per unit in USD.",
        },
    ),
    "orders": (
        "One row per order (order header). Use status = 'completed' for sales figures.",
        {
            "order_id": "Primary key.",
            "customer_id": "Foreign key to customers.customer_id.",
            "order_date": "Date the order was placed.",
            "channel": "Web, Mobile or Retail Partner.",
            "promo_code": "Promotion used (SUMMER20 or HOLIDAY15), NULL if none.",
            "shipping_cost": "Shipping cost charged to Acme in USD.",
            "status": "completed or cancelled.",
        },
    ),
    "order_items": (
        "Order lines. One row per product in an order. revenue is net of discounts.",
        {
            "order_item_id": "Primary key.",
            "order_id": "Foreign key to orders.order_id.",
            "product_id": "Foreign key to products.product_id.",
            "quantity": "Units ordered.",
            "unit_price": "List price per unit at order time in USD.",
            "discount_pct": "Discount applied, from 0 to 1.",
            "revenue": "quantity * unit_price * (1 - discount_pct), in USD.",
        },
    ),
    "returns": (
        "Returned order lines. Revenue in order_items is not reduced; subtract refund_amount for net revenue.",
        {
            "return_id": "Primary key.",
            "order_item_id": "Foreign key to order_items.order_item_id.",
            "return_date": "Date the return was received.",
            "reason": "Size issue, Defective, Changed mind or Arrived late.",
            "refund_amount": "Amount refunded in USD.",
        },
    ),
    "marketing_spend": (
        "Monthly marketing spend by channel.",
        {
            "month": "First day of the month.",
            "channel": "Paid Search, Social, Email or Affiliates.",
            "spend": "Spend in USD.",
        },
    ),
}


# --------------------------------------------------------------------------------------
# Data generation
# --------------------------------------------------------------------------------------


def _products(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    pid = 1
    for category, subs in SUBCATEGORIES.items():
        for sub, low, high in subs:
            singular = sub[:-1] if sub.endswith("s") and not sub.endswith("ss") else sub
            for i in range(6):
                price = round(float(rng.uniform(low, high)), 2)
                rows.append(
                    {
                        "product_id": pid,
                        "product_name": f"{NAME_WORDS[i]} {singular} {100 + pid}",
                        "category": category,
                        "subcategory": sub,
                        "supplier_id": SUBCATEGORY_SUPPLIER[sub],
                        "unit_cost": round(price * float(rng.uniform(0.45, 0.65)), 2),
                        "list_price": price,
                    }
                )
                pid += 1
    return pd.DataFrame(rows)


def _category_seasonality(month: np.ndarray) -> np.ndarray:
    """Multiplier per (month, category). month is 1..12; returns shape (len(month), 5)."""
    m = np.asarray(month)
    summer = np.isin(m, [6, 7, 8]).astype(float)
    shoulder = np.isin(m, [5, 9]).astype(float)
    winter = np.isin(m, [12, 1, 2]).astype(float)
    q4 = np.isin(m, [10, 11, 12]).astype(float)
    camping = 1 + 0.5 * summer + 0.2 * shoulder - 0.3 * winter
    hiking = 1 + 0.2 * summer + 0.3 * shoulder - 0.2 * winter
    climbing = np.ones_like(camping)
    water = 1 + 1.2 * summer + 0.4 * shoulder - 0.6 * winter
    apparel = 1 + 0.8 * q4 - 0.2 * summer
    return np.stack([camping, hiking, climbing, water, apparel], axis=1)


def generate_data(cfg: WarehouseConfig) -> dict[str, pd.DataFrame]:
    """Generate all warehouse tables as DataFrames (deterministic for a given seed)."""
    rng = np.random.default_rng(cfg.seed)
    start, end = pd.Timestamp(cfg.start_date), pd.Timestamp(cfg.end_date)
    days = pd.date_range(start, end, freq="D")
    n_days = len(days)

    suppliers = pd.DataFrame(SUPPLIERS, columns=["supplier_id", "supplier_name", "country", "lead_time_days"])
    products = _products(rng)

    # Customers ------------------------------------------------------------------------
    n_cust = cfg.n_customers
    region_names = list(REGIONS)
    cust_region_idx = rng.choice(len(region_names), size=n_cust, p=REGION_WEIGHTS)
    customers = pd.DataFrame(
        {
            "customer_id": np.arange(1, n_cust + 1),
            "customer_name": [f"Customer {i:05d}" for i in range(1, n_cust + 1)],
            "segment": rng.choice(["Consumer", "Small Business", "Enterprise"], size=n_cust, p=[0.72, 0.22, 0.06]),
            "region": [region_names[i] for i in cust_region_idx],
            "acquisition_channel": rng.choice(
                ["Organic Search", "Paid Search", "Social", "Referral", "Email"],
                size=n_cust,
                p=[0.30, 0.25, 0.20, 0.15, 0.10],
            ),
        }
    )
    customers["state"] = [rng.choice(REGIONS[r]) for r in customers["region"]]

    # Orders ---------------------------------------------------------------------------
    t = np.arange(n_days) / 365.0
    month = days.month.to_numpy()
    growth = 1 + 0.15 * t
    weekly = np.where(days.day_of_week.to_numpy() >= 5, 1.2, 0.93)
    seasonal = 1 + 0.25 * np.isin(month, [6, 7, 8]) + 0.45 * np.isin(month, [11, 12]) - 0.15 * np.isin(month, [1, 2])
    summer_promo = (days >= pd.Timestamp("2025-06-01")) & (days <= pd.Timestamp("2025-08-31"))
    lam = cfg.daily_orders_base * growth * weekly * seasonal * np.where(summer_promo, 1.12, 1.0)
    counts = rng.poisson(lam)
    order_dates = np.repeat(days.to_numpy(), counts)
    n_orders = len(order_dates)
    od = pd.DatetimeIndex(order_dates)

    # Enterprise and small-business customers order more often than consumers.
    seg_weight = customers["segment"].map({"Consumer": 1.0, "Small Business": 2.5, "Enterprise": 4.0}).to_numpy()
    cust_idx = rng.choice(n_cust, size=n_orders, p=seg_weight / seg_weight.sum())

    frac = (od - start).days.to_numpy() / max(n_days - 1, 1)
    mobile_share = 0.25 + 0.20 * frac
    u = rng.random(n_orders)
    channel = np.where(u < 0.15, "Retail Partner", np.where(u < 0.15 + mobile_share, "Mobile", "Web"))

    promo = np.full(n_orders, None, dtype=object)
    in_summer_promo = (od >= pd.Timestamp("2025-06-01")) & (od <= pd.Timestamp("2025-08-31"))
    in_holiday = np.isin(od.month, [11, 12])
    promo[in_summer_promo & (rng.random(n_orders) < 0.30)] = "SUMMER20"
    promo[in_holiday & (rng.random(n_orders) < 0.25)] = "HOLIDAY15"

    orders = pd.DataFrame(
        {
            "order_id": np.arange(1, n_orders + 1),
            "customer_id": customers["customer_id"].to_numpy()[cust_idx],
            "order_date": od.date,
            "channel": channel,
            "promo_code": promo,
            "shipping_cost": np.round(rng.gamma(2.0, 4.5, n_orders), 2),
            "status": np.where(rng.random(n_orders) < 0.02, "cancelled", "completed"),
        }
    )

    # Order items ----------------------------------------------------------------------
    seg = customers["segment"].to_numpy()[cust_idx]
    n_items = np.where(seg == "Enterprise", 2 + rng.poisson(1.5, n_orders), 1 + rng.poisson(0.8, n_orders))
    item_order = np.repeat(np.arange(n_orders), n_items)
    n_lines = len(item_order)
    line_region = cust_region_idx[cust_idx][item_order]
    line_month = od.month.to_numpy()[item_order]
    line_dates = od[item_order]

    probs = CATEGORY_BASE[None, :] * REGION_AFFINITY[line_region] * _category_seasonality(line_month)
    probs = probs / probs.sum(axis=1, keepdims=True)
    cum = probs.cumsum(axis=1)
    line_cat = (rng.random(n_lines)[:, None] > cum).sum(axis=1).clip(0, len(CATEGORIES) - 1)

    product_ids = np.empty(n_lines, dtype=np.int64)
    for ci, cat in enumerate(CATEGORIES):
        mask = line_cat == ci
        cat_products = products.loc[products["category"] == cat, "product_id"].to_numpy()
        popularity = 1.0 / np.arange(1, len(cat_products) + 1) ** 0.6
        product_ids[mask] = rng.choice(cat_products, size=mask.sum(), p=popularity / popularity.sum())

    # Planted event 1: Summit Gear Ltd stockout. Most of its order lines never happen.
    prod_idx = product_ids - 1
    supplier_of_line = products["supplier_id"].to_numpy()[prod_idx]
    in_stockout = (line_dates >= STOCKOUT_START) & (line_dates <= STOCKOUT_END)
    keep = ~((supplier_of_line == 1) & in_stockout & (rng.random(n_lines) < 0.85))

    line_seg = seg[item_order]
    quantity = np.where(
        line_seg == "Enterprise",
        rng.integers(2, 9, n_lines),
        np.where(line_seg == "Small Business", rng.integers(1, 6, n_lines), 1 + (rng.random(n_lines) < 0.12)),
    )
    unit_price = products["list_price"].to_numpy()[prod_idx]
    order_promo = promo[item_order]
    discount = np.where(
        order_promo == "SUMMER20",
        0.20,
        np.where(
            order_promo == "HOLIDAY15",
            0.15,
            np.where(line_seg == "Enterprise", 0.10, np.where(line_seg == "Small Business", 0.05, 0.0)),
        ),
    )
    items = pd.DataFrame(
        {
            "order_id": orders["order_id"].to_numpy()[item_order],
            "product_id": product_ids,
            "quantity": quantity.astype(int),
            "unit_price": unit_price,
            "discount_pct": discount,
        }
    )[keep].reset_index(drop=True)
    items.insert(0, "order_item_id", np.arange(1, len(items) + 1))
    items["revenue"] = (items["quantity"] * items["unit_price"] * (1 - items["discount_pct"])).round(2)

    # Drop orders that lost all their lines in the stockout.
    orders = orders[orders["order_id"].isin(items["order_id"])].reset_index(drop=True)

    # Returns (planted event 2: EverDry jackets after the sizing change) ------------------
    merged = items.merge(products[["product_id", "subcategory", "supplier_id"]], on="product_id").merge(
        orders[["order_id", "order_date", "status"]], on="order_id"
    )
    merged = merged[merged["status"] == "completed"]
    m_dates = pd.to_datetime(merged["order_date"])
    jacket_issue = (merged["subcategory"] == "Jackets") & (merged["supplier_id"] == 8) & (m_dates >= SIZING_CHANGE)
    p_return = np.where(jacket_issue, 0.22, np.where(merged["subcategory"].isin(["Boots", "Climbing Shoes"]), 0.07, 0.04))
    returned = rng.random(len(merged)) < p_return
    ret = merged[returned]
    reasons_normal = rng.choice(
        ["Size issue", "Defective", "Changed mind", "Arrived late"], size=len(ret), p=[0.25, 0.25, 0.35, 0.15]
    )
    reasons_jacket = rng.choice(["Size issue", "Defective", "Changed mind"], size=len(ret), p=[0.75, 0.10, 0.15])
    returns = pd.DataFrame(
        {
            "order_item_id": ret["order_item_id"].to_numpy(),
            "return_date": (pd.to_datetime(ret["order_date"]) + pd.to_timedelta(rng.integers(3, 30, len(ret)), unit="D")).dt.date,
            "reason": np.where(jacket_issue[returned].to_numpy(), reasons_jacket, reasons_normal),
            "refund_amount": ret["revenue"].to_numpy(),
        }
    )
    returns.insert(0, "return_id", np.arange(1, len(returns) + 1))

    # Customers sign up before their first order -------------------------------------------
    first_order = pd.to_datetime(orders.groupby("customer_id")["order_date"].min())
    signup = pd.to_datetime(customers["customer_id"].map(first_order))
    lead = pd.to_timedelta(rng.integers(0, 120, n_cust), unit="D")
    fallback = start + pd.to_timedelta(rng.integers(0, n_days, n_cust), unit="D")
    customers["signup_date"] = (signup - lead).fillna(pd.Series(fallback)).dt.date
    customers = customers[
        ["customer_id", "customer_name", "segment", "region", "state", "signup_date", "acquisition_channel"]
    ]

    # Marketing spend ------------------------------------------------------------------
    months = pd.date_range(start, end, freq="MS")
    spend_rows = []
    base_spend = {"Paid Search": 42000, "Social": 28000, "Email": 6000, "Affiliates": 12000}
    for i, mth in enumerate(months):
        season = 1.3 if mth.month in (6, 7, 11, 12) else 1.0
        for ch, base in base_spend.items():
            spend_rows.append(
                {"month": mth.date(), "channel": ch, "spend": round(base * season * (1 + 0.01 * i) * rng.uniform(0.9, 1.1), 2)}
            )
    marketing = pd.DataFrame(spend_rows)

    return {
        "customers": customers,
        "suppliers": suppliers,
        "products": products,
        "orders": orders,
        "order_items": items,
        "returns": returns,
        "marketing_spend": marketing,
    }


def _sql_quote(text: str) -> str:
    return text.replace("'", "''")


def build_warehouse(path: str | Path, cfg: WarehouseConfig) -> dict[str, int]:
    """Generate the data and write it to a DuckDB file with table and column comments."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    tables = generate_data(cfg)
    con = duckdb.connect(str(path))
    try:
        for name, df in tables.items():
            con.register("tmp_df", df)
            con.execute(f"CREATE TABLE {name} AS SELECT * FROM tmp_df")
            con.unregister("tmp_df")
            desc, cols = TABLE_DOCS[name]
            con.execute(f"COMMENT ON TABLE {name} IS '{_sql_quote(desc)}'")
            for col, text in cols.items():
                con.execute(f"COMMENT ON COLUMN {name}.{col} IS '{_sql_quote(text)}'")
        for table, date_col in (("orders", "order_date"), ("returns", "return_date"), ("customers", "signup_date"), ("marketing_spend", "month")):
            con.execute(f"ALTER TABLE {table} ALTER {date_col} TYPE DATE")
        return {name: len(df) for name, df in tables.items()}
    finally:
        con.close()


# --------------------------------------------------------------------------------------
# Safe query access
# --------------------------------------------------------------------------------------


class UnsafeSQLError(ValueError):
    """Raised when a query is not a single read-only SELECT."""


class QueryError(RuntimeError):
    """Raised when DuckDB fails to run a query."""


FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|create|alter|attach|detach|copy|pragma|install|load|export|import|"
    r"call|set|reset|vacuum|checkpoint|truncate|grant|revoke|use)\b",
    re.IGNORECASE,
)
FILE_FUNCTIONS = re.compile(
    r"\b(read_\w+|glob|sniff_csv|parquet_\w+|duckdb_secrets|getenv)\s*\(", re.IGNORECASE
)


def _strip_comments_and_strings(sql: str) -> str:
    sql = re.sub(r"--[^\n]*", " ", sql)
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)
    return re.sub(r"'(?:[^']|'')*'", "''", sql)


def validate_sql(sql: str) -> str:
    """Return the cleaned SQL if it is one read-only SELECT/WITH statement, else raise."""
    cleaned = sql.strip().rstrip(";").strip()
    if not cleaned:
        raise UnsafeSQLError("Empty query.")
    code = _strip_comments_and_strings(cleaned)
    if ";" in code:
        raise UnsafeSQLError("Only one statement is allowed.")
    if not re.match(r"^\s*(select|with|from)\b", code, re.IGNORECASE):
        raise UnsafeSQLError("Only SELECT queries are allowed.")
    bad = FORBIDDEN.search(code)
    if bad:
        raise UnsafeSQLError(f"Keyword '{bad.group(1).upper()}' is not allowed in read-only queries.")
    if FILE_FUNCTIONS.search(code):
        raise UnsafeSQLError("File and system functions are not allowed.")
    return cleaned


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return None if np.isnan(value) else value
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if np.isnan(value) else float(value)
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


@dataclass
class Warehouse:
    """Read-only access to the DuckDB warehouse. File access from SQL is disabled."""

    path: str

    def __post_init__(self) -> None:
        if not Path(self.path).exists():
            raise FileNotFoundError(f"Warehouse not found at {self.path}. Run `make data` first.")
        self._con = duckdb.connect(self.path, read_only=True, config={"enable_external_access": False})
        self._row_counts: dict[str, int] | None = None

    def close(self) -> None:
        self._con.close()

    def row_counts(self) -> dict[str, int]:
        if self._row_counts is None:
            names = [r[0] for r in self._con.execute("SELECT table_name FROM duckdb_tables() ORDER BY 1").fetchall()]
            self._row_counts = {n: self._con.execute(f'SELECT count(*) FROM "{n}"').fetchone()[0] for n in names}
        return self._row_counts

    def list_tables(self) -> list[dict[str, Any]]:
        comments = dict(self._con.execute("SELECT table_name, comment FROM duckdb_tables()").fetchall())
        return [
            {"table": name, "rows": rows, "description": comments.get(name) or ""}
            for name, rows in self.row_counts().items()
        ]

    def describe_table(self, table: str) -> dict[str, Any]:
        if table not in self.row_counts():
            raise QueryError(f"Unknown table '{table}'. Available: {', '.join(self.row_counts())}")
        cols = self._con.execute(
            "SELECT column_name, data_type, comment FROM duckdb_columns() WHERE table_name = ? ORDER BY column_index",
            [table],
        ).fetchall()
        sample = self._con.execute(f'SELECT * FROM "{table}" LIMIT 3').fetchdf()
        return {
            "table": table,
            "rows": self.row_counts()[table],
            "columns": [{"name": c, "type": t, "description": d or ""} for c, t, d in cols],
            "sample_rows": [{k: _jsonable(v) for k, v in row.items()} for row in sample.to_dict("records")],
        }

    def schema_markdown(self) -> str:
        """Compact schema description for prompts."""
        lines = []
        for info in self.list_tables():
            detail = self.describe_table(info["table"])
            lines.append(f"### {info['table']} ({info['rows']:,} rows): {info['description']}")
            for col in detail["columns"]:
                lines.append(f"- {col['name']} ({col['type']}): {col['description']}")
        return "\n".join(lines)

    def referenced_tables(self, sql: str) -> list[str]:
        code = _strip_comments_and_strings(sql)
        return [t for t in self.row_counts() if re.search(rf'\b{re.escape(t)}\b', code, re.IGNORECASE)]

    def estimate_cost(self, sql: str) -> dict[str, Any]:
        """Rough cost: total rows in the tables a query touches. Simple and explainable."""
        validate_sql(sql)
        tables = self.referenced_tables(sql)
        counts = self.row_counts()
        return {"tables": tables, "estimated_rows_scanned": int(sum(counts[t] for t in tables))}

    def run_query(self, sql: str, max_rows: int = 2000) -> dict[str, Any]:
        cleaned = validate_sql(sql)
        try:
            cur = self._con.execute(cleaned)
            columns = [d[0] for d in cur.description]
            rows = cur.fetchmany(int(max_rows) + 1)
        except duckdb.Error as exc:
            raise QueryError(str(exc).split("\n")[0][:500]) from exc
        truncated = len(rows) > max_rows
        rows = rows[:max_rows]
        return {
            "columns": columns,
            "rows": [[_jsonable(v) for v in row] for row in rows],
            "row_count": len(rows),
            "truncated": truncated,
        }
