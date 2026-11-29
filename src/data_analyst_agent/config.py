"""Configuration loading: YAML file plus environment-variable overrides."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "config.yaml"


@dataclass
class LLMConfig:
    provider: str = "anthropic"
    model: str = "claude-sonnet-4-5"
    temperature: float | None = 0
    price_per_mtok_input: float | None = None
    price_per_mtok_output: float | None = None


@dataclass
class WarehouseConfig:
    path: str = "data/warehouse.duckdb"
    seed: int = 42
    n_customers: int = 8000
    daily_orders_base: float = 75
    start_date: str = "2024-01-01"
    end_date: str = "2025-12-31"


@dataclass
class AgentConfig:
    max_plan_steps: int = 3
    max_sql_attempts: int = 3
    max_revisions: int = 1
    max_result_rows: int = 2000
    approval_row_threshold: int = 1_500_000
    sandbox_timeout_s: int = 30


@dataclass
class Settings:
    llm: LLMConfig = field(default_factory=LLMConfig)
    warehouse: WarehouseConfig = field(default_factory=WarehouseConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    mcp_transport: str = "stdio"
    runs_dir: str = "runs"
    checkpoint_db: str = "runs/checkpoints.sqlite"
    reports_dir: str = "reports"

    def resolve(self, relative: str) -> Path:
        """Resolve a path from the config relative to the project root."""
        path = Path(relative)
        return path if path.is_absolute() else PROJECT_ROOT / path


def _section(raw: dict[str, Any], key: str) -> dict[str, Any]:
    value = raw.get(key) or {}
    if not isinstance(value, dict):
        raise ValueError(f"Config section '{key}' must be a mapping")
    return value


def load_settings(path: str | Path | None = None) -> Settings:
    """Load settings from YAML (default: configs/config.yaml) and apply env overrides."""
    try:
        from dotenv import load_dotenv

        load_dotenv(PROJECT_ROOT / ".env")
    except ImportError:  # python-dotenv is optional at runtime
        pass

    config_path = Path(path) if path else DEFAULT_CONFIG
    raw: dict[str, Any] = {}
    if config_path.exists():
        raw = yaml.safe_load(config_path.read_text()) or {}

    llm = LLMConfig(**_section(raw, "llm"))
    llm.provider = os.getenv("LLM_PROVIDER", llm.provider)
    llm.model = os.getenv("LLM_MODEL", llm.model)

    paths = _section(raw, "paths")
    return Settings(
        llm=llm,
        warehouse=WarehouseConfig(**_section(raw, "warehouse")),
        agent=AgentConfig(**_section(raw, "agent")),
        mcp_transport=_section(raw, "mcp").get("transport", "stdio"),
        runs_dir=paths.get("runs_dir", "runs"),
        checkpoint_db=paths.get("checkpoint_db", "runs/checkpoints.sqlite"),
        reports_dir=paths.get("reports_dir", "reports"),
    )
