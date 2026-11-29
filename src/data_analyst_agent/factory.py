"""Wire settings, LLM, warehouse client and checkpointer into an AnalystAgent."""

from __future__ import annotations

from .config import Settings
from .graph import AnalystAgent, sqlite_checkpointer
from .llm import LLMClient, build_llm
from .tools import LocalWarehouseClient, MCPWarehouseClient, WarehouseClient


def make_client(settings: Settings, transport: str | None = None) -> WarehouseClient:
    db_path = str(settings.resolve(settings.warehouse.path))
    if (transport or settings.mcp_transport) == "local":
        return LocalWarehouseClient(db_path)
    return MCPWarehouseClient(db_path)


def make_agent(
    settings: Settings,
    llm: LLMClient | None = None,
    client: WarehouseClient | None = None,
    persistent: bool = False,
) -> AnalystAgent:
    checkpointer = sqlite_checkpointer(settings.resolve(settings.checkpoint_db)) if persistent else None
    return AnalystAgent(
        llm=llm or build_llm(settings.llm),
        client=client or make_client(settings),
        settings=settings,
        checkpointer=checkpointer,
    )
