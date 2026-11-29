PYTHON ?= python3
RUN = $(if $(wildcard .venv/bin/python),.venv/bin/python,$(PYTHON))
export PYTHONPATH := src:$(PYTHONPATH)
export MPLBACKEND := Agg
WAREHOUSE = data/warehouse.duckdb

.PHONY: setup data app ask chat eval eval-oracle mcp test lint all clean

setup:
	$(PYTHON) -m venv .venv
	.venv/bin/python -m pip install --upgrade pip
	.venv/bin/python -m pip install -e '.[dev]'

$(WAREHOUSE):
	$(RUN) -m data_analyst_agent build-warehouse

data:
	$(RUN) -m data_analyst_agent build-warehouse

app: $(WAREHOUSE)
	$(RUN) -m streamlit run app/streamlit_app.py

ask: $(WAREHOUSE)
	$(RUN) -m data_analyst_agent ask "$(Q)"

chat: $(WAREHOUSE)
	$(RUN) -m data_analyst_agent chat

eval: $(WAREHOUSE)
	$(RUN) -m data_analyst_agent eval

eval-oracle: $(WAREHOUSE)
	$(RUN) -m data_analyst_agent eval --oracle

mcp: $(WAREHOUSE)
	$(RUN) -m data_analyst_agent.mcp_server

test:
	$(RUN) -m pytest

lint:
	$(RUN) -m ruff check src tests app

all: lint test eval-oracle

clean:
	rm -rf runs .pytest_cache .ruff_cache $(WAREHOUSE)
