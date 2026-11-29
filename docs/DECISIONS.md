# Design decisions

Each entry gives the choice, the alternatives considered and why this one won.

## 1. An explicit LangGraph state graph, not a free-form ReAct loop

- **Chosen:** named nodes (plan, write_sql, approve, run_sql, analyze, critic, report) with conditional edges.
- **Alternatives:** a single ReAct agent with tools (`create_react_agent`), or a multi-agent swarm.
- **Why:** analytics needs predictable control: a cap on retries, a mandatory review step and a pause point for approval. Explicit nodes make each of those a few lines of routing, easy to test and easy to trace. A ReAct loop decides its own path, which is harder to bound and to evaluate.

## 2. Data access only through an MCP server

- **Chosen:** the agent calls `list_tables`, `describe_table`, `run_query` and `estimate_cost` over MCP (stdio).
- **Alternatives:** give the agent a database connection directly; LangChain's SQL toolkit.
- **Why:** MCP separates "what the agent may do" from the agent itself. The same server works from Claude Desktop or an IDE, safety rules live in one place, and swapping DuckDB for a cloud warehouse doesn't touch the agent.

## 3. Defence in depth for SQL

- **Chosen:** a read-only DuckDB connection with external file access disabled, plus a validator that allows exactly one SELECT/WITH statement and blocks write keywords and file functions, plus a row cap.
- **Alternatives:** trust the prompt; validator only; database permissions only.
- **Why:** any single layer can fail. The read-only connection is the real guarantee, and the validator gives the model a clear, fixable error message.

## 4. Structured outputs at every step

- **Chosen:** each LLM call returns a Pydantic model (`Plan`, `SQLDraft`, `AnalysisCode`, `CriticVerdict`).
- **Alternatives:** free text parsed with regex.
- **Why:** validated fields make routing reliable (for example `needs_analysis`, `approved`) and let tests script exact responses.

## 5. Human approval based on estimated cost

- **Chosen:** `interrupt()` when a query touches tables with more rows in total than a configurable threshold.
- **Alternatives:** approve every query (too slow), never ask (risky on a real warehouse), or use the query planner's estimate.
- **Why:** it shows the human-in-the-loop pattern with a rule a manager can understand. The planner estimate is the natural production upgrade, noted in the README.

## 6. One critic revision at most

- **Chosen:** the critic can send work back once; after that, the report carries a visible reviewer note.
- **Alternatives:** no critic; unlimited revision loops.
- **Why:** reflection catches common mistakes (wrong period, cancelled orders included), but loops cost tokens and can oscillate. One revision plus transparency is a sensible default.

## 7. Process-level sandbox for model-written Python

- **Chosen:** AST allow-list, a separate interpreter in isolated mode, a temporary directory, a minimal environment and a timeout.
- **Alternatives:** `exec()` in-process (unsafe); Docker per run (heavy for a local demo); a hosted code sandbox.
- **Why:** it blocks the realistic risks for a local project while staying dependency-free. The README states that production needs an OS-level sandbox.

## 8. Synthetic data with planted events

- **Chosen:** a generated retail warehouse with three known business events.
- **Alternatives:** TPC-H (generic, no story); a Kaggle e-commerce dataset (download, license and very few repeat customers).
- **Why:** known events give demos a correct answer to find, and the generator makes the project run anywhere in about a second with no download.

## 9. Execution accuracy with lenient presentation matching

- **Chosen:** compare result tables, ignoring column names and order and allowing extra columns, with a 1% numeric tolerance.
- **Alternatives:** compare SQL strings (penalises correct queries written differently); LLM-as-judge (less reproducible).
- **Why:** it measures what the business cares about, the numbers, and it is deterministic. A bootstrap CI reminds readers that 40 questions is a small sample.

## 10. Provider-agnostic LLM layer

- **Chosen:** LangChain `init_chat_model` behind a small `LLMClient` interface, with a `ScriptedLLM` for tests.
- **Alternatives:** one vendor SDK directly.
- **Why:** you can compare models on the same eval by editing one config line, and the whole graph is testable offline.
