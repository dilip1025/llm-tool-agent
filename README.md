# LLM Tool Agent

A customer-support agent that uses **LangChain tool calling** to work with a real (SQLite-backed) order system. It covers **5 tools across 3 workflows** (order tracking, refunds, escalation) and is served over **FastAPI**. Business rules are enforced in code, not in the prompt.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python) ![LangChain](https://img.shields.io/badge/LangChain-tool%20calling-1C3C3C) ![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white) ![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

Example session (model wording varies; the tool calls and amounts come from the system):

```text
you>   My earbuds from order A1001 arrived damaged
  [tool] check_refund_eligibility({'order_id': 'A1001', 'reason': 'damaged'}) -> ok in 0.4 ms
agent> Sorry about that! Order A1001 qualifies for a full refund of ₹2,499. Shall I process it?
you>   yes
  [tool] issue_refund({'order_id': 'A1001', 'amount_inr': 2499, 'reason': 'damaged'}) -> ok in 0.6 ms
agent> Done. Refund R-3F9A21C0 is issued and will reach your card in 5-7 business days.
```

## Architecture

```mermaid
flowchart LR
    U[Client] -->|POST /chat| API[FastAPI]
    API --> S[(Session store)]
    API --> R[AgentRunner]
    R -->|trimmed history + tool schemas| M[Chat model<br/>OpenAI / Anthropic / local]
    M -->|tool_calls| R
    R --> T{{Tools}}
    T --> DB[(Orders · Shipments · Refunds · Tickets)]
    R -->|JSON logs| L[log_report.sh]
```

### Tools and workflows

| Workflow | Tool | Guardrail in code |
|---|---|---|
| Tracking | `lookup_order` | Strips customer email (PII) before it reaches the model |
| Tracking | `track_shipment` | n/a |
| Refunds | `check_refund_eligibility` | 30-day window, delivered orders only, 10% restocking fee for change of mind |
| Refunds | `issue_refund` | Re-checks eligibility, caps the amount, blocks duplicates, sends refunds **> ₹10,000** to a human approval queue |
| Escalation | `create_support_ticket` | Priority enum validated by the tool schema |

### Reliability and cost controls

- **Step limit:** at most `max_steps` model calls per user turn, so a confused model cannot loop forever.
- **Tool errors become data:** schema-validation errors, unknown tools and downstream exceptions go back to the model as `{"error": ...}`, so it can recover or escalate. The API never returns a 500 for them.
- **Token-budgeted memory:** before each call the history is trimmed with `trim_messages` to `max_history_tokens`, always starting on a human turn so a tool result is never orphaned from its call. A test checks that a 25-turn session sends **under ¼ of the full history** on the last turn.
- **Output truncation:** tool results are capped at 2,000 characters before entering the context.
- **Per-session locking:** concurrent requests for one session are serialised, so history stays consistent.
- **Observability:** every tool call emits a JSON log line with latency and success. `scripts/log_report.sh` turns a log into per-tool call counts, error rates and avg/p95/max latency using `grep`, `sed`, `awk` and `sort`.

## Quick start

```bash
pip install -r requirements.txt
cp .env.example .env            # add OPENAI_API_KEY (or ANTHROPIC_API_KEY with LLM_PROVIDER=anthropic)

python -m agent.cli              # chat in the terminal
uvicorn agent.api:app --reload   # or run the API at http://localhost:8000/docs
```

Seed orders to try: `A1001` (delivered, refundable), `A1002` (in transit), `A1003` (outside the refund window), `A1004` (processing), `A1005` (₹74,999 laptop, so a refund needs approval).

```bash
curl -s localhost:8000/chat -H 'content-type: application/json' \
  -d '{"message": "Where is my order A1002?"}' | jq '{reply, tool_calls, steps, input_tokens}'
```

Works with any OpenAI-compatible server (Ollama, vLLM, LM Studio) via `OPENAI_BASE_URL`.

## API

| Method | Path | Description |
|---|---|---|
| `POST` | `/chat` | `{message, session_id?}` → reply, tool-call trace, steps, token usage, latency |
| `GET` | `/sessions/{id}` | Conversation history |
| `DELETE` | `/sessions/{id}` | Clear a session |
| `GET` | `/tools` | Tool names and descriptions |
| `GET` | `/tickets` | Escalation tickets created by the agent |
| `GET` | `/health` | Liveness |

## Testing without an API key

The test suite uses a `ScriptedChatModel` (a real LangChain `BaseChatModel` that replays scripted tool calls), so the agent loop, tools, memory trimming and API are tested deterministically and offline:

```bash
pip install -r requirements-dev.txt
ruff check . && pytest -q
```

## Project layout

```
agent/
  runner.py   agent loop: tool execution, step limit, error handling, usage accounting
  tools.py    5 LangChain tools + refund policy
  store.py    SQLite order/shipment/refund/ticket system with demo data
  memory.py   token-budget history trimming + thread-safe session store
  llm.py      provider factory (OpenAI / Anthropic / OpenAI-compatible)
  api.py      FastAPI app
  cli.py      terminal chat
scripts/log_report.sh   tool latency / error-rate report from logs
tests/                  offline tests with a scripted chat model
```

## License
MIT
