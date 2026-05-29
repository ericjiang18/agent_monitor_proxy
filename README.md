# agent_monitor_proxy

A tiny, self-contained **OpenAI-compatible proxy with a live browser dashboard** for
profiling LLM / agent traffic — no LiteLLM, no SDK instrumentation, no external service.

Every LLM call routes through the proxy (`proxy_server.py`), which logs each call
(model, tokens, cost, latency, full prompt / tool calls / response) and serves its own
dashboard at `http://localhost:4000/`. Because it sits at the network layer, **any app
that can set an OpenAI `base_url` gets profiled with zero code changes**.

## What the dashboard shows

Open `http://localhost:4000/` after starting the proxy:

- **Summary cards**: queries (traces), LLM calls, total tokens, total cost, avg latency.
- **Grouped by query**: each query is one collapsible trace card with badges
  (calls / tokens / cost / latency).
- **Per-round drill-down**: expand a trace to see every LLM round, tagged `tool_calls`
  or `stop`.
- **Click any round**: a drawer shows the full prompt sent to the model (each message by
  role: `system` / `user` / `assistant` with `⚙ tool_calls` / `tool result`), the tools
  available, and the model response.

Grouping uses an `x-trace-id` request header. Send one per logical query and all of that
query's LLM calls are grouped together (see the example client).

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# edit .env and add your OPENAI_API_KEY
```

## Run the proxy

```bash
set -a && . .env && set +a       # load OPENAI_API_KEY into the environment
python proxy_server.py           # listens on :4000
```

Open the dashboard at `http://localhost:4000/`. Stop with `pkill -f proxy_server.py`.

## Send traffic through it

Any OpenAI-compatible client works — just point `base_url` at the proxy:

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:4000/v1", api_key="anything")
client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "hi"}],
    extra_headers={"x-trace-id": "my-query-1", "x-trace-name": "demo"},  # optional grouping
)
```

Or with curl:

```bash
curl http://localhost:4000/v1/chat/completions \
  -H "Authorization: Bearer anything" -H "Content-Type: application/json" \
  -d '{"model":"gpt-4o-mini","messages":[{"role":"user","content":"hi"}]}'
```

### Bundled example client

`example_agent.py` is a minimal tool-calling loop built on **only the openai SDK**. It
generates realistic multi-round traffic (calculator / web-search / weather tools) so the
dashboard isn't empty:

```bash
# with the proxy running:
python example_agent.py                    # 3 demo queries
python example_agent.py "your question"    # single ad-hoc query
```

## Layout

```
proxy_server.py     # OpenAI-compatible proxy + live dashboard (FastAPI)
example_agent.py    # optional demo client (openai SDK only)
requirements.txt
.env.example
```

## Notes

- Cost is estimated from a small per-model price table in `proxy_server.py` (`PRICING`);
  extend it for other models.
- Streaming requests are passed through; usage/cost logging is best-effort for streams.
- `calls.jsonl` (the log) and `.env` are gitignored — no run data or secrets are committed.
