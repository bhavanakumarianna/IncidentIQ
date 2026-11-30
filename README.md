# IncidentIQ

An AI agent that diagnoses production incidents. Submit incident logs to a FastAPI endpoint. The agent uses **Claude tool calling** to analyze the logs, retrieves similar past incidents with **FAISS embeddings (RAG)**, and looks up a runbook. It returns the **root cause, evidence, and fix steps as JSON**.

---

## Architecture

```
                         POST /incidents/analyze  { logs, service?, description? }
                                         │
                                         ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ FastAPI app (app/main.py)                                                    │
│   validates the request (app/schemas.py) and hands it to the agent           │
└──────────────────────────────────────────────────────────────────────────────┘
                                         │
                                         ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ IncidentAgent (app/agent.py): the tool-calling loop                          │
│                                                                              │
│   1. send logs + 3 tool definitions ───────────────►  Claude API             │
│   2. Claude replies "call tool X with input Y"  ◄───  (claude-opus-5-5)      │
│   3. run the tool locally, send the result back ───►                         │
│   4. repeat until Claude returns the final JSON ◄───                         │
└──────────────────────────────────────────────────────────────────────────────┘
          │                         │                          │
          ▼                         ▼                          ▼
┌───────────────────┐   ┌──────────────────────────┐   ┌────────────────────┐
│ analyze_logs      │   │ search_similar_incidents │   │ suggest_runbook    │
│ regex parsing of  │   │ embed query → FAISS      │   │ looks up steps in  │
│ the submitted     │   │ nearest neighbours over  │   │ data/runbooks.json │
│ logs              │   │ data/incidents.json (20) │   │                    │
└───────────────────┘   └──────────────────────────┘   └────────────────────┘
                                         │
                                         ▼
                 { root_cause, evidence[], fix_steps[], similar_incidents[] }
```

**How the diagram works:**

1. **Startup.** The app loads the 20 past incidents from `data/incidents.json`. A local `sentence-transformers` model turns each one into an embedding vector, and the vectors go into an in-memory FAISS index. This happens once.
2. **Request.** A client POSTs logs to `/incidents/analyze`. Pydantic validates the body.
3. **Agent loop.** The agent sends the logs and the definitions of 3 tools to Claude. Claude decides which tools to call. The agent runs them **locally**, because Claude never executes code itself, and sends the results back. This repeats until Claude has enough evidence. A step limit (`MAX_AGENT_STEPS`) stops runaway loops.
4. **Tools.**
   - `analyze_logs` parses the submitted logs into structured facts: level counts, top grouped errors, known failure signals such as `out_of_memory` or `http_429`, the time range, and keyword hits.
   - `search_similar_incidents` embeds a query and finds the nearest past incidents in FAISS. This is the **retrieval** in RAG.
   - `suggest_runbook` returns the standard remediation steps for a category.
5. **Answer.** Claude writes the final answer. **Structured outputs** (`output_config.format` with a JSON schema) make the final answer always match the response schema. This is the **generation** in RAG: the answer is grounded in the retrieved incidents and the log analysis.

---

## Project structure

```
IncidentIQ/
├── app/
│   ├── main.py           # FastAPI app: GET /health, POST /incidents/analyze, startup wiring
│   ├── agent.py          # Claude tool-calling loop, system prompt, final JSON schema
│   ├── tools.py          # The 3 tools: definitions (what Claude sees) + implementations
│   ├── vector_store.py   # Embeddings + FAISS index for similar-incident search
│   ├── schemas.py        # Pydantic request/response models
│   └── config.py         # Settings read from environment / .env
├── data/
│   ├── incidents.json    # 20 sample past incidents (10 categories × 2)
│   └── runbooks.json     # One runbook per category
├── examples/
│   └── sample_request.json
├── tests/                # Offline tests: fake Claude + fake embedder, real FAISS
├── Dockerfile
├── requirements.txt      # Runtime dependencies (pinned)
├── requirements-dev.txt  # + pytest, httpx
└── .env.example          # Template for your API key (copy to .env)
```

---

## Setup

**Prerequisites:** Python 3.12, an [Anthropic API key](https://console.anthropic.com/), and Docker (optional).

```bash
git clone <your-repo-url> IncidentIQ
cd IncidentIQ

# 1. Create a virtual environment and install dependencies
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt

# 2. Add your API key (never commit .env, it's in .gitignore)
cp .env.example .env
# then edit .env and set ANTHROPIC_API_KEY=...

# 3. Start the server
uvicorn app.main:app --reload
```

On the first start, the embedding model (`all-MiniLM-L6-v2`, ~90 MB) is downloaded and cached. The server is ready when the log shows `Indexed 20 past incidents in FAISS`.

Interactive API docs: http://localhost:8000/docs

### Configuration

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `ANTHROPIC_API_KEY` | yes | — | Your Claude API key |
| `CLAUDE_MODEL` | no | `claude-opus-5-5` | Model used by the agent |
| `EMBEDDING_MODEL` | no | `all-MiniLM-L6-v2` | sentence-transformers model for FAISS |
| `MAX_AGENT_STEPS` | no | `8` | Max Claude round-trips per analysis |

---

## Run with Docker

```bash
docker build -t incidentiq .
docker run --env-file .env -p 8000:8000 incidentiq
```

The key is passed at runtime with `--env-file`. It is never copied into the image, because `.env` is listed in `.dockerignore`. The embedding model is downloaded at build time, so the container starts without fetching it.

---

## API

### `GET /health`

```bash
curl http://localhost:8000/health
```
```json
{"status": "ok", "incidents_indexed": 20}
```

### `POST /incidents/analyze`

| Field | Type | Required | Description |
|---|---|---|---|
| `logs` | string | yes | Raw log lines (1–100,000 chars) |
| `service` | string | no | Affected service name |
| `description` | string | no | Short human description of the problem |

```bash
curl -X POST http://localhost:8000/incidents/analyze \
  -H "Content-Type: application/json" \
  -d @examples/sample_request.json
```

The response looks like this. This is an illustrative example: the exact wording will vary from run to run.

```json
{
  "root_cause": "The HikariPool connection pool (30 connections) is exhausted: a slow unindexed query on transactions.merchant_id holds connections for ~28s, so new payment requests wait 30s for a connection and fail with 500.",
  "evidence": [
    "WARN HikariPool-1 - Pool stats (total=30, active=30, idle=0, waiting=142)",
    "WARN slow query 27811ms: SELECT * FROM transactions WHERE merchant_id = $1 ORDER BY created_at",
    "ERROR HikariPool-1 - Connection is not available, request timed out after 30000ms (2 occurrences)",
    "Matches past incidents INC-001 (pool exhausted by slow query) and INC-015 (missing index)"
  ],
  "fix_steps": [
    "Mitigate now: temporarily raise the pool size if the database has spare connections",
    "Run EXPLAIN ANALYZE on the transactions query and create an index on (merchant_id, created_at) CONCURRENTLY",
    "Confirm pool 'waiting' drops to 0 and /pay latency returns to normal",
    "Add alerts on pool waiting count and slow queries"
  ],
  "similar_incidents": ["INC-001", "INC-015"]
}
```

**Error responses**

| Status | When |
|---|---|
| `422` | Invalid request body (e.g. missing or empty `logs`) |
| `429` | Claude API rate limit reached |
| `502` | Agent couldn't finish (Claude declined, ran out of steps, bad output) or Claude API error |
| `503` | Claude API unreachable |

---

## Demo instructions

A 3-minute demo script:

1. **Start the app** with `uvicorn app.main:app` (or Docker) and open http://localhost:8000/docs.
2. **Show health.** Run `GET /health` and point out that 20 incidents are indexed in FAISS.
3. **Run the sample incident.** Run `POST /incidents/analyze` with the body from `examples/sample_request.json`.
4. **Show the agent working.** In the server terminal, show the log lines:
   ```
   Agent step 1: stop_reason=tool_use
   Tool call: analyze_logs {'keywords': [...]}
   Tool call: search_similar_incidents {'query': '...', 'top_k': 3}
   Agent step 2: stop_reason=tool_use
   Tool call: suggest_runbook {'category': 'db_connection_pool_exhaustion'}
   Agent step 3: stop_reason=end_turn
   ```
   Explain that Claude chose these tools itself, and that the app ran them locally.
5. **Show the result.** Point out that the root cause cites real log lines as evidence, and that `similar_incidents` lists past incidents found through RAG.
6. **Try your own logs.** For example, an out-of-memory crash:
   ```bash
   curl -X POST http://localhost:8000/incidents/analyze \
     -H "Content-Type: application/json" \
     -d '{"service": "thumbnailer", "logs": "Last State: Terminated Reason: OOMKilled Exit Code: 137\nWARN heap usage 3.8GiB of 4GiB limit\nWARN cache size=184223 entries"}'
   ```

---

## Tests

```bash
pytest
```

The tests run **offline and free**. They replace the Claude API with a scripted fake client and the embedding model with a small word-hashing embedder. The FAISS index, tools, agent loop, and FastAPI app all run for real. The tests cover:

- **Dataset:** 20 unique incidents, and every category has a runbook.
- **FAISS search:** the closest incident is ranked first, and `top_k` is clamped.
- **`analyze_logs`:** level counts, error grouping, signal detection, keyword search, and time range.
- **`suggest_runbook`:** known and unknown categories.
- **Agent loop:** parallel tool calls, tool errors reported back to Claude, the step limit, refusal and truncation handling, and invalid JSON.
- **API:** `/health`, a successful analysis, 422 validation, and 502 on agent failure.

---

## Design notes

- **Manual agent loop.** The loop in `agent.py` is written out by hand (about 30 lines) rather than hidden behind a helper, so you can see each step of tool calling.
- **Strict tools.** Each tool sets `"strict": true`, so Claude's tool inputs always match the schema. `suggest_runbook`'s `category` is an enum built from `runbooks.json`.
- **Logs stay server-side.** `analyze_logs` reads the logs from the current request, and Claude only passes keywords. This avoids Claude copying large logs back into a tool call.
- **Refusal fallback.** Requests enable the API's server-side fallback (`fallbacks="default"`). If Claude's safety classifier declines a request, the API retries it on a fallback model automatically.
- **Secrets.** The API key is read only from the environment (`.env` locally, `--env-file` for Docker). It is never hardcoded or baked into the image.
