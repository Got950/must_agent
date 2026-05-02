# MUST Agent

**Version 2.0** — Multi-agent AI command center: six specialised agents, persistent vector memory, a **0–10,000** priority engine, self-critique with optional rewrite, full audit trail, RAG ingest, and a head-to-head benchmark — orchestrated by one router and visible end-to-end in the UI.

---

## Table of contents

1. [What this project is](#what-this-project-is)
2. [How it runs (two modes)](#how-it-runs-two-modes)
3. [Architecture](#architecture)
4. [Tech stack](#tech-stack)
5. [Repository layout](#repository-layout)
6. [Installation & launch](#installation--launch)
7. [Environment variables](#environment-variables)
8. [HTTP API reference](#http-api-reference)
9. [Orchestrator pipeline](#orchestrator-pipeline)
10. [Agents & routing](#agents--routing)
11. [Memory & RAG](#memory--rag)
12. [Priority scoring](#priority-scoring)
13. [Self-critique](#self-critique)
14. [Benchmark](#benchmark)
15. [Security model](#security-model)
16. [Frontend (SPA) behaviour](#frontend-spa-behaviour)
17. [Logging & debugging](#logging--debugging)
18. [Troubleshooting](#troubleshooting)
19. [Business context & positioning](#business-context--positioning)
20. [License](#license)

---

## What this project is

MUST Agent is an **opinionated multi-agent platform**, not a thin chat wrapper. For each task it:

1. **Routes** the prompt to one of four backend agents (keyword-first, deterministic).
2. **Scores** the task on four dimensions and produces a single **0–10,000** priority integer.
3. **Recalls** relevant items from **ChromaDB** (semantic memory).
4. **Executes** the chosen agent (LLM + tools where applicable).
5. **Critiques** the output; if quality is below threshold, **rewrites** (up to two attempts).
6. **Persists** task/result snippets to memory and appends an **SQLite** audit row.

The **frontend** is a single **`index.html`** (no build step). It can:

- Run **fully in the browser** (OpenAI key in UI; client-side routing/scoring/critique; live Binance REST for crypto).
- Or talk to **FastAPI** for the full server pipeline, `/api/metrics`, `/api/memory`, `/api/audit`, `/api/ingest`, and `/api/benchmark`.

OpenAPI/Swagger UI is **disabled** in production code (`docs_url=None`).

---

## How it runs (two modes)

### A. Full stack (recommended)

1. Start the backend (see [Installation & launch](#installation--launch)).
2. Open the URL the launcher prints (often `http://127.0.0.1:8000/`, or **8001+** if 8000 is busy).
3. The UI is served from **`GET /`** (same origin as the API — avoids `file://` and CORS pitfalls).
4. Paste **`OPENAI_API_KEY`** in the key modal if you use in-browser features; paste **`MUST_AGENT_API_KEY`** (must match **`.env`**) as **Backend API key** so `/api/*` calls authenticate.

### B. Frontend only (no Python)

1. Open **`index.html`** directly in a browser (`file://`).
2. Set **OpenAI API key** in the shield modal.
3. Optional: for backend calls from `file://`, the UI can **probe loopback ports 8000–8010** for a fresh `api_revision` (see [Frontend](#frontend-spa-behaviour)).

Server-side features (persistent Chroma/SQLite ingest, authenticated benchmark, server orchestrator) require mode **A**.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│  index.html (SPA)                                                │
│  · Quick actions · chat UI · pipeline trace · metrics/audit/bench │
│  · Optional: OpenAI + Binance (browser)                           │
└────────────────────────────┬────────────────────────────────────┘
                             │  same-origin: /api/* + X-MUST-Agent-Key
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│  FastAPI (backend/main.py)                                       │
│  · Serves SPA · CORS · rate limits · security headers            │
└────────────────────────────┬────────────────────────────────────┘
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│  Orchestrator (core/orchestrator.py)                             │
│  route → score → recall → execute → critique → remember → audit  │
└──────┬──────────────┬──────────────┬──────────────┬───────────────┘
       │              │              │              │
       ▼              ▼              ▼              ▼
  CodeAgent   ResearchAgent   BinanceAgent   RAGAgent
       │              │              │              │
       └──────────────┴──────────────┴──────────────┘
                             │
       ┌─────────────────────┴─────────────────────┐
       ▼                                           ▼
 PriorityScorer + SelfCritic              MemoryStore (Chroma)
       │                                           │
       └───────────────────┬───────────────────────┘
                           ▼
                    AuditLog (SQLite)
```

**Data store**

| Store | Path (default) | Role |
|--------|----------------|------|
| Vector memory (tasks/results) | `data/chroma_db/` collection `agent_memory` | Session + semantic recall |
| RAG documents | `data/chroma_db/` collection `rag_docs_minilm` | Ingested files / repo chunks (embeddings: `all-MiniLM-L6-v2`) |
| Audit | `data/audit.db` | Append-only task audit |

---

## Tech stack

| Layer | Technology |
|--------|------------|
| API | **FastAPI** 0.115, **Pydantic** v2, **Uvicorn** |
| LLM | **OpenAI** API (`gpt-4o-mini` in agents/scorer/critic/benchmark) |
| Vectors | **ChromaDB**; RAG collection uses **Sentence Transformers** [`all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (local embeddings) |
| Structured audit | **SQLite** |
| HTTP client | **httpx** (agents/tools) |
| Git ingest | **GitPython** (optional **GITHUB_TOKEN** for private/heavy use) |
| Frontend | Single **HTML/CSS/JS** file, no bundler |
| Launch | **bash** (`run.sh`), **PowerShell** (`run.ps1`), **cmd** (`Start-MustAgent.bat`, **`dev.cmd`**) |

---

## Repository layout

```
must_agent/
├── index.html                 # Entire SPA (chat, metrics, audit, benchmark, keys modal)
├── README.md                  # This file
├── .env.example               # Copy → .env; documents all config keys
├── .gitignore                 # Ignores .venv, .env, data stores, logs, __pycache__
├── Start-MustAgent.bat        # Windows: sets kill-port env + invokes run.ps1
├── dev.cmd                    # Windows: minimal launcher — .venv python + uvicorn (fixed port 8000)
├── run.ps1                    # Windows launcher (venv, deps, port selection, uvicorn)
├── run.sh                     # macOS/Linux launcher (venv, deps, port selection, uvicorn)
├── tools/
│   └── Open-BrowserWhenReady.ps1   # Waits for /health then opens default browser
├── backend/
│   ├── main.py                # FastAPI app, all routes, SPA file response
│   ├── requirements.txt
│   ├── core/
│   │   ├── orchestrator.py    # Master lifecycle + keyword routing
│   │   ├── memory.py          # MemoryStore + Chroma paths/collections
│   │   ├── audit_log.py       # SQLite audit
│   │   ├── priority_scorer.py # 0–10k scoring via LLM JSON
│   │   ├── self_critic.py     # Critique + rewrite loop
│   │   ├── openai_client.py   # Thin OpenAI chat wrapper
│   │   └── http_security.py   # CORS, API key, rate limit, security headers
│   ├── agents/
│   │   ├── code_agent.py
│   │   ├── research_agent.py
│   │   ├── binance_agent.py
│   │   └── rag_agent.py       # RAG + ingest (folder / GitHub)
│   ├── tools/
│   │   ├── file_tool.py
│   │   ├── github_tool.py
│   │   └── binance_tool.py
│   └── benchmark/
│       ├── runner.py          # MUST vs raw OpenAI + judge
│       └── test_cases.py      # Scenario definitions
└── data/                      # Created at runtime (gitignored except structure)
    ├── chroma_db/             # Chroma persistence
    └── audit.db               # SQLite audit DB
```

**Optional runtime logs** (gitignored): `data/must-debug.ndjson` when **`MUST_AGENT_DEBUG_LOG=1`** — see [Logging & debugging](#logging--debugging).

---

## Installation & launch

### Prerequisites

- **Python 3.10+** (3.11+ recommended) on PATH as `python` / `python3`.
- **OpenAI API key** for LLM features (server `.env` and/or UI).
- **Windows**: PowerShell; for port killing, permissions may affect `Get-NetTCPConnection`.

### One-command launch

**macOS / Linux**

```bash
chmod +x run.sh && ./run.sh
```

**Windows (recommended)**  
Double-click **`Start-MustAgent.bat`**. This sets **`MUST_AGENT_KILL_PORT_8000=1`** so a stale process on the preferred port (default **8000**) is stopped before bind.

**Windows (minimal — always uses project `.venv`)**  
Double-click **`dev.cmd`** or run `.\dev.cmd` from **`must_agent`**. Creates **`.venv`** / installs deps if needed, then runs **`python -m uvicorn`** via **`.venv\Scripts\python.exe`** (avoids **`ModuleNotFoundError: chromadb`** when a global **`uvicorn`** on PATH uses system Python).

**Windows (PowerShell)**

```powershell
cd path\to\must_agent
.\run.ps1
```

If **`run.ps1`** opens in Notepad, use the `.bat` file or:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run.ps1
```

### What the launchers do

1. Create **`.venv`** if missing; **`pip install -r backend/requirements.txt`**.
2. Copy **`.env.example` → `.env`** if missing.
3. If **`.env`** has no non-empty **`MUST_AGENT_API_KEY`**, generate one and append it — **you must paste the same value** in the UI (**shield → Backend API key**).
4. **Pick a free port** in **8000–8010** (or `MUST_AGENT_PORT` first, then scan):
   - **`run.ps1`**: `TcpListener` bind test on `MUST_BIND_HOST` (matches uvicorn).
   - **`run.sh`**: `socket.bind` on `MUST_BIND_HOST` for the same range.
5. Optionally **kill listeners** on the preferred port (**Windows batch** sets `MUST_AGENT_KILL_PORT_8000=1`).
6. Start **uvicorn** with **`--reload`** unless **`MUST_UVICORN_RELOAD=0`** (Windows).
7. Open the UI when **`/health`** returns OK (**`Open-BrowserWhenReady.ps1`** on Windows; **`curl` + `open`/`xdg-open`** on Unix).

**Important:** If the console says the server is on **8001** (or another port), use **that** URL. A bookmark to **8000** may hit a different/old process.

### Manual start (developers)

```bash
cd must_agent
python -m venv .venv
source .venv/bin/activate   # or .venv\Scripts\activate on Windows
pip install -r backend/requirements.txt
cp .env.example .env      # edit OPENAI_API_KEY and MUST_AGENT_API_KEY
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

Use **`python -m uvicorn`** after activating **`.venv`**, or call the venv interpreter explicitly, e.g. **`.venv\Scripts\python.exe -m uvicorn ...`** (Windows). Running bare **`uvicorn`** may pick **system Python**, which does not have **`chromadb`** and other deps installed.

---

## Environment variables

| Variable | Default / example | Purpose |
|----------|-------------------|---------|
| **`OPENAI_API_KEY`** | _(required for LLM)_ | Server-side OpenAI calls (agents, scorer, critic, benchmark). |
| **`MUST_AGENT_API_KEY`** | Generated by launcher if empty | Required for **all** authenticated `/api/*` routes. Header: **`X-MUST-Agent-Key`** or **`Authorization: Bearer`**. |
| **`MUST_CORS_ORIGINS`** | `http://127.0.0.1:8000` … `8010`, `localhost`, `:3000` | Comma-separated allowed browser origins. Not `*`. |
| **`MUST_BIND_HOST`** | `127.0.0.1` | Uvicorn listen address. Use **`0.0.0.0`** only on trusted LANs behind a firewall. |
| **`MUST_AGENT_PORT`** | `8000` | Preferred first port; launchers scan **8000–8010** if busy. |
| **`MUST_AGENT_DEBUG_LOG`** | `0` | If `1`/`true`/`yes`, append NDJSON breadcrumbs to **`data/must-debug.ndjson`** (`main.py` and orchestrator). |
| **`GITHUB_TOKEN`** | optional | Higher GitHub API rate limits / private repos for **`github_tool`** / RAG Git ingest. |
| **`LOG_LEVEL`** | `INFO` | Python logging level. |

**Launcher-only (Windows / optional)**

| Variable | Effect |
|----------|--------|
| **`MUST_AGENT_KILL_PORT_8000=1`** | Before bind, stop processes listening on **`MUST_AGENT_PORT`** (default 8000). Set by **`Start-MustAgent.bat`**. |
| **`MUST_UVICORN_RELOAD=0`** | Disable **`--reload`** on Windows **`run.ps1`**. |

---

## HTTP API reference

Unless noted, **`/api/*`** routes require a valid **`MUST_AGENT_API_KEY`**.

| Method | Path | Auth | Description |
|--------|------|------|----------------|
| **GET** | `/` | No | Serves **`index.html`** with **no-store** cache headers. |
| **GET** | `/health` | No | Liveness: `{"status":"ok"}`. |
| **GET** | `/api/meta` | No | `api_auth_configured`, **`api_revision`** (SPA checks revision ≥ minimum). |
| **POST** | `/api/task` | Yes | Run full orchestrator; body: `task`, optional `context`. |
| **GET** | `/api/memory` | Yes | Recent memories; query: `limit`, `agent`. |
| **POST** | `/api/memory/recall` | Yes | Semantic recall; body: `query`, `n`, optional `filter_type`. |
| **GET** | `/api/audit` | Yes | Audit rows; query: `limit`, `session`. |
| **GET** | `/api/metrics` | Yes | Session/orchestrator stats aggregates. |
| **POST** | `/api/benchmark` | Yes | Head-to-head benchmark; query: optional `limit`. **Stricter rate limit (6/min).** |
| **POST** | `/api/ingest` | Yes | RAG ingest: **`path`** (folder under project) **or** **`github_url`** (not both). Optional **`branch`**. |

**GitHub URL validation** (ingest): only **http/https**; rejects **`file:`**, **`javascript:`**, **`data:`**. Folder ingest must stay inside project root (no traversal).

---

## Orchestrator pipeline

For **`POST /api/task`**, **`Orchestrator.run`** executes:

1. **Normalize** task string; empty → trivial result.
2. **`_route`**: keyword order **binance → rag → code → research**; default **code**.
3. **`PriorityScorer.score`**: LLM returns JSON dimensions → **0–10,000** (fallback/heuristic if no client).
4. **`MemoryStore.recall`**: semantic top‑k; if query looks like memory intent and recall empty, **`recall_recent`** boost.
5. **`agent.execute`**: agent-specific LLM/tools; failures caught → error string in output.
6. **`SelfCritic.critique_and_fix`**: scores output; may rewrite up to **`MAX_REWRITES` (2)** if below threshold.
7. **`remember`**: stores task + truncated result with importance derived from score/critique.
8. **`AuditLog.log`**: SQLite row with scores, latency, rewrite flag.

Singleton **orchestrator** per process (shared memory/audit for that server instance).

---

## Agents & routing

Backend routing (**`orchestrator.py`**) uses keyword sets (case-insensitive substring):

| Agent | Keywords (representative) | Notes |
|--------|---------------------------|--------|
| **binance** | btc, eth, binance, trade, price, signal, rsi, crypto, usdt, market, bullish, bearish | Market/signal style tasks. |
| **rag** | remember, recall, memory, session, history, decisions, what did, earlier, previously, last task, … | Memory / recall phrasing. |
| **code** | code, function, class, python, javascript, typescript, write, implement, bug, fix, generate, refactor | Engineering default path. |
| **research** | research, search, compare, competitor, news, what is, explain, definition, trend | Analysis / explain. |

**Default route:** **`code`**.

The **SPA** uses a parallel keyword router for **in-browser** mode (not identical strings but same intent). **`RAGAgent`** also implements **ingest** and **Q&A** over **`rag_docs_minilm`** when routed as **`rag`** on the server.

---

## Memory & RAG

### Session memory (`MemoryStore`)

- Collection **`agent_memory`** under **`data/chroma_db/`**.
- Types include **`task`**, **`result`**, **`decision`**, **`preference`**, **`fact`** (validated set).
- **Recall** uses embedding similarity; optional **filter_type**.

### RAG (`RAGAgent`)

- Collection **`rag_docs_minilm`** (same Chroma path, separate from `agent_memory`). Embeddings: **[`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)** (local, deterministic; not the Chroma default embedder). **Re-ingest** after this change if you had data in the old `rag_docs` collection.
- **Ingest folder**: relative path under project root only; file extensions whitelist (e.g. `.py`, `.md`, `.ts`, …); skips `node_modules`, `.venv`, etc.; **max ~1 MB** per file; chunked with overlap.
- **Ingest GitHub**: clone via **GitPython** / HTTP; **`GITHUB_TOKEN`** optional.
- **Answer**: retrieval-only grounding — session memories plus verbatim retrieved chunks ranked by embedding similarity; **no LLM** is used for RAG answers (avoids generative “hallucination” on top of sources).

---

## Priority scoring

| Dimension | Weight | Sign |
|-----------|--------|------|
| impact | 0.40 | + |
| urgency | 0.25 | + |
| strategic_fit | 0.20 | + |
| effort | 0.15 | **−** (penalises cost) |

```
raw = impact×0.40 + urgency×0.25 + strategic_fit×0.20 − effort×0.15
final_score = int(round(clamp(raw, 0, 100) × 100))   # 0 … 10,000
```

Company priorities are embedded in the scorer system prompt. Malformed/empty LLM JSON → **neutral band** (~5000) so the pipeline keeps moving.

---

## Self-critique

- **`SelfCritic.REWRITE_THRESHOLD`**: **7.0 / 10** on **`overall`**.
- **`MAX_REWRITES`**: **2**.
- If OpenAI client unavailable → neutral pass-through with explanatory feedback (no crash).

---

## Benchmark

- **`POST /api/benchmark?limit=N`**: runs canned cases from **`test_cases.py`**.
- For each case: full **orchestrator** vs **raw** OpenAI (no orchestration), then **judge** model scores both **0–10**.
- Reports routing accuracy, averages, winner, per-case breakdown.
- **Rate limit**: **6 requests/minute** per IP for this path (stricter than default API).

---

## Security model

- **API key**: `secrets.compare_digest` for timing-safe compare; missing server key → **503** on `/api/*`.
- **CORS**: explicit allowlist; defaults cover **127.0.0.1** and **localhost** ports **8000–8010** and **3000**.
- **Rate limiting**: in-memory sliding window per IP — **120/min** default on `/api/*`, **6/min** on **`/api/benchmark`**; **OPTIONS** exempt.
- **Headers**: `X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `Permissions-Policy`; API responses get **`Cache-Control: no-store`**.
- **Ingest**: path traversal blocked; GitHub URLs scheme-restricted.

---

## Frontend (SPA) behaviour

- **`BACKEND_URL`**: If the page is served over **http(s)**, prefers **`location.origin`** when the saved override is the same host (avoids stale port in `localStorage`). If **`file://`**, probes **8000–8010** for **`/api/meta`** with valid **`api_revision`**.
- **`MIN_API_REVISION`** in **`index.html`** must stay aligned with **`API_META_REVISION`** in **`main.py`**. Older processes trigger **“restart server”** in the UI.
- **Backend online**: requires **`/health`**, **`/api/meta`** (auth configured + revision), **`/api/metrics`** with valid **`X-MUST-Agent-Key`**.
- **UX**: Amber **banner** + one-time **API keys** modal prompt when the server has a key configured but the browser has not stored **Backend API key**.
- **Binance (browser)**: public **Binance REST** for klines (RSI, momentum, volume spike) when using client-side crypto path.
- **XSS**: Server-controlled strings in **`innerHTML`** paths are escaped where needed (**`escapeHtml`**).

---

## Logging & debugging

| Mechanism | When | Output |
|-----------|------|--------|
| **`MUST_AGENT_DEBUG_LOG=1`** | Server | **`main.py`** and **`Orchestrator.run`** append NDJSON lines to **`data/must-debug.ndjson`** (no secrets; disable in production unless you need traces). |
| **`LOG_LEVEL`** | Always | Standard Python logging to stderr. |

Do **not** commit secrets. **`.gitignore`** excludes **`.env`**, vector/SQLite data under **`data/`**, and **`data/must-debug.ndjson`**.

---

## Troubleshooting

| Symptom | Likely cause | What to do |
|---------|----------------|------------|
| UI says **backend offline** but server runs | Wrong port / stale tab | Use URL from launcher; hard refresh; check **`/api/meta`** on that port. |
| **401/403** on API | Key mismatch | Paste **exact** **`MUST_AGENT_API_KEY`** from **`.env`** into **Backend API key**. |
| **“restart server”** / stale API | Old uvicorn process | Stop old window; use **`Start-MustAgent.bat`** or kill port **8000**; confirm **`api_revision`** in **`/api/meta`**. |
| **`file://` + wrong backend** | Saved port in storage | New tab or clear site data; or use **http://127.0.0.1:&lt;port&gt;/** from server. |
| Port bind errors | All **8000–8010** in use | Free a port or set **`MUST_AGENT_PORT`** to a free value (and ensure CORS includes that origin if non-loopback). |
| **`ModuleNotFoundError: chromadb`** (or other deps) | **`uvicorn`** used global Python | Activate **`.venv`** and run **`python -m uvicorn ...`**, use **`dev.cmd`** / **`run.ps1`**, or **`.venv\Scripts\python.exe -m uvicorn ...`**. |
| RAG ingest fails | Path outside repo or bad URL | Use relative folder under **`must_agent`**; valid **https** GitHub URL only. |

---

## Business context & positioning

The **10,000-point** score is intentional: sortable backlog, explicit trade-offs (**effort** subtracts), alignment to stated company priorities in the scorer prompt. **Self-critique** buys quality at the cost of latency. **Audit + memory** make behaviour inspectable.

**vs enterprise agent platforms:** MUST Agent optimises for **iteration speed**, **readable code**, and **local data** — not for multi-tenant SaaS compliance out of the box.

---

## Agent routing logic (quick reference)

| Agent | Trigger keywords (examples) |
|--------|------------------------------|
| **binance** | btc, eth, binance, trade, price, signal, rsi, crypto, usdt, market, … |
| **rag** | remember, recall, memory, session, history, what did, earlier, … |
| **code** | code, python, implement, bug, fix, refactor, … |
| **research** | research, compare, explain, definition, news, trend, … |

---

## Benchmark results (illustrative)

Ten cases, judge-scored 0–10. Re-run with **`POST /api/benchmark`** for live numbers.

| # | Task | MUST | Raw | Routed |
|---|------|-----:|----:|:------:|
| 1 | BTCUSDT signal | 9.0 | 7.0 | binance |
| 2 | Python RSI | 9.5 | 9.0 | code |
| 3 | Score 3 tasks | 9.0 | 7.5 | code |
| 4 | Session decisions | 8.5 | 5.0 | rag |
| 5 | Kore.ai vs custom | 9.0 | 8.0 | research |
| 6 | Code review | 9.5 | 9.0 | code |
| 7 | Startup priority task | 9.0 | 7.5 | research |
| 8 | FDE explainer | 9.0 | 9.0 | research |
| 9 | Rate-limited HTTP client | 9.5 | 8.5 | code |
| 10 | Multi-agent news | 9.0 | 8.0 | research |

Representative aggregate: **~9.1** vs **~7.85** with routing accuracy tracked in the JSON report.

## License

MIT.
