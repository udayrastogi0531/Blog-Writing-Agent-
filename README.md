# Blog Writing Agent

An autonomous multi-agent technical blog generator powered by **LangGraph**, **Groq (`ChatGroq`)**, **Tavily (`TavilyClient`)**, **Cloudflare Workers AI (`@cf/black-forest-labs/flux-1-schnell`)**, and a **Streamlit** interactive frontend.

---

## Overview

The Blog Writing Agent takes a topic and an as-of date, automatically determines whether external web research is required, plans a structured multi-section outline, fans out section drafting across parallel worker nodes, and merges the output with AI-generated technical diagrams saved as validated PNG files.

## Features

- **Adaptive Routing (`closed_book`, `hybrid`, `open_book`):** Automatically classifies evergreen topics, hybrid tutorials, and recency-sensitive news roundups.
- **Live Web Research via Tavily:** Executes scoped web queries with `TavilyClient`, deduplicates sources, parses ISO and RFC 2822 publication dates, and enforces a 7-day recency window in `open_book` mode.
- **Groq LLM Execution & Structured Fallbacks:** Uses `ChatGroq` across routing, research synthesis, planning, drafting, and image placement with a 3-tier structured-output fallback (`function_calling` ↔ `json_mode` → raw JSON extraction), token-bucket pacing, and `Retry-After` backoff.
- **AI Diagram Generation via Cloudflare FLUX Schnell:** Plans up to 3 high-signal technical diagrams, calls `@cf/black-forest-labs/flux-1-schnell`, validates and converts image payloads to PNG via Pillow, and falls back gracefully in Markdown if image generation fails.
- **Premium Streamlit Experience:** Animated dark-gradient landing page, responsive feature cards, a dedicated writing studio, and one-click navigation back to the landing page.
- **Streamlit Workspace:** Interactive tabs for **Plan**, **Evidence**, **Markdown Preview** (with inline local images), **Images**, and **Logs**, plus Markdown/ZIP bundle downloads and past blog loading.

---

## Architecture

```mermaid
flowchart LR
    S([START]) --> R[Router<br/>Groq Structured Output]
    R -->|needs_research = true| RS[Research<br/>TavilyClient + EvidencePack]
    R -->|needs_research = false| O[Orchestrator<br/>Plan Schema]
    RS --> O
    O -->|Send fan-out| W[Workers<br/>Parallel Section Drafting]
    W --> M[Merge Content]
    M --> D[Decide Images<br/>Placement Plan]
    D --> G[Generate & Place Images<br/>Cloudflare FLUX Schnell + PNG Check]
    G --> E([END])
```

### Workflow Explanation

1. **Router (`router_node`):** Classifies the topic into `closed_book`, `hybrid`, or `open_book` (`RouterDecision`), sets `recency_days` (`3650`, `45`, or `7`), and generates scoped search queries when research is needed (with deterministic fallback queries if the model returns an empty list).
2. **Research (`research_node`):** Runs `TavilyClient.search` (using `topic="news"` and `days` for `open_book` mode), deduplicates and compacts results, synthesizes `EvidencePack` items, and filters by `recency_days` in `open_book` mode.
3. **Orchestrator (`orchestrator_node`):** Produces a structured `Plan` containing `Task` items (title, goal, 3–6 bullets, target words, and research/citation/code flags).
4. **Fan-Out & Workers (`fanout`, `worker_node`):** Dispatches each `Task` via LangGraph `Send` to draft individual Markdown sections grounded in the collected `EvidenceItem` URLs.
5. **Reducer Subgraph (`merge_content` → `decide_images` → `generate_and_place_images`):**
   - Merges ordered sections under `# <blog_title>`.
   - Plans up to 3 technical diagrams (`[[IMAGE_1]]`–`[[IMAGE_3]]`) via `_ImagePlacementPlan` and inserts placeholders after matched headings.
   - Calls Cloudflare Workers AI FLUX.1 Schnell, verifies and converts image bytes to PNG (`images/*.png`), writes `<slug>.md`, and inserts a safe Markdown blockquote fallback if an image fails.

---

## Tech Stack

| Layer | Technology |
| --- | --- |
| Orchestration | `langgraph`, `langchain-core` |
| LLM Inference | `langchain-groq` (`ChatGroq`) |
| Web Research | `tavily-python` (`TavilyClient`) |
| Image Generation | Cloudflare Workers AI (`@cf/black-forest-labs/flux-1-schnell`) via `requests` + `Pillow` |
| Schemas & Validation | `pydantic` v2 |
| Frontend UI | `streamlit`, `pandas` |
| Testing | `pytest` (unit tests + Streamlit `AppTest`) |

---

## Project Structure

- [bwa_backend.py](bwa_backend.py) — LangGraph workflow, Pydantic schemas, Groq structured output + retries, Tavily search, and Cloudflare FLUX Schnell image generation.
- [bwa_frontend.py](bwa_frontend.py) — Streamlit landing page and writing studio with live node streaming, 5 inspection tabs, past blog loader, and Markdown/ZIP exports.
- [requirements.txt](requirements.txt) — Python dependencies.
- [.env.example](.env.example) — Environment variable template (placeholders only).
- [pyrightconfig.json](pyrightconfig.json) — Pyright/Pylance static analysis configuration.
- [tests/](tests/) — Automated unit, workflow, and Streamlit `AppTest` suites.

---

## Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/udayrastogi0531/Blog-Writing-Agent-.git
   cd Blog-Writing-Agent-
   ```

2. **Create and activate a Python 3.11+ virtual environment (recommended):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## Environment Variable Setup

Copy `.env.example` to `.env` and fill in your own API credentials (never commit `.env`):

```bash
cp .env.example .env
```

```env
# Groq LLM configuration
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=qwen/qwen3.8-27b

# Tavily web research
TAVILY_API_KEY=your_tavily_api_key_here

# Cloudflare Workers AI (FLUX.1 Schnell image generation)
CLOUDFLARE_API_TOKEN=your_cloudflare_api_token_here
CLOUDFLARE_ACCOUNT_ID=your_cloudflare_account_id_here
```

For **Streamlit Community Cloud**, add the same keys under **App settings → Secrets** (TOML format); `bwa_backend.py` checks `st.secrets` first and falls back to environment variables and `qwen/qwen3.8-27b`:

```toml
GROQ_API_KEY = "your_groq_api_key_here"
GROQ_MODEL = "qwen/qwen3.8-27b"
TAVILY_API_KEY = "your_tavily_api_key_here"
CLOUDFLARE_API_TOKEN = "your_cloudflare_api_token_here"
CLOUDFLARE_ACCOUNT_ID = "your_cloudflare_account_id_here"
```

> **Note:** Optional `GROQ_MAX_TOKENS` (defaults to `900`) can also be set to adjust per-request output limits for your Groq tier.

---

## Running the Streamlit Application

```bash
streamlit run bwa_frontend.py --server.port 8501
```

Then open **http://localhost:8501** in your browser.

---

## Testing & Static Analysis

Run Python compilation, lint, type checks, and the full automated test suite (mocked external providers + Streamlit `AppTest`):

```bash
python -m py_compile bwa_backend.py bwa_frontend.py tests/test_bwa_backend.py tests/test_bwa_frontend.py
python -m ruff check bwa_backend.py bwa_frontend.py tests/test_bwa_backend.py tests/test_bwa_frontend.py
python -m mypy --ignore-missing-imports bwa_backend.py bwa_frontend.py
python -m pytest -v
```

### Static Analysis Note (Pyrefly)

- `ruff` and `mypy` report **0 issues** across `bwa_backend.py` and `bwa_frontend.py`.
- If running **Pyrefly** locally with a non-default interpreter path, create a local `pyrefly.toml` (gitignored so machine-specific paths are not committed) setting `python-interpreter-path` to your project Python 3.11 interpreter.
- Pyrefly currently reports **2 known upstream diagnostics** (`[bad-specialization]`) on `StateGraph(State)` in `bwa_backend.py` (`reducer_graph = StateGraph(State)` and `g = StateGraph(State)`): LangGraph's `StateT` upper bound (`TypedDictLikeV1 | TypedDictLikeV2`) checks for `__required_keys__`/`__optional_keys__` attributes that Python `TypedDict` classes do not expose statically in Pyrefly. `State` is intentionally kept as a `TypedDict` to preserve LangGraph state subscripting and partial-dict updates without suppressing diagnostics.

---

## Screenshots

- *Main Generator & Sidebar (`Past blogs`)* — `[Placeholder: docs/screenshots/sidebar_generator.png]`
- *Plan & Evidence Tabs* — `[Placeholder: docs/screenshots/plan_evidence_tabs.png]`
- *Markdown Preview & Generated Diagrams* — `[Placeholder: docs/screenshots/markdown_images_preview.png]`
