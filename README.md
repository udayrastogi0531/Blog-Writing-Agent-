<p align="center">
  <img src="docs/assets/banner.svg" alt="BlogStudio AI — Think it. Research it. Publish it." width="100%">
</p>

<h1 align="center">BlogStudio AI — Agentic Blog Writing Platform</h1>

<p align="center">
  <strong>Think it. Research it. Publish it.</strong>
</p>

<p align="center">
  A production-grade multi-agent AI blogging platform powered by <strong>LangGraph</strong>, <strong>Groq</strong>, <strong>Tavily</strong>, <strong>Cloudflare Workers AI</strong>, and <strong>Streamlit</strong>.
</p>

<p align="center">
  <a href="#installation--setup"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11+"></a>
  <a href="#technology-stack"><img src="https://img.shields.io/badge/Streamlit-1.40%2B-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit"></a>
  <a href="#agent-workflow-pipeline"><img src="https://img.shields.io/badge/LangGraph-1.0%2B-6366F1?style=for-the-badge&logo=langchain&logoColor=white" alt="LangGraph"></a>
  <a href="#environment-configuration"><img src="https://img.shields.io/badge/Groq-qwen%2Fqwen3.8--27b-F55036?style=for-the-badge" alt="Groq LLM"></a>
  <a href="#technology-stack"><img src="https://img.shields.io/badge/Tavily-Web_Research-06B6D4?style=for-the-badge" alt="Tavily Search"></a>
  <a href="#technology-stack"><img src="https://img.shields.io/badge/Cloudflare_Workers_AI-FLUX.1--schnell-F38020?style=for-the-badge&logo=cloudflare&logoColor=white" alt="Cloudflare Workers AI"></a>
</p>

<p align="center">
  <a href="#testing--static-analysis"><img src="https://img.shields.io/badge/Pytest-14_Passed-10B981?style=flat-square&logo=pytest&logoColor=white" alt="Pytest"></a>
  <a href="#testing--static-analysis"><img src="https://img.shields.io/badge/Ruff-Clean-261230?style=flat-square&logo=ruff&logoColor=white" alt="Ruff"></a>
  <a href="#testing--static-analysis"><img src="https://img.shields.io/badge/mypy-0_Issues-2563EB?style=flat-square" alt="mypy"></a>
  <a href="https://github.com/udayrastogi0531/Blog-Writing-Agent-/stargazers"><img src="https://img.shields.io/github/stars/udayrastogi0531/Blog-Writing-Agent-?style=flat-square&color=8B5CF6" alt="GitHub Stars"></a>
  <a href="https://github.com/udayrastogi0531/Blog-Writing-Agent-/network/members"><img src="https://img.shields.io/github/forks/udayrastogi0531/Blog-Writing-Agent-?style=flat-square&color=06B6D4" alt="GitHub Forks"></a>
  <a href="https://github.com/udayrastogi0531/Blog-Writing-Agent-/issues"><img src="https://img.shields.io/github/issues/udayrastogi0531/Blog-Writing-Agent-?style=flat-square&color=F59E0B" alt="GitHub Issues"></a>
</p>

<p align="center">
  <a href="#overview">Overview</a> •
  <a href="#key-features">Features</a> •
  <a href="#system-architecture">Architecture</a> •
  <a href="#product-screenshots">Screenshots</a> •
  <a href="#installation--setup">Installation</a> •
  <a href="#environment-configuration">Configuration</a> •
  <a href="#streamlit-community-cloud-deployment">Deployment</a> •
  <a href="#testing--static-analysis">Testing</a>
</p>

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Agent Workflow Pipeline](#agent-workflow-pipeline)
- [End-to-End Execution Sequence](#end-to-end-execution-sequence)
- [Technology Stack](#technology-stack)
- [Product Screenshots](#product-screenshots)
- [Project Structure](#project-structure)
- [Installation & Setup](#installation--setup)
- [Environment Configuration](#environment-configuration)
- [Streamlit Community Cloud Deployment](#streamlit-community-cloud-deployment)
- [Engineering Highlights](#engineering-highlights)
- [Testing & Static Analysis](#testing--static-analysis)
- [Example Usage](#example-usage)
- [Troubleshooting](#troubleshooting)
- [Current Limitations & Planned Roadmap](#current-limitations--planned-roadmap)
- [Contributing & License Status](#contributing--license-status)
- [Developer & Acknowledgements](#developer--acknowledgements)

---

## Overview

**BlogStudio AI** (`bwa_frontend.py` + `bwa_backend.py`) turns a single topic prompt into a structured, cited, visually illustrated technical blog post saved directly to Markdown alongside locally generated PNG assets.

Instead of relying on one monolithic prompt, the application runs an explicit stateful **LangGraph** DAG:

1. **Classifies** the topic into `closed_book`, `hybrid`, or `open_book` mode with date-aware search windows.
2. **Researches** live web or news sources via **Tavily** when grounding is required and normalizes publish dates across ISO and RFC 2822 formats.
3. **Plans** a structured section outline (`Plan` -> 3–6 bullets per `Task`, target word counts, citation/code flags).
4. **Drafts sections in parallel** using LangGraph `Send` fan-out across worker nodes.
5. **Reduces, illustrates, and exports** via a dedicated sub-graph that merges Markdown sections, plans inline `[[IMAGE_N]]` placements, generates verified PNG diagrams/illustrations through **Cloudflare Workers AI (`FLUX.1-schnell`)**, and provides single-click Markdown and ZIP bundle downloads inside a two-stage **Streamlit** UI (SaaS Landing Page + Interactive Writing Studio).

> **Deployment Note:** This repository is ready to run locally (`streamlit run bwa_frontend.py`) or inside a VS Code Dev Container (`.devcontainer/devcontainer.json`), and can be deployed directly to Streamlit Community Cloud. No public hosted demo URL is currently attached to this repository.

---

## Key Features

### Multi-Agent & Backend Capabilities

| Capability | Implementation Details | Source |
| :--- | :--- | :--- |
| **Adaptive Topic Routing** | Routes topics into `closed_book` (3650d evergreen, no search), `hybrid` (45d lookback + research), or `open_book` (7d `topic="news"` search) with heuristic fallback query generation. | [`router_node`](bwa_backend.py) |
| **Live Web Research** | Executes deduplicated Tavily searches (up to 12 compact results), parses ISO & RFC 2822 dates via `_iso_to_date`, and falls back to direct `EvidenceItem` construction if synthesis fails. | [`research_node`](bwa_backend.py) |
| **Structured Planning** | Produces typed Pydantic `Plan` outlines (`blog_title`, `audience`, `tone`, `blog_kind`, `constraints`, and section `Task` items bounded to 3–6 bullets). | [`orchestrator_node`](bwa_backend.py) |
| **Parallel Fan-Out Drafting** | Dispatches `Send("worker", WorkerPayload)` jobs with shared `evidence`, `plan`, `topic`, `mode`, and `as_of` context; combines outputs via `operator.add`. | [`fanout`](bwa_backend.py) |
| **Image Planning & Generation** | Runs `merge_content` -> `decide_images` -> `generate_and_place_images` sub-graph calling Cloudflare `@cf/black-forest-labs/flux-1-schnell` (`steps`: 2/4/6 for `low`/`medium`/`high`). | [`reducer_subgraph`](bwa_backend.py) |
| **Paced & Resilient LLM Calls** | Serializes Groq requests with `_GROQ_CALL_LOCK`, parses `Retry-After` / `"try again in ...s"` headers across up to 6 attempts (`_with_retries`), and chains `json_mode` / `function_calling` -> raw JSON extraction fallback. | [`_invoke_structured`](bwa_backend.py) |

### Frontend & Studio UX Capabilities

| Capability | Implementation Details | Source |
| :--- | :--- | :--- |
| **Dual-Surface Interface** | Opens with an animated midnight-black SaaS Landing Page (**BlogStudio AI**) featuring agent workflow visualizations and transitions cleanly into the interactive **Writing Studio**. | [`bwa_frontend.py`](bwa_frontend.py) |
| **5-Tab Inspection Workspace** | Live tabs for **Plan** (metadata & task table), **Evidence** (Tavily sources table), **Markdown Preview** (inline rendered local PNGs), **Images** (image plan JSON + gallery), and **Logs** (streaming trace). | [`render_studio`](bwa_frontend.py) |
| **Single-Pass Graph Streaming** | Consumes LangGraph updates via `stream_mode=["updates", "values"]` with graceful fallback to `"values"` and blocking `invoke()`. | [`try_stream`](bwa_frontend.py) |
| **Bundle Exports & History** | Downloads standalone `.md` files, combined `blog_bundle.zip` (Markdown + `images/*.png`), `images.zip` archives, and reloads past `.md` blogs from disk (excluding `README.md`). | [`bundle_zip`](bwa_frontend.py) |

---

## System Architecture

```mermaid
flowchart LR
    U["User / Browser"] -->|"HTTP :8501"| UI["Streamlit App\n(bwa_frontend.py)"]
    UI -->|"try_stream / invoke"| LG["LangGraph Engine\n(bwa_backend.py)"]

    subgraph External_APIs ["External AI & Search Providers"]
        direction TB
        GROQ["Groq API\n(qwen/qwen3.8-27b default)"]
        TAV["Tavily Search API\n(Web & News Grounding)"]
        CF["Cloudflare Workers AI\n(@cf/black-forest-labs/flux-1-schnell)"]
    end

    LG -->|"Structured & Raw Chat"| GROQ
    LG -->|"Conditional Research"| TAV
    LG -->|"Diagram & Hero Images"| CF

    LG -->|"Writes .md & verified PNGs"| FS["Local Workspace: slug.md & images/*.png"]
    FS -->|"Markdown & ZIP Exports"| UI
```

---

## Agent Workflow Pipeline

This diagram mirrors the exact compiled graph topology in `bwa_backend.py` (`g` and `reducer_subgraph`):

```mermaid
flowchart TD
    START(["START"]) --> ROUTER["router_node\n(Classify closed_book / hybrid / open_book)"]
    ROUTER -->|"route_next: needs_research = True"| RESEARCH["research_node\n(Tavily Search + EvidencePack Synthesis)"]
    ROUTER -->|"route_next: needs_research = False"| ORCH["orchestrator_node\n(Generate Pydantic Plan & Tasks)"]
    RESEARCH --> ORCH

    ORCH -->|"fanout: Send('worker', WorkerPayload)"| WORKER["worker_node (1..N Parallel)\n(Draft Markdown Section + Citations)"]

    subgraph REDUCER ["reducer_subgraph"]
        direction TB
        R_START(["START"]) --> MERGE["merge_content\n(Order Sections & Combine Title + Body)"]
        MERGE --> DECIDE["decide_images\n(Plan [[IMAGE_N]] Prompts & Placements)"]
        DECIDE --> GEN["generate_and_place_images\n(Cloudflare FLUX.1-schnell + PNG Verify)"]
        GEN --> R_END(["END"])
    end

    WORKER -->|"State: sections"| REDUCER
    REDUCER --> FINAL(["END\n(final Markdown + images/*.png)"])
```

---

## End-to-End Execution Sequence

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit Studio - bwa_frontend.py
    participant LG as LangGraph Graph - bwa_backend.py
    participant Groq as Groq LLM API
    participant Tavily as Tavily API
    participant CF as Cloudflare Workers AI

    User->>UI: Click "Open Writing Studio ->", enter topic, click "Generate Blog"
    UI->>LG: app.stream(inputs, stream_mode=["updates", "values"])
    LG->>Groq: Structured call (RouterDecision + queries)
    Groq-->>LG: mode, needs_research, queries, recency_days

    alt needs_research is True (hybrid or open_book)
        LG->>Tavily: TavilyClient.search(queries, topic/days)
        Tavily-->>LG: Deduplicated raw search hits
        LG->>Groq: Synthesize EvidencePack
        Groq-->>LG: Grounded EvidenceItem list
    end

    LG->>Groq: Structured call (Plan + 1..N Tasks)
    Groq-->>LG: Ordered section specifications

    par Parallel Worker Fan-Out via Send("worker", WorkerPayload)
        LG->>Groq: Draft each section (with pacing lock & retries)
        Groq-->>LG: Markdown section text
    end

    LG->>Groq: decide_images (GlobalImagePlan with [[IMAGE_N]])
    Groq-->>LG: Prompts, sizes, filenames, quality steps
    LG->>CF: POST /ai/run/@cf/black-forest-labs/flux-1-schnell
    CF-->>LG: Image bytes (verified & saved via Pillow as PNG)
    LG-->>UI: Stream status updates + final State
    UI-->>User: Render Plan, Evidence, Markdown Preview, Images, and ZIP Downloads
```

---

## Technology Stack

| Layer | Technology | Declared Minimum (`requirements.txt`) | Purpose |
| :--- | :--- | :--- | :--- |
| **Orchestration** | [LangGraph](https://github.com/langchain-ai/langgraph) | `>=1.0.0` | Stateful DAG, conditional routing, `Send` parallel worker fan-out, and sub-graph reducer |
| **LLM Abstraction** | [LangChain Core](https://github.com/langchain-ai/langchain) & [LangChain Groq](https://pypi.org/project/langchain-groq/) | `>=1.0.0` / `>=1.1.0` | `ChatGroq` client (`qwen/qwen3.8-27b` default) and structured/raw message invocation |
| **Web Research** | [Tavily Python](https://pypi.org/project/tavily-python/) | `>=0.7.0` | Real-time web and news retrieval (`hybrid` & `open_book` grounding) |
| **Image Generation** | [Cloudflare Workers AI](https://developers.cloudflare.com/workers-ai/) (`@cf/black-forest-labs/flux-1-schnell`) | REST API (`requests>=2.32.0`) | Technical diagram & hero visual synthesis via REST |
| **Validation & Schemas** | [Pydantic](https://docs.pydantic.dev/) | `>=2.10.0` | Strict schemas (`Task`, `Plan`, `RouterDecision`, `EvidencePack`, `GlobalImagePlan`) |
| **Frontend UI** | [Streamlit](https://streamlit.io/) & [Pandas](https://pandas.pydata.org/) | `>=1.40.0` / `>=2.2.0` | Interactive landing page, tabbed Writing Studio, DataFrame views, streaming logs, and ZIP downloads |
| **Image Processing** | [Pillow (PIL)](https://python-pillow.org/) | `>=11.0.0` | Corrupt-byte detection (`verify()`), format normalization, and safe PNG serialization |
| **Config & Testing** | [python-dotenv](https://pypi.org/project/python-dotenv/) & [pytest](https://docs.pytest.org/) | `>=1.0.0` / `>=8.0.0` | `.env` credential loading and unit/Streamlit `AppTest` verification |

---

## Product Screenshots

All screenshots below were captured from live runs of `bwa_frontend.py` in headless Chromium (`1440x900`).

### 1. SaaS Landing Page & Agent Workflow Visualization

| Hero & Navigation (`landing_page.png`) | Multi-Agent Workflow & Tech Showcase (`landing_workflow.png`) |
| :---: | :---: |
| ![BlogStudio AI Landing Page](docs/assets/screenshots/landing_page.png) | ![BlogStudio AI Workflow Section](docs/assets/screenshots/landing_workflow.png) |
| *Midnight-black landing experience with CTA navigation to the Writing Studio.* | *Interactive showcase highlighting Research, Planning, Drafting, and Image Generation stages.* |

### 2. Interactive Writing Studio, Planning & Research Grounding

| Studio Workspace (`writing_studio.png`) | Blog Planning Tab (`blog_planning.png`) |
| :---: | :---: |
| ![Writing Studio Workspace](docs/assets/screenshots/writing_studio.png) | ![Blog Planning Table](docs/assets/screenshots/blog_planning.png) |
| *Sidebar topic form, as-of date selector, past blog browser, and 5 inspection tabs.* | *Structured Plan metadata, task DataFrame (`target_words`, research/code flags), and router JSON.* |

### 3. Live Evidence, Rendered Markdown & Generated Visuals

| Evidence Grounding (`research_evidence.png`) | Markdown Preview (`markdown_preview.png`) |
| :---: | :---: |
| ![Research Evidence Table](docs/assets/screenshots/research_evidence.png) | ![Markdown Preview Rendering](docs/assets/screenshots/markdown_preview.png) |
| *Deduplicated Tavily sources with publish timestamps, domains, and URLs.* | *Live rendered headings, prose, syntax-highlighted code blocks, and embedded visuals.* |

<p align="center">
  <img src="docs/assets/screenshots/generated_images.png" alt="Generated Images Plan & Gallery" width="88%">
</p>
<p align="center"><em>Images tab displaying the structured <code>GlobalImagePlan</code> specifications alongside generated Cloudflare FLUX PNG outputs.</em></p>

---

## Project Structure

```text
Blog-Writing-Agent-/
├── .devcontainer/
│   └── devcontainer.json              # Python 3.11 Dev Container config (port 8501)
├── docs/
│   └── assets/
│       ├── banner.svg                 # Custom SVG header banner for GitHub README
│       └── screenshots/               # Verified application & live run screenshots
│           ├── landing_page.png
│           ├── landing_workflow.png
│           ├── writing_studio.png
│           ├── blog_planning.png
│           ├── research_evidence.png
│           ├── markdown_preview.png
│           └── generated_images.png
├── tests/
│   ├── test_bwa_backend.py            # Backend unit, fallback, retry & workflow tests (12 tests)
│   └── test_bwa_frontend.py           # Streamlit AppTest landing & studio UI flow tests (2 tests)
├── .env.example                       # Environment variable template (no real secrets)
├── .gitignore                         # Ignores .env, secrets.toml, images/, generated *.md, caches
├── bwa_backend.py                     # LangGraph DAG, Groq/Tavily/Cloudflare integrations, Pydantic schemas
├── bwa_frontend.py                    # BlogStudio AI landing page + Streamlit Writing Studio UI
├── README.md                          # Project documentation
└── requirements.txt                   # Core Python dependencies
```

---

## Installation & Setup

### Prerequisites

- **Python 3.11+** (verified on `Python 3.11.9`)
- **API Credentials**:
  - **Groq API Key** (required for all runs)
  - **Tavily API Key** (optional for `closed_book`; required for `hybrid` and `open_book` research)
  - **Cloudflare API Token & Account ID** (optional; enables FLUX diagram/image generation — degrades cleanly to Markdown description blockquotes if unconfigured or unavailable)

### 1. Clone the Repository

```bash
git clone https://github.com/udayrastogi0531/Blog-Writing-Agent-.git
cd Blog-Writing-Agent-
```

### 2. Create & Activate a Virtual Environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure Credentials

```bash
cp .env.example .env
```

*(On Windows PowerShell: `Copy-Item .env.example .env`)* — then populate `.env` with your keys.

### 5. Run the Application

```bash
streamlit run bwa_frontend.py
```

Open `http://localhost:8501` in your browser. Click **Open Writing Studio →**, enter a topic, select an as-of date, and click **Generate Blog**.

---

## Environment Configuration

Configuration values are resolved in priority order by `_get_config()` in `bwa_backend.py`:

1. `st.secrets` (Streamlit Community Cloud / `.streamlit/secrets.toml`)
2. Environment variables (`os.getenv(...)` loaded from `.env` via `python-dotenv`)
3. Safe defaults where defined

| Variable | Required | Default | Description |
| :--- | :--- | :--- | :--- |
| `GROQ_API_KEY` | **Yes** | — | API key for Groq chat & structured output calls. |
| `GROQ_MODEL` | No | `qwen/qwen3.8-27b` | Groq model identifier used across router, research, orchestrator, worker, and image-planning nodes. |
| `GROQ_MAX_TOKENS` | No | `900` | Maximum completion tokens per Groq call (helps stay within tight organization TPM budgets). |
| `TAVILY_API_KEY` | For Web Research | — | Enables `hybrid` (45-day) and `open_book` (7-day news) web grounding. |
| `CLOUDFLARE_API_TOKEN` | For Image Generation | — | Bearer token for Cloudflare Workers AI REST endpoint. |
| `CLOUDFLARE_ACCOUNT_ID` | For Image Generation | — | Cloudflare account ID paired with `CLOUDFLARE_API_TOKEN`. |

### Example `.env`

```dotenv
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=qwen/qwen3.8-27b
TAVILY_API_KEY=your_tavily_api_key_here
CLOUDFLARE_API_TOKEN=your_cloudflare_api_token_here
CLOUDFLARE_ACCOUNT_ID=your_cloudflare_account_id_here
```

### Example `.streamlit/secrets.toml` (Never Commit!)

```toml
GROQ_API_KEY = "your_groq_api_key_here"
GROQ_MODEL = "qwen/qwen3.8-27b"
GROQ_MAX_TOKENS = "900"
TAVILY_API_KEY = "your_tavily_api_key_here"
CLOUDFLARE_API_TOKEN = "your_cloudflare_api_token_here"
CLOUDFLARE_ACCOUNT_ID = "your_cloudflare_account_id_here"
```

---

## Streamlit Community Cloud Deployment

1. Push this repository to GitHub (ensure `.env` and `.streamlit/secrets.toml` remain gitignored).
2. Sign in to [share.streamlit.io](https://share.streamlit.io/) and click **New app**.
3. Configure deployment settings:
   - **Repository:** `udayrastogi0531/Blog-Writing-Agent-`
   - **Branch:** `main`
   - **Main file path:** `bwa_frontend.py`
   - **Python version (Advanced settings):** `3.11`
4. Open **Advanced settings → Secrets** and paste your TOML configuration (`GROQ_API_KEY`, `GROQ_MODEL`, `TAVILY_API_KEY`, `CLOUDFLARE_API_TOKEN`, `CLOUDFLARE_ACCOUNT_ID`).
5. Click **Deploy** and verify the landing page transitions cleanly into the Writing Studio.

---

## Engineering Highlights

- **Structured Output Resilience (`_invoke_structured`):** Attempts the preferred LangChain method (`json_mode` for research/orchestrator or `function_calling` for workers/router/images), switches to the alternate method if rejected, and falls back to raw `ChatGroq` text completion parsed with `_extract_json_text` + `schema.model_validate()`.
- **TPM-Aware Concurrency & Retries (`_GROQ_CALL_LOCK` + `_with_retries`):** Disables hidden SDK retries (`max_retries=0`) and centralizes backoff across up to 6 attempts while parsing server `Retry-After` and `"Please try again in Xs"` headers.
- **Credential Scrubbing (`_sanitize_error`):** Redacts configured API keys, tokens, and `Bearer ...` headers from exceptions before logging or surfacing errors in the Streamlit UI.
- **Strict Image Byte Verification (`_generate_image_cloudflare`):** Decodes base64 JSON `result.image` or raw `image/*` payloads, runs Pillow `Image.verify()`, normalizes images into true PNG bytes, and falls back to clean Markdown prompt/caption blockquotes if generation fails.
- **Single-Pass Streaming (`try_stream`):** Streams LangGraph execution with `stream_mode=["updates", "values"]` so progress telemetry and final state accumulate in one run without duplicate LLM calls.

---

## Testing & Static Analysis

All automated checks below were executed on **Python 3.11.9** after the final code changes:

```bash
# 1. Bytecode compilation check
python -m py_compile bwa_backend.py bwa_frontend.py

# 2. Linting (Ruff)
python -m ruff check .

# 3. Type checking (mypy)
python -m mypy --ignore-missing-imports bwa_backend.py bwa_frontend.py

# 4. Unit & Streamlit AppTest suite (mocked external APIs — fast, offline-safe)
python -m pytest -v

# 5. Pyrefly static analysis
uvx pyrefly check bwa_backend.py bwa_frontend.py --python-interpreter-path "<path-to-python3.11>"
```

### Verified Check Results

| Check | Outcome | Notes |
| :--- | :--- | :--- |
| **`py_compile`** | **Passed** | Clean compilation of `bwa_backend.py` and `bwa_frontend.py`. |
| **`ruff check .`** | **Passed** | `All checks passed!` across backend, frontend, and tests. |
| **`mypy --ignore-missing-imports`** | **Passed** | `Success: no issues found in 2 source files`. |
| **`pytest -v`** | **14 Passed** | 12 tests in `tests/test_bwa_backend.py` + 2 tests in `tests/test_bwa_frontend.py` (`14 passed, 2 warnings in 11.18s`). Uses mocked LLM/Tavily/Cloudflare clients for deterministic CI execution; live generation was separately verified via real Streamlit runs capturing the screenshots above. |
| **`pyrefly check`** | **2 Expected Info/Diagnostics** | Two remaining `[bad-specialization]` diagnostics on `StateGraph(State)` inside `bwa_backend.py` are intentionally preserved because changing the `State` definition alters LangGraph's runtime `StateGraph` architecture; all genuine code/type diagnostics are resolved. |

---

## Example Usage

Try topics suited to each routing mode in the Writing Studio sidebar:

- **Evergreen Technical (`closed_book`):** `"Clean Architecture Principles for Python Microservices"`
- **Balanced Framework Guide (`hybrid`):** `"Building Stateful Multi-Agent Systems with LangGraph in 2026"`
- **Time-Sensitive AI Coverage (`open_book`):** `"Latest Open-Weight Reasoning Models Released This Week"`

After generation completes:

1. Inspect section targets and flags in the **Plan** tab.
2. Audit retrieved URLs and publish dates in **Evidence**.
3. Review formatted prose, code blocks, and embedded PNGs in **Markdown Preview**.
4. Export via **Download Markdown** or **Download Bundle (Markdown + Images)** ZIP.

---

## Troubleshooting

<details>
<summary><strong>1. Groq <code>429 Too Many Requests</code> or slow multi-section drafting</strong></summary>

- **Cause:** Tight tokens-per-minute (TPM) quotas on Groq free/dev tiers during parallel worker fan-out.
- **Fix:** `_GROQ_CALL_LOCK` and `_with_retries` automatically pace calls and respect server wait windows. You can also lower `GROQ_MAX_TOKENS` (e.g., `700`) in `.env` or `.streamlit/secrets.toml` for smaller section budgets.

</details>

<details>
<summary><strong>2. Groq <code>404 model_not_found</code></strong></summary>

- **Cause:** Deprecated or unavailable model name set in `GROQ_MODEL`.
- **Fix:** Set `GROQ_MODEL=qwen/qwen3.8-27b` (the current default) or another active model enabled on your Groq account.

</details>

<details>
<summary><strong>3. Images render as Markdown prompt blockquotes instead of PNGs</strong></summary>

- **Cause:** Missing or invalid `CLOUDFLARE_API_TOKEN` / `CLOUDFLARE_ACCOUNT_ID`, or temporary Cloudflare Workers AI API failure.
- **Fix:** Verify both Cloudflare variables in `.env` or `st.secrets`. The pipeline intentionally preserves blog generation and embeds descriptive fallback captions when image generation cannot run.

</details>

<details>
<summary><strong>4. Empty Evidence table in <code>hybrid</code> or <code>open_book</code> mode</strong></summary>

- **Cause:** `TAVILY_API_KEY` is unset or rate-limited.
- **Fix:** Add a valid `TAVILY_API_KEY` to `.env` or Streamlit Secrets.

</details>

---

## Current Limitations & Planned Roadmap

### Current Limitations

- **API Quota Sensitivity:** Multi-section drafts plus image planning execute multiple LLM round-trips per blog, making run duration dependent on Groq TPM rate limits.
- **Single-Process Local Storage:** Generated Markdown files and `images/*.png` artifacts are stored in the active working directory rather than an external object store or database.
- **No Automated Live-API CI Gate:** `pytest` validates graph wiring, retries, fallbacks, schemas, and Streamlit UI flows with deterministic fakes to avoid leaking credentials or consuming API quotas on every test run.

### Planned Roadmap

- [ ] Configurable tone, audience, and target word-count controls in the Studio sidebar
- [ ] Pluggable multi-provider LLM backend selector beyond Groq
- [ ] Optional remote asset storage (S3 / Cloudflare R2) for stateless cloud deployments
- [ ] GitHub Actions CI workflow running Ruff, mypy, and Pytest on pull requests

---

## Contributing & License Status

### Contributing

1. Fork the repository and create a feature branch (`git checkout -b feat/your-feature`).
2. Keep changes scoped and ensure `ruff check .`, `mypy --ignore-missing-imports bwa_backend.py bwa_frontend.py`, and `pytest -v` pass before opening a Pull Request.
3. Never commit `.env`, `.streamlit/secrets.toml`, or real API tokens.

### License

No `LICENSE` file is currently included in this repository. Unless a license is added by the author, standard copyright applies by default — contact the repository owner before redistributing or deploying modified versions commercially.

---

## Developer & Acknowledgements

**Designed & Developed by Uday Prakash Rastogi** — [GitHub (@udayrastogi0531)](https://github.com/udayrastogi0531)

Built with [LangGraph](https://github.com/langchain-ai/langgraph), [Groq](https://groq.com/), [Tavily](https://tavily.com/), [Cloudflare Workers AI](https://developers.cloudflare.com/workers-ai/), and [Streamlit](https://streamlit.io/).
