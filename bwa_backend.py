from __future__ import annotations

import base64
import email.utils
import json
import logging
import operator
import os
import re
import threading
import time
from datetime import date, timedelta
from io import BytesIO
from pathlib import Path
from typing import Annotated, Any, Callable, List, Literal, Optional, TypedDict, TypeVar

import requests
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field, SecretStr, ValidationError
from tavily import TavilyClient

load_dotenv()

logger = logging.getLogger(__name__)

TModel = TypeVar("TModel", bound=BaseModel)

DEFAULT_GROQ_MODEL = "qwen/qwen3.8-27b"
DEFAULT_GROQ_MAX_TOKENS = 900
CLOUDFLARE_FLUX_MODEL = "@cf/black-forest-labs/flux-1-schnell"
CLOUDFLARE_API_BASE = "https://api.cloudflare.com/client/v4/accounts"

# Serialize Groq calls across parallel LangGraph workers to avoid bursting
# strict per-minute token buckets (ITPM/OTPM) on free/on-demand tiers.
_GROQ_CALL_LOCK = threading.Lock()

# ============================================================
# Blog Writer (Router -> (Research?) -> Orchestrator -> Workers -> ReducerWithImages)
# 3-node reducer flow:
#   merge_content -> decide_images -> generate_and_place_images
# ============================================================


# -----------------------------
# 1) Schemas
# -----------------------------
class Task(BaseModel):
    id: int
    title: str
    goal: str = Field(..., description="One sentence describing what the reader should do/understand.")
    bullets: List[str] = Field(..., min_length=3, max_length=6)
    target_words: int = Field(..., description="Target words (120–550).")

    tags: List[str] = Field(default_factory=list)
    requires_research: bool = False
    requires_citations: bool = False
    requires_code: bool = False


class Plan(BaseModel):
    blog_title: str
    audience: str
    tone: str
    blog_kind: Literal["explainer", "tutorial", "news_roundup", "comparison", "system_design"] = "explainer"
    constraints: List[str] = Field(default_factory=list)
    tasks: List[Task]


class EvidenceItem(BaseModel):
    title: str
    url: str
    published_at: Optional[str] = None  # ISO "YYYY-MM-DD" preferred
    snippet: Optional[str] = None
    source: Optional[str] = None


class RouterDecision(BaseModel):
    needs_research: bool
    mode: Literal["closed_book", "hybrid", "open_book"]
    reason: str
    queries: List[str] = Field(default_factory=list)
    max_results_per_query: int = Field(5)


class EvidencePack(BaseModel):
    evidence: List[EvidenceItem] = Field(default_factory=list)


# ---- Image planning schema ----
class ImageSpec(BaseModel):
    placeholder: str = Field(..., description="e.g. [[IMAGE_1]]")
    filename: str = Field(..., description="Save under images/, e.g. qkv_flow.png")
    alt: str
    caption: str
    prompt: str = Field(..., description="Prompt to send to the image model.")
    size: Literal["1024x1024", "1024x1536", "1536x1024"] = "1024x1024"
    quality: Literal["low", "medium", "high"] = "medium"


class GlobalImagePlan(BaseModel):
    md_with_placeholders: str
    images: List[ImageSpec] = Field(default_factory=list)


class _ImagePlacementItem(BaseModel):
    after_heading: str = Field(..., description="Exact ## section heading to place the image after.")
    image: ImageSpec


class _ImagePlacementPlan(BaseModel):
    placements: List[_ImagePlacementItem] = Field(default_factory=list)


class State(TypedDict):
    topic: str

    # routing / research
    mode: str
    needs_research: bool
    queries: List[str]
    evidence: List[EvidenceItem]
    plan: Optional[Plan]

    # recency
    as_of: str
    recency_days: int

    # workers
    sections: Annotated[List[tuple[int, str]], operator.add]  # (task_id, section_md)

    # reducer/image
    merged_md: str
    md_with_placeholders: str
    image_specs: List[dict]

    final: str


# -----------------------------
# 2) Security, Retries, and Groq LLM Helpers
# -----------------------------
def _get_config(name: str, default: Optional[str] = None) -> Optional[str]:
    """Read configuration from Streamlit secrets first, then environment variables, then default."""
    try:
        import streamlit as st

        if name in st.secrets:
            val = str(st.secrets[name]).strip()
            if val:
                return val
    except Exception:
        pass

    env_val = (os.getenv(name) or "").strip()
    if env_val:
        return env_val

    return default


def _sanitize_error(err: Any) -> str:
    """Scrub known API keys/tokens and Bearer credentials from error strings."""
    msg = str(err)
    for env_name in (
        "GROQ_API_KEY",
        "TAVILY_API_KEY",
        "CLOUDFLARE_API_TOKEN",
        "CLOUDFLARE_ACCOUNT_ID",
    ):
        for val in (os.getenv(env_name), _get_config(env_name)):
            if val and len(val) >= 4:
                msg = msg.replace(val, f"<{env_name}_REDACTED>")
    msg = re.sub(r"(?i)(Bearer\s+)[A-Za-z0-9._\-]+", r"\1<REDACTED>", msg)
    return msg


def _is_transient_error(exc: Exception) -> bool:
    """Identify transient network, rate-limit, or server errors worth retrying."""
    status_code = getattr(exc, "status_code", None)
    if status_code is None and hasattr(exc, "response") and getattr(exc, "response") is not None:
        status_code = getattr(exc.response, "status_code", None)
    if status_code is not None:
        return status_code in (408, 409, 429, 500, 502, 503, 504)

    if isinstance(exc, (requests.Timeout, requests.ConnectionError, TimeoutError, ConnectionError)):
        return True

    name = type(exc).__name__.lower()
    if any(tok in name for tok in ("ratelimit", "timeout", "apiconnection", "internalserver")):
        return True

    msg = str(exc).lower()
    return any(tok in msg for tok in ("rate limit", "429", "timed out", "timeout", "temporarily unavailable"))


def _extract_retry_after_seconds(exc: Exception) -> Optional[float]:
    """Extract server-advised retry delay from HTTP headers or Groq error text."""
    resp = getattr(exc, "response", None)
    if resp is not None and hasattr(resp, "headers"):
        ra = resp.headers.get("retry-after") or resp.headers.get("Retry-After")
        if ra:
            try:
                return max(0.5, min(65.0, float(ra) + 0.5))
            except ValueError:
                pass

    msg = str(exc)
    # Match e.g. "Please try again in 18.54s" or "1m12.3s"
    m_min_sec = re.search(r"try again in\s+(\d+)m(\d+(?:\.\d+)?)s", msg, re.IGNORECASE)
    if m_min_sec:
        total = int(m_min_sec.group(1)) * 60 + float(m_min_sec.group(2))
        return max(0.5, min(65.0, total + 0.5))

    m_sec = re.search(r"try again in\s+(\d+(?:\.\d+)?)s", msg, re.IGNORECASE)
    if m_sec:
        return max(0.5, min(65.0, float(m_sec.group(1)) + 0.5))

    return None


def _with_retries(
    fn: Callable[[], Any],
    *,
    max_attempts: int = 5,
    base_delay: float = 1.5,
    operation: str = "operation",
) -> Any:
    """Execute fn with exponential backoff and Retry-After support for transient errors."""
    last_exc: Optional[Exception] = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt >= max_attempts or not _is_transient_error(exc):
                raise
            advised = _extract_retry_after_seconds(exc)
            delay = advised if advised is not None else min(30.0, base_delay * (2 ** (attempt - 1)))
            logger.warning(
                "%s failed (attempt %d/%d): %s. Retrying in %.1fs...",
                operation,
                attempt,
                max_attempts,
                _sanitize_error(exc),
                delay,
            )
            time.sleep(delay)
    assert last_exc is not None
    raise last_exc


_LLM_CACHE: dict[tuple[str, str, int], ChatGroq] = {}


def get_llm() -> ChatGroq:
    """Return a cached ChatGroq client configured via Streamlit secrets or environment variables."""
    api_key = _get_config("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set in Streamlit secrets or environment variables.")

    model = _get_config("GROQ_MODEL", DEFAULT_GROQ_MODEL) or DEFAULT_GROQ_MODEL
    raw_max_tokens = _get_config("GROQ_MAX_TOKENS")
    try:
        max_tokens = int(raw_max_tokens) if raw_max_tokens else DEFAULT_GROQ_MAX_TOKENS
    except ValueError:
        max_tokens = DEFAULT_GROQ_MAX_TOKENS

    cache_key = (api_key, model, max_tokens)
    if cache_key not in _LLM_CACHE:
        _LLM_CACHE[cache_key] = ChatGroq(
            model=model,
            api_key=SecretStr(api_key),
            temperature=0.2,
            max_tokens=max_tokens,
            max_retries=0,
        )
    return _LLM_CACHE[cache_key]


def _invoke_groq_paced(fn: Callable[[], Any], *, operation: str) -> Any:
    """Run a Groq call under lock with rate-limit-aware retries."""
    with _GROQ_CALL_LOCK:
        return _with_retries(fn, max_attempts=6, base_delay=2.0, operation=operation)


def _strip_think_tags(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def _extract_json_text(raw_text: str) -> str:
    """Extract a JSON object string from raw LLM output (handles code fences and prose)."""
    cleaned = _strip_think_tags(raw_text)

    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]

    return cleaned


def _append_schema_instructions(messages: List[BaseMessage], schema: type[TModel]) -> List[BaseMessage]:
    """Append explicit JSON Schema formatting instructions for JSON-mode / raw fallback."""
    schema_json = json.dumps(schema.model_json_schema(), indent=2)
    instruction = (
        "\n\nReturn ONLY a valid JSON object matching this exact JSON Schema "
        "(no markdown fences, no commentary):\n"
        f"{schema_json}"
    )
    updated: List[BaseMessage] = []
    injected = False
    for msg in messages:
        if isinstance(msg, SystemMessage) and not injected:
            updated.append(SystemMessage(content=f"{msg.content}{instruction}"))
            injected = True
        else:
            updated.append(msg)
    if not injected:
        updated.insert(0, SystemMessage(content=instruction.strip()))
    return updated


def _invoke_structured(
    schema: type[TModel],
    messages: List[BaseMessage],
    *,
    node_name: str,
    prefer_json_mode: bool = False,
) -> TModel:
    """
    Invoke ChatGroq with structured output using a 3-tier fallback strategy:
      - Primary: method='function_calling' (or 'json_mode' if prefer_json_mode=True)
      - Secondary: alternate structured method ('json_mode' or 'function_calling')
      - Tertiary: Raw completion + JSON extraction + Pydantic validation
    """
    llm = get_llm()
    errors: List[str] = []
    schema_messages = _append_schema_instructions(messages, schema)

    primary_method: Literal["function_calling", "json_mode"] = (
        "json_mode" if prefer_json_mode else "function_calling"
    )
    secondary_method: Literal["function_calling", "json_mode"] = (
        "function_calling" if prefer_json_mode else "json_mode"
    )
    attempts: List[tuple[Literal["function_calling", "json_mode"], List[BaseMessage]]] = [
        (primary_method, schema_messages if prefer_json_mode else messages),
        (secondary_method, messages if prefer_json_mode else schema_messages),
    ]

    for method, call_messages in attempts:
        try:
            runnable = llm.with_structured_output(schema, method=method)

            def _invoke_attempt() -> Any:
                return runnable.invoke(call_messages)

            result = _invoke_groq_paced(
                _invoke_attempt,
                operation=f"{node_name} ({method})",
            )
            if isinstance(result, schema):
                return result
            return schema.model_validate(result)
        except Exception as exc:
            err_msg = _sanitize_error(exc)
            errors.append(f"{method}: {err_msg}")
            logger.warning("%s %s failed; trying next fallback: %s", node_name, method, err_msg)

    # Tier 3: Raw invocation + JSON extraction + Pydantic validation
    try:
        raw_msg = _invoke_groq_paced(
            lambda: llm.invoke(schema_messages),
            operation=f"{node_name} (raw_json)",
        )
        content = raw_msg.content if hasattr(raw_msg, "content") else str(raw_msg)
        if isinstance(content, list):
            content = "".join(
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in content
            )
        json_str = _extract_json_text(str(content))
        parsed = json.loads(json_str)
        return schema.model_validate(parsed)
    except (json.JSONDecodeError, ValidationError, Exception) as exc:
        err_msg = _sanitize_error(exc)
        errors.append(f"raw_json: {err_msg}")
        raise RuntimeError(
            f"{node_name} failed to produce valid {schema.__name__} output after all fallbacks: "
            + " | ".join(errors)
        ) from exc


# -----------------------------
# 3) Router
# -----------------------------
ROUTER_SYSTEM = """You are a routing module for a technical blog planner.

Decide whether web research is needed BEFORE planning.

Modes:
- closed_book (needs_research=false): evergreen concepts.
- hybrid (needs_research=true): evergreen + needs up-to-date examples/tools/models.
- open_book (needs_research=true): volatile weekly/news/"latest"/pricing/policy.

Rules:
- If needs_research=true (hybrid or open_book), you MUST output 3–6 non-empty, high-signal search queries in `queries`.
- Never return an empty `queries` list when needs_research=true.
- For open_book weekly roundup, include queries reflecting the last 7 days.
"""


def _fallback_queries(topic: str, mode: str, as_of: str) -> List[str]:
    clean = topic.strip()
    year = as_of[:4] if len(as_of) >= 4 else str(date.today().year)
    if mode == "open_book":
        return [
            f"{clean} {as_of}",
            f"{clean} latest news this week {year}",
            f"{clean} recent announcements {year}",
        ]
    return [
        clean,
        f"{clean} best practices documentation {year}",
        f"{clean} latest updates examples {year}",
    ]


def router_node(state: State) -> dict:
    decision = _invoke_structured(
        RouterDecision,
        [
            SystemMessage(content=ROUTER_SYSTEM),
            HumanMessage(content=f"Topic: {state['topic']}\nAs-of date: {state['as_of']}"),
        ],
        node_name="router_node",
        prefer_json_mode=True,
    )

    if decision.mode == "open_book":
        recency_days = 7
    elif decision.mode == "hybrid":
        recency_days = 45
    else:
        recency_days = 3650

    queries = [q.strip() for q in (decision.queries or []) if isinstance(q, str) and q.strip()]
    if decision.needs_research and not queries:
        queries = _fallback_queries(state["topic"], decision.mode, state["as_of"])
        logger.warning("router_node returned empty queries with needs_research=True; using fallback queries.")

    return {
        "needs_research": decision.needs_research,
        "mode": decision.mode,
        "queries": queries,
        "recency_days": recency_days,
    }


def route_next(state: State) -> str:
    return "research" if state["needs_research"] else "orchestrator"


# -----------------------------
# 4) Research (Tavily)
# -----------------------------
def _tavily_search(
    query: str,
    max_results: int = 5,
    *,
    topic: Literal["general", "news", "finance"] = "general",
    days: Optional[int] = None,
) -> List[dict]:
    api_key = _get_config("TAVILY_API_KEY")
    if not api_key:
        logger.warning("TAVILY_API_KEY is not set; skipping web search.")
        return []

    try:
        client = TavilyClient(api_key=api_key)
        search_kwargs: dict[str, Any] = {
            "query": query,
            "max_results": max_results,
        }
        if topic != "general":
            search_kwargs["topic"] = topic
        if topic == "news" and days is not None:
            search_kwargs["days"] = max(1, days)

        response = _with_retries(
            lambda: client.search(**search_kwargs),
            max_attempts=3,
            base_delay=1.0,
            operation="tavily_search",
        )
        results = response.get("results", []) if isinstance(response, dict) else []
        out: List[dict] = []
        for r in results or []:
            if not isinstance(r, dict):
                continue
            pub_raw = r.get("published_date") or r.get("published_at")
            pub_date = _iso_to_date(pub_raw)
            out.append(
                {
                    "title": r.get("title") or "",
                    "url": r.get("url") or "",
                    "snippet": r.get("content") or r.get("snippet") or "",
                    "published_at": pub_date.isoformat() if pub_date else pub_raw,
                    "source": r.get("source"),
                }
            )
        return out
    except Exception as exc:
        logger.warning("Tavily search failed for query %r: %s", query, _sanitize_error(exc))
        return []


def _iso_to_date(s: Optional[str]) -> Optional[date]:
    if not s or not isinstance(s, str):
        return None
    text = s.strip()
    if not text:
        return None
    try:
        return date.fromisoformat(text[:10])
    except Exception:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(text)
        return dt.date()
    except Exception:
        return None


def _compact_raw_results(raw: List[dict], max_items: int = 12) -> List[dict]:
    """Deduplicate raw Tavily results by URL and bound field lengths to fit LLM token budgets."""
    seen: set[str] = set()
    compact: List[dict] = []
    for item in raw:
        url = (item.get("url") or "").strip()
        if not url or url in seen:
            continue
        seen.add(url)
        compact.append(
            {
                "title": (item.get("title") or "")[:120],
                "url": url,
                "published_at": item.get("published_at"),
                "snippet": re.sub(r"\s+", " ", (item.get("snippet") or "")).strip()[:240],
                "source": item.get("source"),
            }
        )
        if len(compact) >= max_items:
            break
    return compact


RESEARCH_SYSTEM = """You are a research synthesizer.

Given raw web search results, produce EvidenceItem objects.

Rules:
- Only include items with a non-empty url.
- Prefer relevant + authoritative sources.
- Normalize published_at to ISO YYYY-MM-DD if reliably inferable; else null (do NOT guess).
- Keep snippets short (1-2 sentences).
- Deduplicate by URL.
"""


def research_node(state: State) -> dict:
    queries = (state.get("queries") or [])[:6]
    mode = state.get("mode", "hybrid")
    recency_days = state.get("recency_days") or 7
    raw: List[dict] = []
    for q in queries:
        if mode == "open_book":
            raw.extend(_tavily_search(q, max_results=5, topic="news", days=recency_days))
        else:
            raw.extend(_tavily_search(q, max_results=5))

    compact_raw = _compact_raw_results(raw, max_items=12)
    if not compact_raw:
        return {"evidence": []}

    try:
        pack = _invoke_structured(
            EvidencePack,
            [
                SystemMessage(content=RESEARCH_SYSTEM),
                HumanMessage(
                    content=(
                        f"As-of date: {state['as_of']}\n"
                        f"Recency days: {state['recency_days']}\n\n"
                        f"Raw results:\n{json.dumps(compact_raw, ensure_ascii=False)}"
                    )
                ),
            ],
            node_name="research_node",
            prefer_json_mode=True,
        )
        raw_evidence = pack.evidence
    except Exception as exc:
        logger.warning(
            "research_node LLM synthesis failed (%s); using deduplicated Tavily results directly.",
            _sanitize_error(exc),
        )
        raw_evidence = [
            EvidenceItem(
                title=item["title"] or item["url"],
                url=item["url"],
                published_at=item.get("published_at"),
                snippet=item.get("snippet") or None,
                source=item.get("source"),
            )
            for item in compact_raw
        ]

    dedup = {}
    for e in raw_evidence:
        if e.url:
            dedup[e.url] = e
    evidence = list(dedup.values())

    if state.get("mode") == "open_book":
        as_of = _iso_to_date(state.get("as_of")) or date.today()
        cutoff = as_of - timedelta(days=state["recency_days"])
        filtered = [e for e in evidence if (d := _iso_to_date(e.published_at)) and d >= cutoff]
        evidence = filtered

    return {"evidence": evidence}


# -----------------------------
# 5) Orchestrator (Plan)
# -----------------------------
ORCH_SYSTEM = """You are a senior technical writer and developer advocate.
Produce a highly actionable outline for a technical blog post.

Requirements:
- 5–6 focused tasks (up to 9 max), each with a 1-sentence goal + 3–4 concise bullets + target_words.
- Tags are flexible; do not force a fixed taxonomy.
- Keep descriptions concise so the full JSON plan stays compact.

Grounding:
- closed_book: evergreen, no evidence dependence.
- hybrid: use evidence for up-to-date examples; mark those tasks requires_research=True and requires_citations=True.
- open_book: weekly/news roundup:
  - Set blog_kind="news_roundup"
  - No tutorial content unless requested
  - If evidence is weak, plan should explicitly reflect that (don’t invent events).

Output must match Plan schema.
"""


def orchestrator_node(state: State) -> dict:
    mode = state.get("mode", "closed_book")
    evidence = state.get("evidence", [])
    forced_kind = "news_roundup" if mode == "open_book" else None

    compact_evidence = [
        {
            "title": e.title[:120],
            "url": e.url,
            "published_at": e.published_at,
            "snippet": (e.snippet or "")[:180],
        }
        for e in evidence[:12]
    ]

    plan = _invoke_structured(
        Plan,
        [
            SystemMessage(content=ORCH_SYSTEM),
            HumanMessage(
                content=(
                    f"Topic: {state['topic']}\n"
                    f"Mode: {mode}\n"
                    f"As-of: {state['as_of']} (recency_days={state['recency_days']})\n"
                    f"{'Force blog_kind=news_roundup' if forced_kind else ''}\n\n"
                    f"Evidence:\n{json.dumps(compact_evidence, ensure_ascii=False)}"
                )
            ),
        ],
        node_name="orchestrator_node",
        prefer_json_mode=True,
    )
    if forced_kind:
        plan.blog_kind = "news_roundup"

    return {"plan": plan}


# -----------------------------
# 6) Fanout
# -----------------------------
def fanout(state: State) -> List[Send]:
    assert state["plan"] is not None
    return [
        Send(
            "worker",
            {
                "task": task.model_dump(),
                "topic": state["topic"],
                "mode": state["mode"],
                "as_of": state["as_of"],
                "recency_days": state["recency_days"],
                "plan": state["plan"].model_dump(),
                "evidence": [e.model_dump() for e in state.get("evidence", [])],
            },
        )
        for task in state["plan"].tasks
    ]


# -----------------------------
# 7) Worker
# -----------------------------
WORKER_SYSTEM = """You are a senior technical writer and developer advocate.
Write ONE section of a technical blog post in Markdown.

Constraints:
- Cover ALL bullets in order.
- Target words ±15%.
- Output only section markdown starting with "## <Section Title>".

Scope guard:
- If blog_kind=="news_roundup", do NOT drift into tutorials (scraping/RSS/how to fetch).
  Focus on events + implications.

Grounding:
- If mode=="open_book": do not introduce any specific event/company/model/funding/policy claim unless supported by provided Evidence URLs.
  For each supported claim, attach a Markdown link ([Source](URL)).
  If unsupported, write "Not found in provided sources."
- If requires_citations==true (hybrid tasks): cite Evidence URLs for external claims.

Code:
- If requires_code==true, include at least one minimal snippet.
"""


class WorkerPayload(TypedDict):
    task: dict[str, Any]
    topic: str
    mode: str
    as_of: str
    recency_days: int
    plan: dict[str, Any]
    evidence: List[dict[str, Any]]


def worker_node(state: WorkerPayload) -> dict[str, list[tuple[int, str]]]:
    task = Task(**state["task"])
    plan = Plan(**state["plan"])
    evidence = [EvidenceItem(**e) for e in state.get("evidence", [])]

    bullets_text = "\n- " + "\n- ".join(task.bullets)
    evidence_text = "\n".join(
        f"- {e.title} | {e.url} | {e.published_at or 'date:unknown'}"
        for e in evidence[:15]
    )

    llm = get_llm()
    messages = [
        SystemMessage(content=WORKER_SYSTEM),
        HumanMessage(
            content=(
                f"Blog title: {plan.blog_title}\n"
                f"Audience: {plan.audience}\n"
                f"Tone: {plan.tone}\n"
                f"Blog kind: {plan.blog_kind}\n"
                f"Constraints: {plan.constraints}\n"
                f"Topic: {state['topic']}\n"
                f"Mode: {state.get('mode')}\n"
                f"As-of: {state.get('as_of')} (recency_days={state.get('recency_days')})\n\n"
                f"Section title: {task.title}\n"
                f"Goal: {task.goal}\n"
                f"Target words: {task.target_words}\n"
                f"Tags: {task.tags}\n"
                f"requires_research: {task.requires_research}\n"
                f"requires_citations: {task.requires_citations}\n"
                f"requires_code: {task.requires_code}\n"
                f"Bullets:{bullets_text}\n\n"
                f"Evidence (ONLY cite these URLs):\n{evidence_text}\n"
            )
        ),
    ]

    try:
        response = _invoke_groq_paced(
            lambda: llm.invoke(messages),
            operation=f"worker_node(task={task.id})",
        )
        raw_content = response.content if hasattr(response, "content") else str(response)
        if isinstance(raw_content, list):
            raw_content = "".join(
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in raw_content
            )
        section_md = _strip_think_tags(str(raw_content)).strip()
    except Exception as exc:
        raise RuntimeError(
            f"Worker failed for section '{task.title}' (task_id={task.id}): {_sanitize_error(exc)}"
        ) from exc

    return {"sections": [(task.id, section_md)]}


# ============================================================
# 8) ReducerWithImages (subgraph)
#    merge_content -> decide_images -> generate_and_place_images
# ============================================================
def merge_content(state: State) -> dict:
    plan = state["plan"]
    if plan is None:
        raise ValueError("merge_content called without plan.")
    ordered_sections = [md for _, md in sorted(state["sections"], key=lambda x: x[0])]
    body = "\n\n".join(ordered_sections).strip()
    merged_md = f"# {plan.blog_title}\n\n{body}\n"
    return {"merged_md": merged_md}


DECIDE_IMAGES_SYSTEM = """You are an expert technical editor.
Decide if images/diagrams are needed for THIS blog, and specify where to insert them.

Rules:
- Max 3 images total.
- Each image must materially improve understanding (architecture diagram, data flow, or comparison visual).
- Placeholders must be exactly [[IMAGE_1]], [[IMAGE_2]], [[IMAGE_3]] in order.
- Set after_heading to the exact "## ..." section heading after which the placeholder should appear.
- Write descriptive, safe technical diagram prompts (e.g. "Clean technical architecture diagram showing ... on a light background").
- If no images needed: return placements=[].
Return strictly _ImagePlacementPlan.
"""


def _build_outline_for_images(merged_md: str) -> str:
    """Create a compact section outline from merged_md to keep image-planning prompts small."""
    lines = merged_md.splitlines()
    blocks: List[str] = []
    current_heading = ""
    snippet_lines: List[str] = []

    for line in lines:
        if line.startswith("## "):
            if current_heading:
                excerpt = " ".join(snippet_lines).strip()[:160]
                blocks.append(f"{current_heading}\n  Summary: {excerpt}")
            current_heading = line.strip()
            snippet_lines = []
        elif current_heading and line.strip() and not line.startswith("```"):
            snippet_lines.append(line.strip())

    if current_heading:
        excerpt = " ".join(snippet_lines).strip()[:160]
        blocks.append(f"{current_heading}\n  Summary: {excerpt}")

    return "\n".join(blocks) if blocks else merged_md[:1500]


def _insert_image_placeholders(merged_md: str, placements: List[_ImagePlacementItem]) -> GlobalImagePlan:
    """Deterministically insert [[IMAGE_k]] placeholders after matched section headings."""
    md = merged_md
    images: List[ImageSpec] = []

    for idx, item in enumerate(placements[:3], start=1):
        spec = item.image.model_copy(update={"placeholder": f"[[IMAGE_{idx}]]"})
        heading = (item.after_heading or "").strip()
        placeholder = spec.placeholder

        inserted = False
        if heading:
            pattern = re.compile(rf"^({re.escape(heading)}[ \t]*)$", re.MULTILINE)
            match = pattern.search(md)
            if match:
                pos = match.end()
                md = f"{md[:pos]}\n\n{placeholder}{md[pos:]}"
                inserted = True

        if not inserted:
            md = f"{md.rstrip()}\n\n{placeholder}\n"

        images.append(spec)

    return GlobalImagePlan(md_with_placeholders=md, images=images)


def decide_images(state: State) -> dict:
    merged_md = state["merged_md"]
    plan = state["plan"]
    assert plan is not None

    outline = _build_outline_for_images(merged_md)
    placement_plan = _invoke_structured(
        _ImagePlacementPlan,
        [
            SystemMessage(content=DECIDE_IMAGES_SYSTEM),
            HumanMessage(
                content=(
                    f"Blog title: {plan.blog_title}\n"
                    f"Blog kind: {plan.blog_kind}\n"
                    f"Topic: {state['topic']}\n\n"
                    "Section outline:\n"
                    f"{outline}"
                )
            ),
        ],
        node_name="decide_images",
    )

    image_plan = _insert_image_placeholders(merged_md, placement_plan.placements)

    return {
        "md_with_placeholders": image_plan.md_with_placeholders,
        "image_specs": [img.model_dump() for img in image_plan.images],
    }


def _validate_and_convert_to_png(raw_bytes: bytes) -> bytes:
    """Validate decoded image bytes and encode them as a verified PNG byte stream."""
    if not raw_bytes:
        raise RuntimeError("Image response contained empty bytes.")

    try:
        with Image.open(BytesIO(raw_bytes)) as img:
            img.verify()
        with Image.open(BytesIO(raw_bytes)) as img:
            converted: Image.Image = img.convert("RGB") if img.mode not in ("RGB", "RGBA", "L", "LA") else img
            out_buf = BytesIO()
            converted.save(out_buf, format="PNG")
            png_bytes = out_buf.getvalue()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise RuntimeError(f"Invalid or corrupted image payload: {_sanitize_error(exc)}") from exc

    if not png_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        raise RuntimeError("Encoded image output failed PNG signature validation.")

    return png_bytes


def _cloudflare_generate_image_bytes(
    prompt: str,
    *,
    quality: str = "medium",
    steps: Optional[int] = None,
) -> bytes:
    """
    Generate image bytes via Cloudflare Workers AI FLUX.1 Schnell REST API.
    Env vars: CLOUDFLARE_API_TOKEN, CLOUDFLARE_ACCOUNT_ID
    """
    api_token = _get_config("CLOUDFLARE_API_TOKEN")
    if not api_token:
        raise RuntimeError("CLOUDFLARE_API_TOKEN is not set in Streamlit secrets or environment variables.")

    account_id = _get_config("CLOUDFLARE_ACCOUNT_ID")
    if not account_id:
        raise RuntimeError("CLOUDFLARE_ACCOUNT_ID is not set in Streamlit secrets or environment variables.")

    clean_prompt = (prompt or "").strip()
    if not clean_prompt:
        raise ValueError("Image prompt must not be empty.")
    if len(clean_prompt) > 2048:
        clean_prompt = clean_prompt[:2048]

    quality_steps = {"low": 2, "medium": 4, "high": 6}
    resolved_steps = steps if steps is not None else quality_steps.get(quality, 4)
    resolved_steps = max(1, min(8, resolved_steps))

    url = f"{CLOUDFLARE_API_BASE}/{account_id}/ai/run/{CLOUDFLARE_FLUX_MODEL}"
    headers = {
        "Authorization": f"Bearer {api_token}",
        "Content-Type": "application/json",
    }
    payload = {
        "prompt": clean_prompt,
        "steps": resolved_steps,
    }

    def _post() -> requests.Response:
        resp = requests.post(url, headers=headers, json=payload, timeout=90)
        if resp.status_code in (408, 409, 429, 500, 502, 503, 504):
            err = requests.HTTPError(
                f"Cloudflare Workers AI transient HTTP {resp.status_code}",
                response=resp,
            )
            raise err
        return resp

    try:
        resp = _with_retries(_post, max_attempts=3, base_delay=1.5, operation="cloudflare_flux_schnell")
    except requests.RequestException as exc:
        raise RuntimeError(f"Cloudflare Workers AI request failed: {_sanitize_error(exc)}") from exc

    if not resp.ok:
        detail = ""
        try:
            err_json = resp.json()
            cf_errors = err_json.get("errors")
            if cf_errors:
                detail = f" - {cf_errors}"
        except Exception:
            detail = f" - {resp.text[:300]}" if resp.text else ""
        raise RuntimeError(
            f"Cloudflare Workers AI returned HTTP {resp.status_code}{_sanitize_error(detail)}"
        )

    content_type = (resp.headers.get("Content-Type") or "").lower()
    raw_bytes: bytes

    if "image/" in content_type:
        raw_bytes = resp.content
    else:
        try:
            body = resp.json()
        except ValueError as exc:
            raise RuntimeError(
                f"Cloudflare Workers AI returned non-JSON response (Content-Type: {content_type})."
            ) from exc

        if not isinstance(body, dict) or body.get("success") is False:
            cf_errors = body.get("errors") if isinstance(body, dict) else body
            raise RuntimeError(
                f"Cloudflare Workers AI error: {_sanitize_error(cf_errors)}"
            )

        result = body.get("result") or {}
        b64_image = result.get("image") if isinstance(result, dict) else None
        if not isinstance(b64_image, str) or not b64_image.strip():
            raise RuntimeError("Cloudflare Workers AI response missing 'result.image' base64 data.")

        b64_clean = b64_image.strip()
        if b64_clean.startswith("data:") and "," in b64_clean:
            b64_clean = b64_clean.split(",", 1)[1]

        try:
            raw_bytes = base64.b64decode(b64_clean, validate=True)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to base64-decode Cloudflare image response: {_sanitize_error(exc)}"
            ) from exc

    return _validate_and_convert_to_png(raw_bytes)


def _safe_slug(title: str) -> str:
    s = title.strip().lower()
    s = re.sub(r"[^a-z0-9 _-]+", "", s)
    s = re.sub(r"\s+", "_", s).strip("_")
    return s or "blog"


def _safe_image_filename(raw_filename: str, index: int) -> str:
    name = Path(raw_filename or "").name
    stem = _safe_slug(Path(name).stem) if name else f"image_{index}"
    return f"{stem}.png"


def generate_and_place_images(state: State) -> dict:
    plan = state["plan"]
    assert plan is not None

    md = state.get("md_with_placeholders") or state["merged_md"]
    image_specs = state.get("image_specs", []) or []

    # If no images requested, just write merged markdown
    if not image_specs:
        filename = f"{_safe_slug(plan.blog_title)}.md"
        Path(filename).write_text(md, encoding="utf-8")
        return {"final": md}

    images_dir = Path("images")
    images_dir.mkdir(exist_ok=True)

    for idx, spec in enumerate(image_specs, start=1):
        placeholder = spec["placeholder"]
        filename = _safe_image_filename(spec.get("filename", ""), idx)
        out_path = images_dir / filename

        # generate only if needed
        if not out_path.exists() or out_path.stat().st_size == 0:
            try:
                img_bytes = _cloudflare_generate_image_bytes(
                    spec["prompt"],
                    quality=spec.get("quality", "medium"),
                )
                out_path.write_bytes(img_bytes)
            except Exception as e:
                safe_err = _sanitize_error(e)
                logger.warning("Image generation failed for %s: %s", filename, safe_err)
                # graceful fallback: keep doc usable
                prompt_block = (
                    f"> **[IMAGE GENERATION FAILED]** {spec.get('caption','')}\n>\n"
                    f"> **Alt:** {spec.get('alt','')}\n>\n"
                    f"> **Prompt:** {spec.get('prompt','')}\n>\n"
                    f"> **Error:** {safe_err}\n"
                )
                md = md.replace(placeholder, prompt_block)
                continue

        img_md = f"![{spec['alt']}](images/{filename})\n*{spec['caption']}*"
        md = md.replace(placeholder, img_md)

    filename = f"{_safe_slug(plan.blog_title)}.md"
    Path(filename).write_text(md, encoding="utf-8")
    return {"final": md}


# build reducer subgraph
reducer_graph = StateGraph(State)
reducer_graph.add_node("merge_content", merge_content)
reducer_graph.add_node("decide_images", decide_images)
reducer_graph.add_node("generate_and_place_images", generate_and_place_images)
reducer_graph.add_edge(START, "merge_content")
reducer_graph.add_edge("merge_content", "decide_images")
reducer_graph.add_edge("decide_images", "generate_and_place_images")
reducer_graph.add_edge("generate_and_place_images", END)
reducer_subgraph = reducer_graph.compile()

# -----------------------------
# 9) Build main graph
# -----------------------------
g = StateGraph(State)
g.add_node("router", router_node)
g.add_node("research", research_node)
g.add_node("orchestrator", orchestrator_node)
g.add_node("worker", worker_node)
g.add_node("reducer", reducer_subgraph)

g.add_edge(START, "router")
g.add_conditional_edges("router", route_next, {"research": "research", "orchestrator": "orchestrator"})
g.add_edge("research", "orchestrator")

g.add_conditional_edges("orchestrator", fanout, ["worker"])
g.add_edge("worker", "reducer")
g.add_edge("reducer", END)

app = g.compile()
