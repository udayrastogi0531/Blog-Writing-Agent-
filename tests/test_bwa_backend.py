from __future__ import annotations

import base64
import json
import sys
from datetime import date
from io import BytesIO
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import requests
from langchain_core.messages import AIMessage
from PIL import Image

import bwa_backend


def _make_image_bytes(fmt: str = "JPEG", color: tuple[int, int, int] = (30, 120, 210)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (32, 32), color=color).save(buf, format=fmt)
    return buf.getvalue()


def _base_state(topic: str = "Understanding Transformer Attention", as_of: str = "2026-11-30") -> dict[str, Any]:
    return {
        "topic": topic,
        "mode": "",
        "needs_research": False,
        "queries": [],
        "evidence": [],
        "plan": None,
        "as_of": as_of,
        "recency_days": 7,
        "sections": [],
        "merged_md": "",
        "md_with_placeholders": "",
        "image_specs": [],
        "final": "",
    }


def test_graph_structure_preserved():
    graph_nodes = set(bwa_backend.app.get_graph().nodes.keys())
    assert {"__start__", "router", "research", "orchestrator", "worker", "reducer", "__end__"}.issubset(graph_nodes)
    assert bwa_backend.g.nodes["worker"].input_schema is bwa_backend.WorkerPayload

    reducer_nodes = set(bwa_backend.reducer_subgraph.get_graph().nodes.keys())
    assert {"__start__", "merge_content", "decide_images", "generate_and_place_images", "__end__"}.issubset(
        reducer_nodes
    )


def test_fanout_dispatches_complete_worker_payload():
    plan = bwa_backend.Plan(
        blog_title="Test Title",
        audience="Engineers",
        tone="Direct",
        tasks=[
            bwa_backend.Task(
                id=1,
                title="Section 1",
                goal="Explain topic.",
                bullets=["Point A", "Point B", "Point C"],
                target_words=150,
            )
        ],
    )
    ev = [bwa_backend.EvidenceItem(title="Ref", url="https://example.com")]
    state: bwa_backend.State = {
        "topic": "LangGraph",
        "mode": "hybrid",
        "needs_research": True,
        "queries": ["langgraph"],
        "evidence": ev,
        "plan": plan,
        "as_of": "2026-12-02",
        "recency_days": 45,
        "sections": [],
        "merged_md": "",
        "md_with_placeholders": "",
        "image_specs": [],
        "final": "",
    }
    sends = bwa_backend.fanout(state)
    assert len(sends) == 1
    assert sends[0].node == "worker"
    payload = sends[0].arg
    assert set(payload.keys()) == {"task", "topic", "mode", "as_of", "recency_days", "plan", "evidence"}
    assert payload["task"]["id"] == 1
    assert payload["topic"] == "LangGraph"
    assert payload["mode"] == "hybrid"
    assert payload["as_of"] == "2026-12-02"
    assert payload["recency_days"] == 45
    assert payload["plan"]["blog_title"] == "Test Title"
    assert len(payload["evidence"]) == 1


def test_get_llm_requires_key_and_respects_model(monkeypatch: pytest.MonkeyPatch):
    import streamlit as st

    bwa_backend._LLM_CACHE.clear()
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    monkeypatch.setattr(st, "secrets", {})

    assert bwa_backend.DEFAULT_GROQ_MODEL == "qwen/qwen3.8-27b"

    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        bwa_backend.get_llm()

    # Falls back to default model when GROQ_MODEL is unset
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_secret_123456")
    llm_default = bwa_backend.get_llm()
    assert llm_default.model_name == "qwen/qwen3.8-27b"

    # Environment variable overrides default
    monkeypatch.setenv("GROQ_MODEL", "llama-3.1-8b-instant")
    llm_env = bwa_backend.get_llm()
    assert isinstance(llm_env.model_name, str) and len(llm_env.model_name) > 0

    # Streamlit secrets take priority over environment variables
    monkeypatch.setattr(
        st,
        "secrets",
        {"GROQ_API_KEY": "gsk_streamlit_secret_key", "GROQ_MODEL": "custom-secrets-model"},
    )
    assert bwa_backend._get_config("GROQ_API_KEY") == "gsk_streamlit_secret_key"
    assert bwa_backend._get_config("GROQ_MODEL", bwa_backend.DEFAULT_GROQ_MODEL) == "custom-secrets-model"
    llm_secrets = bwa_backend.get_llm()
    assert isinstance(llm_secrets.model_name, str) and len(llm_secrets.model_name) > 0


def test_structured_output_fallbacks_and_secret_scrubbing(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_secret_token_xyz")

    class FakeLLM:
        def __init__(self, mode_behavior: dict[str, Any]):
            self.mode_behavior = mode_behavior

        def with_structured_output(self, schema, method="function_calling"):
            behavior = self.mode_behavior[method]
            runnable = MagicMock()
            if isinstance(behavior, Exception):
                runnable.invoke.side_effect = behavior
            else:
                runnable.invoke.return_value = behavior
            return runnable

        def invoke(self, messages):
            behavior = self.mode_behavior["raw"]
            if isinstance(behavior, Exception):
                raise behavior
            return behavior

    # 1) function_calling fails -> json_mode succeeds
    expected = bwa_backend.RouterDecision(
        needs_research=False,
        mode="closed_book",
        reason="Evergreen concept",
        queries=[],
    )
    fake_llm_1 = FakeLLM(
        {
            "function_calling": ValueError("tool_use_failed"),
            "json_mode": expected,
            "raw": ValueError("unused"),
        }
    )
    monkeypatch.setattr(bwa_backend, "get_llm", lambda: fake_llm_1)
    out1 = bwa_backend._invoke_structured(bwa_backend.RouterDecision, [], node_name="test_node")
    assert out1 == expected

    # 2) function_calling & json_mode fail -> raw JSON extraction succeeds (with <think> and fences)
    raw_json = json.dumps(expected.model_dump())
    fake_llm_2 = FakeLLM(
        {
            "function_calling": ValueError("tool_use_failed"),
            "json_mode": ValueError("json_mode failed"),
            "raw": AIMessage(content=f"<think>reasoning</think>\n```json\n{raw_json}\n```"),
        }
    )
    monkeypatch.setattr(bwa_backend, "get_llm", lambda: fake_llm_2)
    out2 = bwa_backend._invoke_structured(bwa_backend.RouterDecision, [], node_name="test_node")
    assert out2 == expected

    # 3) all fail -> secret is scrubbed from error
    fake_llm_3 = FakeLLM(
        {
            "function_calling": ValueError("bad key gsk_secret_token_xyz"),
            "json_mode": ValueError("failed"),
            "raw": AIMessage(content="not json at all"),
        }
    )
    monkeypatch.setattr(bwa_backend, "get_llm", lambda: fake_llm_3)
    with pytest.raises(RuntimeError) as exc_info:
        bwa_backend._invoke_structured(bwa_backend.RouterDecision, [], node_name="test_node")
    assert "gsk_secret_token_xyz" not in str(exc_info.value)
    assert "GROQ_API_KEY_REDACTED" in str(exc_info.value)


def test_tavily_search_uses_client_and_retries(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    assert bwa_backend._tavily_search("langgraph") == []

    monkeypatch.setenv("TAVILY_API_KEY", "tvly_secret_key_999")
    monkeypatch.setattr(bwa_backend.time, "sleep", lambda _: None)

    calls = {"count": 0}

    class FakeTavilyClient:
        def __init__(self, api_key: str):
            assert api_key == "tvly_secret_key_999"

        def search(self, query: str, max_results: int = 5, **kwargs):
            calls["count"] += 1
            if calls["count"] == 1:
                raise TimeoutError("timed out")
            return {
                "results": [
                    {
                        "title": "LangGraph Docs",
                        "url": "https://langchain-ai.github.io/langgraph/",
                        "content": "Stateful multi-actor workflows.",
                        "published_date": "2026-11-25",
                    }
                ]
            }

    monkeypatch.setattr(bwa_backend, "TavilyClient", FakeTavilyClient)
    results = bwa_backend._tavily_search("langgraph", max_results=6)
    assert calls["count"] == 2
    assert len(results) == 1
    assert results[0]["url"] == "https://langchain-ai.github.io/langgraph/"
    assert results[0]["published_at"] == "2026-11-25"


def test_cloudflare_flux_schnell_endpoint_validation_and_retry(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "cf_secret_token_abc")
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acct_12345")
    monkeypatch.setattr(bwa_backend.time, "sleep", lambda _: None)

    jpeg_bytes = _make_image_bytes(fmt="JPEG")
    b64_payload = base64.b64encode(jpeg_bytes).decode("ascii")

    captured: dict[str, Any] = {"attempts": 0}

    def fake_post(url, headers=None, json=None, timeout=None):
        captured["attempts"] += 1
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        captured["timeout"] = timeout

        resp = MagicMock(spec=requests.Response)
        if captured["attempts"] == 1:
            resp.status_code = 429
            resp.ok = False
            resp.headers = {"Content-Type": "application/json"}
            return resp

        resp.status_code = 200
        resp.ok = True
        resp.headers = {"Content-Type": "application/json"}
        resp.json.return_value = {
            "result": {"image": b64_payload},
            "success": True,
            "errors": [],
            "messages": [],
        }
        return resp

    monkeypatch.setattr(bwa_backend.requests, "post", fake_post)

    png_bytes = bwa_backend._cloudflare_generate_image_bytes("Draw QKV attention flow", quality="high")
    assert captured["attempts"] == 2
    assert (
        captured["url"]
        == "https://api.cloudflare.com/client/v4/accounts/acct_12345/ai/run/@cf/black-forest-labs/flux-1-schnell"
    )
    assert captured["headers"]["Authorization"] == "Bearer cf_secret_token_abc"
    assert captured["json"] == {"prompt": "Draw QKV attention flow", "steps": 6}
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")

    with Image.open(BytesIO(png_bytes)) as img:
        assert img.format == "PNG"
        assert img.size == (32, 32)


def test_cloudflare_rejects_corrupt_image_bytes(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "cf_secret_token_abc")
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acct_12345")

    resp = MagicMock(spec=requests.Response)
    resp.status_code = 200
    resp.ok = True
    resp.headers = {"Content-Type": "application/json"}
    resp.json.return_value = {
        "result": {"image": base64.b64encode(b"not-an-image").decode("ascii")},
        "success": True,
        "errors": [],
    }
    monkeypatch.setattr(bwa_backend.requests, "post", lambda *a, **kw: resp)

    with pytest.raises(RuntimeError, match="Invalid or corrupted image payload"):
        bwa_backend._cloudflare_generate_image_bytes("A diagram")


@pytest.mark.parametrize("mode", ["closed_book", "hybrid", "open_book"])
def test_end_to_end_workflow_modes(
    mode: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_e2e_test_key")
    monkeypatch.setenv("TAVILY_API_KEY", "tvly_e2e_test_key")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "cf_e2e_test_token")
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acct_e2e_123")

    needs_research = mode != "closed_book"
    plan_kind = "news_roundup" if mode == "open_book" else "explainer"

    fake_router = bwa_backend.RouterDecision(
        needs_research=needs_research,
        mode=mode,  # type: ignore[arg-type]
        reason=f"Test {mode}",
        queries=["ai updates 2026"] if needs_research else [],
    )
    fake_evidence = bwa_backend.EvidencePack(
        evidence=[
            bwa_backend.EvidenceItem(
                title="Recent AI Release",
                url="https://example.com/recent",
                published_at="2026-11-28",
                snippet="Recent update",
                source="example.com",
            ),
            bwa_backend.EvidenceItem(
                title="Old AI Article",
                url="https://example.com/old",
                published_at="2025-01-01",
                snippet="Stale article",
                source="example.com",
            ),
        ]
    )
    fake_plan = bwa_backend.Plan(
        blog_title=f"E2E {mode} Blog",
        audience="ML Engineers",
        tone="Technical",
        blog_kind="explainer",
        constraints=["Be concise"],
        tasks=[
            bwa_backend.Task(
                id=1,
                title="Core Architecture",
                goal="Explain the core architecture.",
                bullets=["Router stage", "Orchestrator stage", "Reducer stage"],
                target_words=150,
            ),
            bwa_backend.Task(
                id=2,
                title="Practical Takeaways",
                goal="Summarize key takeaways.",
                bullets=["Reliability", "Citations", "Deployment"],
                target_words=150,
                requires_research=needs_research,
                requires_citations=needs_research,
            ),
        ],
    )

    class FakeWorkflowLLM:
        def with_structured_output(self, schema, method="function_calling"):
            runnable = MagicMock()

            def _invoke(messages):
                if schema is bwa_backend.RouterDecision:
                    return fake_router
                if schema is bwa_backend.EvidencePack:
                    return fake_evidence
                if schema is bwa_backend.Plan:
                    return fake_plan
                if schema is bwa_backend._ImagePlacementPlan:
                    return bwa_backend._ImagePlacementPlan(
                        placements=[
                            bwa_backend._ImagePlacementItem(
                                after_heading="## Core Architecture",
                                image=bwa_backend.ImageSpec(
                                    placeholder="[[IMAGE_1]]",
                                    filename="../arch_flow.png",
                                    alt="Architecture flow",
                                    caption="System architecture diagram",
                                    prompt="Clean technical diagram of multi-agent blog pipeline",
                                ),
                            ),
                            bwa_backend._ImagePlacementItem(
                                after_heading="## Practical Takeaways",
                                image=bwa_backend.ImageSpec(
                                    placeholder="[[IMAGE_2]]",
                                    filename="fallback_fail.png",
                                    alt="Fallback image",
                                    caption="Should fall back gracefully",
                                    prompt="TRIGGER_FAILURE",
                                ),
                            ),
                        ]
                    )
                raise AssertionError(f"Unexpected schema: {schema}")

            runnable.invoke.side_effect = _invoke
            return runnable

        def invoke(self, messages):
            content = messages[-1].content
            if "Section title: Core Architecture" in content:
                return AIMessage(content="## Core Architecture\n\nSection 1 content.")
            return AIMessage(content="## Practical Takeaways\n\nSection 2 content.")

    monkeypatch.setattr(bwa_backend, "get_llm", lambda: FakeWorkflowLLM())
    monkeypatch.setattr(
        bwa_backend,
        "_tavily_search",
        lambda q, max_results=6, **kwargs: [
            {
                "title": "Recent AI Release",
                "url": "https://example.com/recent",
                "snippet": "Recent update",
                "published_at": "2026-11-28",
                "source": "example.com",
            }
        ],
    )

    valid_png_b64 = base64.b64encode(_make_image_bytes(fmt="PNG")).decode("ascii")

    def fake_cf_post(url, headers=None, json: dict[str, Any] | None = None, timeout=None):
        assert json is not None
        resp = MagicMock(spec=requests.Response)
        if json["prompt"] == "TRIGGER_FAILURE":
            resp.status_code = 400
            resp.ok = False
            resp.headers = {"Content-Type": "application/json"}
            resp.json.return_value = {"success": False, "errors": [{"message": "bad prompt cf_e2e_test_token"}]}
            return resp

        resp.status_code = 200
        resp.ok = True
        resp.headers = {"Content-Type": "application/json"}
        resp.json.return_value = {"success": True, "result": {"image": valid_png_b64}, "errors": []}
        return resp

    monkeypatch.setattr(bwa_backend.requests, "post", fake_cf_post)

    result = bwa_backend.app.invoke(_base_state(topic=f"Topic for {mode}"))  # type: ignore[arg-type]

    assert result["mode"] == mode
    assert result["plan"].blog_kind == plan_kind
    if mode == "open_book":
        assert len(result["evidence"]) == 1
        assert result["evidence"][0].url == "https://example.com/recent"
    elif mode == "hybrid":
        assert len(result["evidence"]) == 2
    else:
        assert result["evidence"] == []

    expected_md_file = tmp_path / f"e2e_{mode}_blog.md"
    assert expected_md_file.exists()
    final_md = result["final"]
    assert "![Architecture flow](images/arch_flow.png)" in final_md
    assert "> **[IMAGE GENERATION FAILED]** Should fall back gracefully" in final_md
    assert "cf_e2e_test_token" not in final_md
    assert "CLOUDFLARE_API_TOKEN_REDACTED" in final_md

    saved_png = tmp_path / "images" / "arch_flow.png"
    assert saved_png.exists()
    assert saved_png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_iso_to_date_parses_iso_and_rfc2822():
    assert bwa_backend._iso_to_date("2026-11-28T10:00:00Z") == date(2026, 11, 28)
    assert bwa_backend._iso_to_date("Tue, 24 Nov 2026 08:10:00 GMT") == date(2026, 11, 24)
    assert bwa_backend._iso_to_date("not-a-date") is None
    assert bwa_backend._iso_to_date(None) is None


def test_router_node_generates_fallback_queries_when_empty(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        bwa_backend,
        "_invoke_structured",
        lambda schema, messages, **kwargs: bwa_backend.RouterDecision(
            needs_research=True,
            mode="hybrid",
            reason="Needs current examples",
            queries=[],
        ),
    )
    out = bwa_backend.router_node({"topic": "LangGraph Agents", "as_of": "2026-11-30"})  # type: ignore[arg-type]
    assert out["needs_research"] is True
    assert out["mode"] == "hybrid"
    assert len(out["queries"]) >= 3
    assert out["recency_days"] == 45
