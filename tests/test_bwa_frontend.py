from __future__ import annotations

import sys
import zipfile
from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

import bwa_backend
import bwa_frontend


def _png_bytes() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (24, 24), color=(15, 90, 180)).save(buf, format="PNG")
    return buf.getvalue()


def test_streamlit_frontend_full_flow_and_past_blogs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)

    images_dir = tmp_path / "images"
    images_dir.mkdir()
    (images_dir / "langgraph_flow.png").write_bytes(_png_bytes())
    (tmp_path / "sample_past_blog.md").write_text(
        "# Sample Past Blog\n\n## Intro\n\nLoaded from disk.\n",
        encoding="utf-8",
    )

    plan = bwa_backend.Plan(
        blog_title="Testing LangGraph UI",
        audience="Developers",
        tone="Practical",
        blog_kind="tutorial",
        tasks=[
            bwa_backend.Task(
                id=1,
                title="Overview",
                goal="Introduce the workflow.",
                bullets=["Router", "Research", "Reducer"],
                target_words=150,
            )
        ],
    )
    evidence = [
        bwa_backend.EvidenceItem(
            title="LangGraph Official Docs",
            url="https://langchain-ai.github.io/langgraph/",
            published_at="2026-11-28",
            snippet="Stateful multi-agent graphs.",
            source="langchain-ai.github.io",
        )
    ]
    image_specs = [
        bwa_backend.ImageSpec(
            placeholder="[[IMAGE_1]]",
            filename="langgraph_flow.png",
            alt="LangGraph flow",
            caption="LangGraph workflow architecture",
            prompt="Diagram of LangGraph workflow",
        ).model_dump()
    ]
    final_md = (
        "# Testing LangGraph UI\n\n"
        "## Overview\n\n"
        "![LangGraph flow](images/langgraph_flow.png)\n"
        "*LangGraph workflow architecture*\n\n"
        "See [LangGraph Official Docs](https://langchain-ai.github.io/langgraph/).\n"
    )

    final_state = {
        "topic": "LangGraph UI",
        "mode": "hybrid",
        "needs_research": True,
        "queries": ["langgraph tutorial"],
        "evidence": evidence,
        "plan": plan,
        "as_of": "2026-11-30",
        "recency_days": 45,
        "sections": [(1, "## Overview\n\nBody")],
        "merged_md": "# Testing LangGraph UI\n\n## Overview\n\nBody\n",
        "md_with_placeholders": "# Testing LangGraph UI\n\n[[IMAGE_1]]\n",
        "image_specs": image_specs,
        "final": final_md,
    }

    fake_graph = MagicMock()
    fake_graph.stream.return_value = [
        ("updates", {"router": {"mode": "hybrid", "needs_research": True, "queries": ["langgraph tutorial"]}}),
        ("values", final_state),
    ]
    monkeypatch.setattr(bwa_backend, "app", fake_graph)

    frontend_path = Path(__file__).resolve().parents[1] / "bwa_frontend.py"
    at = AppTest.from_file(str(frontend_path), default_timeout=20)
    at.run()

    # 1. Verify BlogStudio AI landing page structure & accessibility/responsive hooks
    assert not at.exception
    assert at.session_state["workspace_open"] is False
    assert len(at.tabs) == 0

    html_dump = " ".join(getattr(node, "body", "") for node in at.get("html"))
    assert "BlogStudio AI" in html_dump
    assert "Think it. Research it. Publish it." in html_dump
    assert "Features" in html_dump
    assert "Workflow" in html_dump
    assert "How It Works" in html_dump
    assert "Cloudflare Workers AI" in html_dump
    assert "Designed &amp; Developed by Uday Prakash Rastogi" in html_dump
    assert "@media (max-width: 640px)" in html_dump
    assert "@media (prefers-reduced-motion: reduce)" in html_dump

    # 2. Enter Writing Studio via hero CTA (and verify nav/footer CTAs exist)
    button_keys = {b.key for b in at.button}
    assert {"nav_get_started", "hero_get_started", "footer_get_started"}.issubset(button_keys)
    at.button(key="hero_get_started").click().run()

    assert not at.exception
    assert bool(at.session_state["workspace_open"])
    assert at.title[0].value == "Blog Writing Agent"
    assert len(at.tabs) == 5

    # 3. Run full generation workflow in Writing Studio
    at.sidebar.text_area[0].set_value("LangGraph Stateful Multi-Agent Systems")
    at.sidebar.button[0].click().run()

    assert not at.exception
    assert not at.error
    assert at.session_state["last_out"]["mode"] == "hybrid"
    assert len(at.dataframe) >= 2

    md_values = " ".join(m.value for m in at.markdown)
    assert "Testing LangGraph UI" in md_values
    assert "LangGraph Official Docs" in md_values

    bundle_bytes = bwa_frontend.bundle_zip(final_md, "testing_langgraph_ui.md", images_dir)
    with zipfile.ZipFile(BytesIO(bundle_bytes), "r") as zf:
        names = set(zf.namelist())
        assert "testing_langgraph_ui.md" in names
        assert any(n.endswith("langgraph_flow.png") for n in names)

    img_zip_bytes = bwa_frontend.images_zip(images_dir)
    assert img_zip_bytes is not None
    with zipfile.ZipFile(BytesIO(img_zip_bytes), "r") as zf:
        assert any(n.endswith("langgraph_flow.png") for n in zf.namelist())

    # 4. Load a past blog from sidebar
    at.sidebar.button[1].click().run()
    assert not at.exception
    assert "Sample Past Blog" in " ".join(m.value for m in at.markdown)

    # 5. Navigate back to Landing page cleanly
    at.button(key="back_to_landing").click().run()
    assert not at.exception
    assert at.session_state["workspace_open"] is False
    assert len(at.tabs) == 0


def test_landing_nav_and_footer_ctas_open_workspace(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.chdir(tmp_path)
    frontend_path = Path(__file__).resolve().parents[1] / "bwa_frontend.py"

    for cta_key in ("nav_get_started", "footer_get_started"):
        at = AppTest.from_file(str(frontend_path), default_timeout=20)
        at.run()
        assert at.session_state["workspace_open"] is False
        at.button(key=cta_key).click().run()
        assert not at.exception
        assert bool(at.session_state["workspace_open"])
        assert len(at.tabs) == 5
