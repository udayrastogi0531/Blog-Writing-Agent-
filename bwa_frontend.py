from __future__ import annotations

import json
import re
import zipfile
from datetime import date
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import pandas as pd
import streamlit as st

# -----------------------------
# Import your compiled LangGraph app
# -----------------------------
from bwa_backend import app

GITHUB_PROFILE_URL = "https://github.com/udayrastogi0531"
GITHUB_REPO_URL = "https://github.com/udayrastogi0531/Blog-Writing-Agent-"


# -----------------------------
# Helpers
# -----------------------------
def safe_slug(title: str) -> str:
    s = title.strip().lower()
    s = re.sub(r"[^a-z0-9 _-]+", "", s)
    s = re.sub(r"\s+", "_", s).strip("_")
    return s or "blog"


def bundle_zip(md_text: str, md_filename: str, images_dir: Path) -> bytes:
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr(md_filename, md_text.encode("utf-8"))

        if images_dir.exists() and images_dir.is_dir():
            for p in images_dir.rglob("*"):
                if p.is_file():
                    z.write(p, arcname=str(p))
    return buf.getvalue()


def images_zip(images_dir: Path) -> Optional[bytes]:
    if not images_dir.exists() or not images_dir.is_dir():
        return None
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in images_dir.rglob("*"):
            if p.is_file():
                z.write(p, arcname=str(p))
    return buf.getvalue()


def try_stream(graph_app, inputs: Dict[str, Any]) -> Iterator[Tuple[str, Any]]:
    """
    Stream graph progress in a single pass if available; else invoke once.
    Yields ("updates"/"values"/"final", payload).
    """
    yielded = False
    try:
        last_values: Optional[Dict[str, Any]] = None
        for mode, chunk in graph_app.stream(inputs, stream_mode=["updates", "values"]):
            yielded = True
            if mode == "updates":
                yield ("updates", chunk)
            elif mode == "values":
                last_values = chunk
                yield ("values", chunk)
        if last_values is not None:
            yield ("final", last_values)
            return
    except (TypeError, ValueError, NotImplementedError):
        if yielded:
            raise

    try:
        last_values = None
        for step in graph_app.stream(inputs, stream_mode="values"):
            yielded = True
            last_values = step
            yield ("values", step)
        if last_values is not None:
            yield ("final", last_values)
            return
    except (TypeError, ValueError, NotImplementedError):
        if yielded:
            raise

    out = graph_app.invoke(inputs)
    yield ("final", out)


def extract_latest_state(current_state: Dict[str, Any], step_payload: Any) -> Dict[str, Any]:
    if isinstance(step_payload, dict):
        if len(step_payload) == 1 and isinstance(next(iter(step_payload.values())), dict):
            inner = next(iter(step_payload.values()))
            current_state.update(inner)
        else:
            current_state.update(step_payload)
    return current_state


# -----------------------------
# Markdown renderer that supports local images
# -----------------------------
_MD_IMG_RE = re.compile(r"!\[(?P<alt>[^\]]*)\]\((?P<src>[^)]+)\)")
_CAPTION_LINE_RE = re.compile(r"^\*(?P<cap>.+)\*$")


def _resolve_image_path(src: str) -> Path:
    src = src.strip().lstrip("./")
    return Path(src).resolve()


def render_markdown_with_local_images(md: str):
    matches = list(_MD_IMG_RE.finditer(md))
    if not matches:
        st.markdown(md, unsafe_allow_html=False)
        return

    parts: List[Tuple[str, str]] = []
    last = 0
    for m in matches:
        before = md[last : m.start()]
        if before:
            parts.append(("md", before))

        alt = (m.group("alt") or "").strip()
        src = (m.group("src") or "").strip()
        parts.append(("img", f"{alt}|||{src}"))
        last = m.end()

    tail = md[last:]
    if tail:
        parts.append(("md", tail))

    i = 0
    while i < len(parts):
        kind, payload = parts[i]

        if kind == "md":
            st.markdown(payload, unsafe_allow_html=False)
            i += 1
            continue

        alt, src = payload.split("|||", 1)

        caption = None
        if i + 1 < len(parts) and parts[i + 1][0] == "md":
            nxt = parts[i + 1][1].lstrip()
            if nxt.strip():
                first_line = nxt.splitlines()[0].strip()
                mcap = _CAPTION_LINE_RE.match(first_line)
                if mcap:
                    caption = mcap.group("cap").strip()
                    rest = "\n".join(nxt.splitlines()[1:])
                    parts[i + 1] = ("md", rest)

        if src.startswith("http://") or src.startswith("https://"):
            st.image(src, caption=caption or (alt or None), width="stretch")
        else:
            img_path = _resolve_image_path(src)
            if img_path.exists():
                st.image(str(img_path), caption=caption or (alt or None), width="stretch")
            else:
                st.warning(f"Image not found: `{src}` (looked for `{img_path}`)")

        i += 1


# -----------------------------
# Past blogs helpers
# -----------------------------
def list_past_blogs() -> List[Path]:
    """
    Returns .md files in current working directory, newest first.
    Filters out obvious non-blog markdown files if needed.
    """
    cwd = Path(".")
    files = [p for p in cwd.glob("*.md") if p.is_file() and p.name.upper() != "README.MD"]
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return files


def read_md_file(p: Path) -> str:
    return p.read_text(encoding="utf-8", errors="replace")


def extract_title_from_md(md: str, fallback: str) -> str:
    """
    Use first '# ' heading as title if present.
    """
    for line in md.splitlines():
        if line.startswith("# "):
            t = line[2:].strip()
            return t or fallback
    return fallback


# -----------------------------
# Styling & Landing Page HTML
# -----------------------------
SHARED_THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {
  --bs-bg: #05070e;
  --bs-surface: rgba(12, 16, 30, 0.74);
  --bs-surface-solid: #0b0f1d;
  --bs-border: rgba(255, 255, 255, 0.085);
  --bs-border-bright: rgba(139, 92, 246, 0.42);
  --bs-ink: #f3f5fa;
  --bs-muted: #94a3b8;
  --bs-subtle: #64748b;
  --bs-violet: #8b5cf6;
  --bs-indigo: #6366f1;
  --bs-cyan: #22d3ee;
}

html, body, [class*="css"] {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
  scroll-behavior: smooth;
}

h1, h2, h3, .bs-display {
  font-family: 'Space Grotesk', 'Inter', sans-serif !important;
  letter-spacing: -0.03em;
}

code, pre, .bs-mono {
  font-family: 'JetBrains Mono', monospace !important;
}

.stApp {
  background-color: var(--bs-bg);
  background-image:
    radial-gradient(ellipse 75% 45% at 15% -5%, rgba(124, 58, 237, 0.22), transparent 65%),
    radial-gradient(ellipse 65% 40% at 85% 5%, rgba(34, 211, 238, 0.12), transparent 60%),
    radial-gradient(ellipse 60% 40% at 50% 100%, rgba(79, 70, 229, 0.14), transparent 70%);
  color: var(--bs-ink);
}

[data-testid="stHeader"] {
  background: transparent;
}

.block-container {
  max-width: 1220px;
  padding-top: 1.25rem;
  padding-bottom: 3rem;
}

[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #090d1a 0%, #060913 100%);
  border-right: 1px solid var(--bs-border);
}

/* Primary & Secondary Streamlit Buttons */
.stButton > button,
.stDownloadButton > button,
.stLinkButton > a {
  border-radius: 10px !important;
  font-weight: 600 !important;
  font-size: 0.92rem !important;
  padding: 0.6rem 1.1rem !important;
  transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease, background 0.2s ease !important;
}

.stButton > button[kind="primary"] {
  background: linear-gradient(135deg, #7c3aed 0%, #4f46e5 55%, #0891b2 100%) !important;
  border: 1px solid rgba(167, 139, 250, 0.45) !important;
  color: #ffffff !important;
  box-shadow: 0 0 0 1px rgba(124, 58, 237, 0.2), 0 10px 28px -6px rgba(124, 58, 237, 0.55) !important;
}

.stButton > button[kind="primary"]:hover {
  transform: translateY(-2px);
  border-color: rgba(34, 211, 238, 0.65) !important;
  box-shadow: 0 0 0 1px rgba(34, 211, 238, 0.35), 0 14px 34px -6px rgba(124, 58, 237, 0.72) !important;
}

.stButton > button[kind="secondary"],
.stLinkButton > a {
  background: rgba(15, 23, 42, 0.72) !important;
  border: 1px solid var(--bs-border) !important;
  color: #e2e8f0 !important;
}

.stButton > button[kind="secondary"]:hover,
.stLinkButton > a:hover {
  transform: translateY(-2px);
  border-color: var(--bs-border-bright) !important;
  background: rgba(30, 41, 59, 0.8) !important;
}

.stTextArea textarea,
.stTextInput input,
.stDateInput input {
  background: #0b1020 !important;
  border: 1px solid var(--bs-border) !important;
  border-radius: 10px !important;
  color: var(--bs-ink) !important;
}

[data-testid="stTabs"] button {
  font-weight: 600;
}

/* ---------- Landing Page Backdrop (Aurora + Grid + Particles) ---------- */
.bs-backdrop {
  position: fixed;
  inset: 0;
  z-index: 0;
  pointer-events: none;
  overflow: hidden;
}

.bs-grid {
  position: absolute;
  inset: 0;
  background-image:
    linear-gradient(to right, rgba(148, 163, 184, 0.055) 1px, transparent 1px),
    linear-gradient(to bottom, rgba(148, 163, 184, 0.055) 1px, transparent 1px);
  background-size: 48px 48px;
  mask-image: radial-gradient(ellipse 80% 65% at 50% 18%, #000 35%, transparent 100%);
  -webkit-mask-image: radial-gradient(ellipse 80% 65% at 50% 18%, #000 35%, transparent 100%);
}

.bs-aurora {
  position: absolute;
  border-radius: 999px;
  filter: blur(90px);
  opacity: 0.42;
}

.bs-aurora-1 {
  width: 560px;
  height: 360px;
  top: -120px;
  left: -80px;
  background: radial-gradient(circle, rgba(124, 58, 237, 0.6), rgba(79, 70, 229, 0.15) 70%);
  animation: bs-aurora-a 16s ease-in-out infinite alternate;
}

.bs-aurora-2 {
  width: 520px;
  height: 340px;
  top: 40px;
  right: -120px;
  background: radial-gradient(circle, rgba(6, 182, 212, 0.42), rgba(99, 102, 241, 0.12) 70%);
  animation: bs-aurora-b 18s ease-in-out infinite alternate;
}

.bs-particle {
  position: absolute;
  width: 4px;
  height: 4px;
  border-radius: 50%;
  background: #a78bfa;
  box-shadow: 0 0 10px rgba(167, 139, 250, 0.85), 0 0 18px rgba(34, 211, 238, 0.45);
  animation: bs-float-particle 11s ease-in-out infinite;
}

.bs-p1 { top: 14%; left: 16%; animation-delay: 0s; }
.bs-p2 { top: 22%; left: 78%; background: #22d3ee; animation-delay: -2.4s; animation-duration: 13s; }
.bs-p3 { top: 44%; left: 10%; animation-delay: -5.1s; animation-duration: 14s; }
.bs-p4 { top: 38%; left: 88%; background: #818cf8; animation-delay: -3.2s; animation-duration: 12s; }
.bs-p5 { top: 68%; left: 24%; background: #22d3ee; animation-delay: -6.7s; animation-duration: 15s; }
.bs-p6 { top: 74%; left: 72%; animation-delay: -1.5s; animation-duration: 10s; }

/* ---------- Navbar ---------- */
.bs-nav {
  position: relative;
  z-index: 2;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 1.25rem;
  padding: 0.72rem 1.15rem;
  border-radius: 14px;
  background: rgba(10, 14, 26, 0.78);
  border: 1px solid var(--bs-border);
  backdrop-filter: blur(16px);
  -webkit-backdrop-filter: blur(16px);
}

.bs-brand {
  display: inline-flex;
  align-items: center;
  gap: 0.65rem;
  text-decoration: none;
  color: #f8fafc;
  font-family: 'Space Grotesk', sans-serif;
  font-weight: 700;
  font-size: 1.05rem;
  letter-spacing: -0.02em;
}

.bs-brand-badge {
  font-size: 0.66rem;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  padding: 0.16rem 0.45rem;
  border-radius: 999px;
  background: rgba(139, 92, 246, 0.16);
  border: 1px solid rgba(139, 92, 246, 0.35);
  color: #c4b5fd;
}

.bs-nav-links {
  display: flex;
  align-items: center;
  gap: 1.45rem;
  flex-wrap: wrap;
}

.bs-nav-links a {
  color: #94a3b8;
  text-decoration: none;
  font-size: 0.88rem;
  font-weight: 500;
  transition: color 0.18s ease;
}

.bs-nav-links a:hover {
  color: #f8fafc;
}

/* ---------- Hero ---------- */
.bs-hero {
  position: relative;
  z-index: 2;
  text-align: center;
  padding: 2.75rem 1rem 1.4rem;
  max-width: 880px;
  margin: 0 auto;
}

.bs-eyebrow {
  display: inline-flex;
  align-items: center;
  gap: 0.55rem;
  padding: 0.36rem 0.88rem;
  border-radius: 999px;
  background: rgba(17, 24, 39, 0.78);
  border: 1px solid rgba(139, 92, 246, 0.34);
  color: #cbd5e1;
  font-size: 0.78rem;
  font-weight: 600;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  margin-bottom: 1.25rem;
  animation: bs-fade-up 0.6s ease both;
}

.bs-eyebrow-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: #22d3ee;
  box-shadow: 0 0 10px #22d3ee;
  animation: bs-ping 2.2s ease-in-out infinite;
}

.bs-hero-title {
  font-family: 'Space Grotesk', sans-serif;
  font-weight: 700;
  font-size: clamp(2.45rem, 5.5vw, 4.35rem);
  line-height: 1.05;
  letter-spacing: -0.045em;
  color: #f8fafc;
  margin: 0 0 0.7rem;
  animation: bs-fade-up 0.65s ease 0.08s both;
}

.bs-gradient-text {
  background: linear-gradient(92deg, #ffffff 0%, #c4b5fd 30%, #818cf8 55%, #22d3ee 80%, #ffffff 100%);
  background-size: 220% auto;
  -webkit-background-clip: text;
  background-clip: text;
  color: transparent;
  animation: bs-gradient-flow 7s linear infinite;
}

.bs-hero-tagline {
  font-family: 'Space Grotesk', sans-serif;
  font-size: clamp(1.05rem, 1.8vw, 1.28rem);
  font-weight: 600;
  letter-spacing: -0.01em;
  color: #a5b4fc;
  margin: 0 0 0.9rem;
  animation: bs-fade-up 0.65s ease 0.14s both;
}

.bs-hero-sub {
  max-width: 650px;
  margin: 0 auto 0.35rem;
  color: var(--bs-muted);
  font-size: 1.02rem;
  line-height: 1.65;
  animation: bs-fade-up 0.65s ease 0.2s both;
}

/* ---------- Section Headings ---------- */
.bs-section {
  position: relative;
  z-index: 2;
  margin-top: 3.6rem;
}

.bs-section-head {
  text-align: center;
  max-width: 680px;
  margin: 0 auto 1.9rem;
}

.bs-kicker {
  display: inline-block;
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: var(--bs-cyan);
  margin-bottom: 0.45rem;
}

.bs-section-title {
  font-family: 'Space Grotesk', sans-serif;
  font-size: clamp(1.65rem, 3vw, 2.3rem);
  font-weight: 700;
  letter-spacing: -0.035em;
  color: #f8fafc;
  margin: 0 0 0.55rem;
}

.bs-section-desc {
  color: var(--bs-muted);
  font-size: 0.97rem;
  line-height: 1.6;
  margin: 0;
}

/* ---------- Workflow Diagram ---------- */
.bs-workflow-shell {
  padding: 1.6rem;
  border-radius: 20px;
  background: linear-gradient(180deg, rgba(13, 18, 34, 0.86), rgba(8, 12, 23, 0.92));
  border: 1px solid var(--bs-border);
  box-shadow: 0 24px 64px -18px rgba(0, 0, 0, 0.7), inset 0 1px 0 rgba(255, 255, 255, 0.06);
  animation: bs-fade-up 0.7s ease 0.25s both;
}

.bs-workflow-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding-bottom: 1rem;
  margin-bottom: 1.35rem;
  border-bottom: 1px solid var(--bs-border);
  font-size: 0.78rem;
  color: var(--bs-muted);
}

.bs-workflow-dots {
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
}

.bs-workflow-dots span {
  width: 9px;
  height: 9px;
  border-radius: 50%;
  background: rgba(148, 163, 184, 0.3);
}

.bs-pipeline {
  display: grid;
  grid-template-columns: 1fr 48px 1fr 48px 1fr 48px 1fr;
  align-items: center;
  gap: 0;
}

.bs-agent-node {
  position: relative;
  padding: 1.15rem;
  border-radius: 14px;
  background: rgba(15, 23, 42, 0.74);
  border: 1px solid rgba(148, 163, 184, 0.14);
  transition: transform 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease;
}

.bs-agent-node:hover {
  transform: translateY(-4px);
  border-color: rgba(139, 92, 246, 0.52);
  box-shadow: 0 16px 36px -12px rgba(124, 58, 237, 0.35);
}

.bs-node-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 0.75rem;
}

.bs-node-icon {
  width: 36px;
  height: 36px;
  border-radius: 10px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  background: rgba(124, 58, 237, 0.16);
  border: 1px solid rgba(139, 92, 246, 0.35);
  color: #c4b5fd;
}

.bs-node-icon.cyan {
  background: rgba(6, 182, 212, 0.14);
  border-color: rgba(34, 211, 238, 0.35);
  color: #67e8f9;
}

.bs-node-icon.indigo {
  background: rgba(99, 102, 241, 0.16);
  border-color: rgba(129, 140, 248, 0.35);
  color: #a5b4fc;
}

.bs-node-step {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.7rem;
  color: var(--bs-subtle);
}

.bs-node-title {
  font-family: 'Space Grotesk', sans-serif;
  font-size: 0.98rem;
  font-weight: 600;
  color: #f8fafc;
  margin: 0 0 0.25rem;
}

.bs-node-provider {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.72rem;
  color: #a5b4fc;
  margin-bottom: 0.45rem;
}

.bs-node-desc {
  font-size: 0.81rem;
  color: var(--bs-muted);
  line-height: 1.48;
  margin: 0;
}

/* Glowing Animated Connectors */
.bs-connector {
  position: relative;
  height: 2px;
  width: 100%;
  background: linear-gradient(90deg, rgba(139, 92, 246, 0.25), rgba(34, 211, 238, 0.55), rgba(139, 92, 246, 0.25));
  overflow: visible;
}

.bs-connector::after {
  content: '';
  position: absolute;
  top: 50%;
  left: 0;
  width: 10px;
  height: 10px;
  border-radius: 50%;
  transform: translateY(-50%);
  background: #22d3ee;
  box-shadow: 0 0 12px #22d3ee, 0 0 22px #8b5cf6;
  animation: bs-pulse-x 2.2s linear infinite;
}

.bs-conn-2::after { animation-delay: 0.7s; }
.bs-conn-3::after { animation-delay: 1.4s; }

/* ---------- Bento Feature Grid ---------- */
.bs-bento {
  display: grid;
  grid-template-columns: repeat(12, minmax(0, 1fr));
  gap: 1rem;
}

.bs-card {
  position: relative;
  padding: 1.4rem;
  border-radius: 16px;
  background: var(--bs-surface);
  border: 1px solid var(--bs-border);
  backdrop-filter: blur(14px);
  -webkit-backdrop-filter: blur(14px);
  transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
  overflow: hidden;
}

.bs-card::before {
  content: '';
  position: absolute;
  inset: 0 0 auto 0;
  height: 1px;
  background: linear-gradient(90deg, transparent, rgba(139, 92, 246, 0.45), rgba(34, 211, 238, 0.45), transparent);
  opacity: 0.45;
}

.bs-card:hover {
  transform: translateY(-4px);
  border-color: var(--bs-border-bright);
  box-shadow: 0 18px 42px -16px rgba(124, 58, 237, 0.35);
}

.bs-span-7 { grid-column: span 7; }
.bs-span-6 { grid-column: span 6; }
.bs-span-5 { grid-column: span 5; }

.bs-card-icon {
  width: 40px;
  height: 40px;
  border-radius: 10px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  background: rgba(139, 92, 246, 0.14);
  border: 1px solid rgba(139, 92, 246, 0.32);
  color: #c4b5fd;
  margin-bottom: 0.95rem;
}

.bs-card h3 {
  font-size: 1.08rem;
  font-weight: 600;
  color: #f8fafc;
  margin: 0 0 0.45rem;
}

.bs-card p {
  font-size: 0.89rem;
  color: var(--bs-muted);
  line-height: 1.58;
  margin: 0;
}

.bs-chip-row {
  display: flex;
  flex-wrap: wrap;
  gap: 0.45rem;
  margin-top: 0.9rem;
}

.bs-chip {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.72rem;
  padding: 0.24rem 0.55rem;
  border-radius: 6px;
  background: rgba(15, 23, 42, 0.9);
  border: 1px solid rgba(148, 163, 184, 0.18);
  color: #cbd5e1;
}

/* ---------- How It Works ---------- */
.bs-steps {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 1rem;
}

.bs-step-card {
  padding: 1.3rem;
  border-radius: 14px;
  background: rgba(11, 15, 29, 0.82);
  border: 1px solid var(--bs-border);
  transition: border-color 0.2s ease, transform 0.2s ease;
}

.bs-step-card:hover {
  transform: translateY(-3px);
  border-color: rgba(34, 211, 238, 0.38);
}

.bs-step-num {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.75rem;
  font-weight: 600;
  color: var(--bs-cyan);
  margin-bottom: 0.6rem;
}

.bs-step-card h4 {
  font-family: 'Space Grotesk', sans-serif;
  font-size: 0.98rem;
  font-weight: 600;
  color: #f8fafc;
  margin: 0 0 0.4rem;
}

.bs-step-card p {
  font-size: 0.85rem;
  color: var(--bs-muted);
  line-height: 1.52;
  margin: 0;
}

/* ---------- Tech Stack ---------- */
.bs-stack-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 1rem;
}

.bs-stack-card {
  padding: 1.25rem;
  border-radius: 14px;
  background: rgba(12, 16, 30, 0.7);
  border: 1px solid var(--bs-border);
  transition: border-color 0.2s ease, transform 0.2s ease;
}

.bs-stack-card:hover {
  transform: translateY(-3px);
  border-color: rgba(139, 92, 246, 0.45);
}

.bs-stack-head {
  display: flex;
  align-items: center;
  gap: 0.65rem;
  margin-bottom: 0.55rem;
  color: #f8fafc;
  font-family: 'Space Grotesk', sans-serif;
  font-weight: 600;
  font-size: 0.98rem;
}

.bs-stack-card p {
  font-size: 0.84rem;
  color: var(--bs-muted);
  line-height: 1.5;
  margin: 0;
}

/* ---------- CTA Panel & Footer ---------- */
.bs-cta-panel {
  position: relative;
  z-index: 2;
  margin-top: 3.8rem;
  padding: 2.3rem 1.6rem;
  border-radius: 20px;
  text-align: center;
  background: linear-gradient(135deg, rgba(124, 58, 237, 0.18), rgba(15, 23, 42, 0.88) 55%, rgba(6, 182, 212, 0.14));
  border: 1px solid rgba(139, 92, 246, 0.34);
  box-shadow: 0 24px 64px -20px rgba(124, 58, 237, 0.35);
}

.bs-cta-panel h2 {
  font-size: clamp(1.5rem, 2.8vw, 2.1rem);
  color: #f8fafc;
  margin: 0 0 0.5rem;
}

.bs-cta-panel p {
  color: var(--bs-muted);
  max-width: 560px;
  margin: 0 auto 0.4rem;
  font-size: 0.95rem;
}

.bs-footer {
  position: relative;
  z-index: 2;
  margin-top: 2.8rem;
  padding: 1.35rem 0 0.5rem;
  border-top: 1px solid var(--bs-border);
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 0.8rem;
  font-size: 0.84rem;
  color: var(--bs-muted);
}

.bs-footer-links {
  display: inline-flex;
  align-items: center;
  gap: 1.25rem;
}

.bs-footer-links a {
  color: #cbd5e1;
  text-decoration: none;
  transition: color 0.18s ease;
}

.bs-footer-links a:hover {
  color: var(--bs-cyan);
}

/* ---------- Animations ---------- */
@keyframes bs-aurora-a {
  0% { transform: translate(0, 0) scale(1); }
  100% { transform: translate(65px, 35px) scale(1.12); }
}

@keyframes bs-aurora-b {
  0% { transform: translate(0, 0) scale(1); }
  100% { transform: translate(-55px, 45px) scale(1.08); }
}

@keyframes bs-float-particle {
  0%, 100% { transform: translateY(0px) scale(1); opacity: 0.35; }
  50% { transform: translateY(-18px) scale(1.25); opacity: 0.9; }
}

@keyframes bs-gradient-flow {
  0% { background-position: 0% center; }
  100% { background-position: 220% center; }
}

@keyframes bs-fade-up {
  from { opacity: 0; transform: translateY(14px); }
  to { opacity: 1; transform: translateY(0); }
}

@keyframes bs-ping {
  0%, 100% { transform: scale(1); opacity: 1; }
  50% { transform: scale(1.45); opacity: 0.55; }
}

@keyframes bs-pulse-x {
  0% { left: 0%; opacity: 0; }
  15% { opacity: 1; }
  85% { opacity: 1; }
  100% { left: calc(100% - 10px); opacity: 0; }
}

@keyframes bs-pulse-y {
  0% { top: 0%; opacity: 0; }
  15% { opacity: 1; }
  85% { opacity: 1; }
  100% { top: calc(100% - 10px); opacity: 0; }
}

/* ---------- Tablet Responsive (<= 1024px) ---------- */
@media (max-width: 1024px) {
  .bs-pipeline {
    grid-template-columns: 1fr 32px 1fr;
    row-gap: 1rem;
  }
  .bs-conn-2 {
    display: none;
  }
  .bs-span-7, .bs-span-6, .bs-span-5 {
    grid-column: span 6;
  }
  .bs-steps, .bs-stack-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}

/* ---------- Mobile Responsive (<= 640px) ---------- */
@media (max-width: 640px) {
  .block-container {
    padding-left: 0.9rem;
    padding-right: 0.9rem;
    padding-top: 0.85rem;
  }
  .bs-nav {
    flex-direction: column;
    align-items: flex-start;
    gap: 0.75rem;
  }
  .bs-nav-links {
    gap: 1rem;
  }
  .bs-hero {
    padding: 1.8rem 0.25rem 1rem;
  }
  .bs-pipeline {
    grid-template-columns: 1fr;
    gap: 0;
  }
  .bs-connector, .bs-conn-2 {
    display: block;
    width: 2px;
    height: 30px;
    margin: 0 auto;
    background: linear-gradient(180deg, rgba(139, 92, 246, 0.25), rgba(34, 211, 238, 0.6), rgba(139, 92, 246, 0.25));
  }
  .bs-connector::after {
    top: 0;
    left: 50%;
    transform: translateX(-50%);
    animation: bs-pulse-y 2s linear infinite;
  }
  .bs-span-7, .bs-span-6, .bs-span-5 {
    grid-column: span 12;
  }
  .bs-steps, .bs-stack-grid {
    grid-template-columns: 1fr;
  }
  .bs-footer {
    flex-direction: column;
    align-items: flex-start;
  }
}

/* ---------- Reduced Motion Accessibility ---------- */
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {
    animation: none !important;
    transition: none !important;
  }
}
</style>
"""

LANDING_BACKDROP_AND_NAV_HTML = f"""
<div class="bs-backdrop" aria-hidden="true">
  <div class="bs-grid"></div>
  <div class="bs-aurora bs-aurora-1"></div>
  <div class="bs-aurora bs-aurora-2"></div>
  <span class="bs-particle bs-p1"></span>
  <span class="bs-particle bs-p2"></span>
  <span class="bs-particle bs-p3"></span>
  <span class="bs-particle bs-p4"></span>
  <span class="bs-particle bs-p5"></span>
  <span class="bs-particle bs-p6"></span>
</div>

<nav class="bs-nav" aria-label="Primary navigation">
  <a class="bs-brand" href="#top">
    <svg width="26" height="26" viewBox="0 0 28 28" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
      <rect x="1" y="1" width="26" height="26" rx="8" fill="url(#bsLogoBg)" stroke="rgba(167,139,250,0.45)" stroke-width="1.2"/>
      <path d="M8.5 14.5L13 8.5L14.8 12.8L19.5 13.5L14.5 19.5L12.8 15.2L8.5 14.5Z" fill="#F8FAFC"/>
      <defs>
        <linearGradient id="bsLogoBg" x1="2" y1="2" x2="26" y2="26" gradientUnits="userSpaceOnUse">
          <stop stop-color="#7C3AED"/>
          <stop offset="0.55" stop-color="#4F46E5"/>
          <stop offset="1" stop-color="#06B6D4"/>
        </linearGradient>
      </defs>
    </svg>
    <span>BlogStudio AI</span>
    <span class="bs-brand-badge">Studio</span>
  </a>
  <div class="bs-nav-links">
    <a href="#features">Features</a>
    <a href="#workflow">Workflow</a>
    <a href="#how-it-works">How It Works</a>
    <a href="{GITHUB_REPO_URL}" target="_blank" rel="noopener noreferrer">GitHub</a>
  </div>
</nav>
"""

LANDING_HERO_HTML = """
<section id="top" class="bs-hero">
  <div class="bs-eyebrow">
    <span class="bs-eyebrow-dot" aria-hidden="true"></span>
    <span>LangGraph Multi-Agent Publishing Engine</span>
  </div>
  <h1 class="bs-hero-title">
    Write technical blogs<br>
    <span class="bs-gradient-text">with autonomous precision.</span>
  </h1>
  <p class="bs-hero-tagline">Think it. Research it. Publish it.</p>
  <p class="bs-hero-sub">
    BlogStudio AI routes every topic through live Tavily web research, Groq-powered structured planning, parallel section drafting, and Cloudflare FLUX Schnell diagram generation.
  </p>
</section>
"""

LANDING_SECTIONS_HTML = """
<section id="workflow" class="bs-section">
  <div class="bs-section-head">
    <span class="bs-kicker">Agent Architecture</span>
    <h2 class="bs-section-title">Four specialized agents. One deterministic pipeline.</h2>
    <p class="bs-section-desc">Each stage validates typed schemas and passes verified context forward from live search to final Markdown and PNG export.</p>
  </div>

  <div class="bs-workflow-shell">
    <div class="bs-workflow-bar">
      <div class="bs-workflow-dots" aria-hidden="true"><span></span><span></span><span></span></div>
      <span class="bs-mono">Router -> Research -> Orchestrator -> Workers -> ReducerWithImages</span>
    </div>

    <div class="bs-pipeline">
      <div class="bs-agent-node">
        <div class="bs-node-top">
          <span class="bs-node-icon cyan" aria-hidden="true">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/></svg>
          </span>
          <span class="bs-node-step">01</span>
        </div>
        <h3 class="bs-node-title">Research</h3>
        <div class="bs-node-provider">TavilyClient</div>
        <p class="bs-node-desc">Queries live web &amp; news indexes, deduplicates URLs, and enforces recency windows.</p>
      </div>

      <div class="bs-connector bs-conn-1" aria-hidden="true"></div>

      <div class="bs-agent-node">
        <div class="bs-node-top">
          <span class="bs-node-icon" aria-hidden="true">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="8.5" y="14" width="7" height="7" rx="1.5"/><path d="M6.5 10v2h11v-2M12 12v2"/></svg>
          </span>
          <span class="bs-node-step">02</span>
        </div>
        <h3 class="bs-node-title">Planning</h3>
        <div class="bs-node-provider">Groq Orchestrator</div>
        <p class="bs-node-desc">Produces a typed Pydantic outline with section goals, bullets, word budgets, and citation flags.</p>
      </div>

      <div class="bs-connector bs-conn-2" aria-hidden="true"></div>

      <div class="bs-agent-node">
        <div class="bs-node-top">
          <span class="bs-node-icon indigo" aria-hidden="true">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 20h9"/><path d="M16.5 3.5a2.12 2.12 0 1 1 3 3L7 19l-4 1 1-4Z"/></svg>
          </span>
          <span class="bs-node-step">03</span>
        </div>
        <h3 class="bs-node-title">Writing</h3>
        <div class="bs-node-provider">LangGraph Send</div>
        <p class="bs-node-desc">Fans out section workers in parallel with evidence-grounded links and code snippets.</p>
      </div>

      <div class="bs-connector bs-conn-3" aria-hidden="true"></div>

      <div class="bs-agent-node">
        <div class="bs-node-top">
          <span class="bs-node-icon cyan" aria-hidden="true">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="9" cy="9" r="2"/><path d="m21 15-3.1-3.1a2 2 0 0 0-2.8 0L6 21"/></svg>
          </span>
          <span class="bs-node-step">04</span>
        </div>
        <h3 class="bs-node-title">Image Generation</h3>
        <div class="bs-node-provider">Cloudflare FLUX Schnell</div>
        <p class="bs-node-desc">Places technical diagram prompts, validates PNG bytes with Pillow, and binds them into Markdown.</p>
      </div>
    </div>
  </div>
</section>

<section id="features" class="bs-section">
  <div class="bs-section-head">
    <span class="bs-kicker">Core Capabilities</span>
    <h2 class="bs-section-title">Engineered for reliable AI publishing.</h2>
    <p class="bs-section-desc">Every layer is built around strict schemas, graceful fallbacks, and clean local-first artifact exports.</p>
  </div>

  <div class="bs-bento">
    <article class="bs-card bs-span-7">
      <div class="bs-card-icon" aria-hidden="true">
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M16 3h5v5"/><path d="M8 3H3v5"/><path d="M12 22v-8.3a4 4 0 0 0-1.17-2.83L3 3"/><path d="m15 9 6-6"/></svg>
      </div>
      <h3>Adaptive Mode Routing</h3>
      <p>Automatically classifies every prompt before planning so evergreen concepts skip redundant searches while fast-moving topics pull recent sources.</p>
      <div class="bs-chip-row">
        <span class="bs-chip">closed_book</span>
        <span class="bs-chip">hybrid (45d)</span>
        <span class="bs-chip">open_book (7d news)</span>
      </div>
    </article>

    <article class="bs-card bs-span-5">
      <div class="bs-card-icon" aria-hidden="true">
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10Z"/></svg>
      </div>
      <h3>3-Tier Groq Structured Fallbacks</h3>
      <p>Executes <span class="bs-mono">json_mode</span> and <span class="bs-mono">function_calling</span> with raw JSON extraction fallback, call pacing, and <span class="bs-mono">Retry-After</span> backoff.</p>
    </article>

    <article class="bs-card bs-span-5">
      <div class="bs-card-icon" aria-hidden="true">
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 19.5v-15A2.5 2.5 0 0 1 6.5 2H20v20H6.5a2.5 2.5 0 0 1 0-5H20"/></svg>
      </div>
      <h3>Evidence-Grounded Citations</h3>
      <p>Parses ISO and RFC 2822 publication timestamps from Tavily results, deduplicates by URL, and constrains workers to cite verified evidence links.</p>
    </article>

    <article class="bs-card bs-span-7">
      <div class="bs-card-icon" aria-hidden="true">
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z"/></svg>
      </div>
      <h3>Validated FLUX Schnell Diagrams</h3>
      <p>Selects up to 3 high-signal diagram placements, invokes Cloudflare Workers AI, verifies PNG bytes via Pillow, and preserves Markdown usability if generation fails.</p>
      <div class="bs-chip-row">
        <span class="bs-chip">@cf/black-forest-labs/flux-1-schnell</span>
        <span class="bs-chip">Pillow PNG check</span>
      </div>
    </article>

    <article class="bs-card bs-span-6">
      <div class="bs-card-icon" aria-hidden="true">
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>
      </div>
      <h3>Real-Time Node Observability</h3>
      <p>Streams live LangGraph updates directly into the studio with dedicated Plan, Evidence, Preview, Images, and Event Log tabs.</p>
    </article>

    <article class="bs-card bs-span-6">
      <div class="bs-card-icon" aria-hidden="true">
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" x2="12" y1="15" y2="3"/></svg>
      </div>
      <h3>Portable Markdown &amp; ZIP Bundles</h3>
      <p>Load previously saved Markdown posts from disk anytime, preview rendered local images, and export standalone <span class="bs-mono">.md</span> or bundled <span class="bs-mono">.zip</span> archives.</p>
    </article>
  </div>
</section>

<section id="how-it-works" class="bs-section">
  <div class="bs-section-head">
    <span class="bs-kicker">How It Works</span>
    <h2 class="bs-section-title">From prompt to publishable bundle.</h2>
  </div>
  <div class="bs-steps">
    <div class="bs-step-card">
      <div class="bs-step-num">STEP 01</div>
      <h4>Enter Topic &amp; Date</h4>
      <p>Set your topic and as-of reference date in the Writing Studio sidebar.</p>
    </div>
    <div class="bs-step-card">
      <div class="bs-step-num">STEP 02</div>
      <h4>Route &amp; Gather Evidence</h4>
      <p>The router chooses closed-book, hybrid, or open-book mode and dispatches Tavily queries when needed.</p>
    </div>
    <div class="bs-step-card">
      <div class="bs-step-num">STEP 03</div>
      <h4>Plan &amp; Draft Sections</h4>
      <p>Groq generates a structured task plan, then LangGraph fans out parallel workers to draft each section.</p>
    </div>
    <div class="bs-step-card">
      <div class="bs-step-num">STEP 04</div>
      <h4>Render Visuals &amp; Export</h4>
      <p>The reducer merges sections, generates FLUX Schnell PNG diagrams, and writes your final bundle.</p>
    </div>
  </div>
</section>

<section id="stack" class="bs-section">
  <div class="bs-section-head">
    <span class="bs-kicker">Technology Stack</span>
    <h2 class="bs-section-title">Built on modern open AI infrastructure.</h2>
  </div>
  <div class="bs-stack-grid">
    <div class="bs-stack-card">
      <div class="bs-stack-head">
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#a78bfa" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="6" cy="6" r="3"/><circle cx="18" cy="6" r="3"/><circle cx="12" cy="18" r="3"/><path d="M8.5 7.5 10.8 15M15.5 7.5 13.2 15M9 6h6"/></svg>
        <span>LangGraph</span>
      </div>
      <p>Stateful graph orchestration, conditional routing, <span class="bs-mono">Send</span> fan-out, and reducer subgraphs.</p>
    </div>
    <div class="bs-stack-card">
      <div class="bs-stack-head">
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#818cf8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/></svg>
        <span>Groq</span>
      </div>
      <p>Low-latency <span class="bs-mono">ChatGroq</span> inference for routing, synthesis, planning, and section generation.</p>
    </div>
    <div class="bs-stack-card">
      <div class="bs-stack-head">
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#22d3ee" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="10"/><line x1="2" x2="22" y1="12" y2="12"/><path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"/></svg>
        <span>Tavily</span>
      </div>
      <p>Real-time web and news search via <span class="bs-mono">TavilyClient</span> with date normalization and URL deduplication.</p>
    </div>
    <div class="bs-stack-card">
      <div class="bs-stack-head">
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#67e8f9" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M17.5 19H9a7 7 0 1 1 6.71-9h1.79a4.5 4.5 0 1 1 0 9Z"/></svg>
        <span>Cloudflare Workers AI</span>
      </div>
      <p>FLUX.1 Schnell image generation with PNG validation and safe fallback rendering.</p>
    </div>
  </div>
</section>

<section class="bs-cta-panel">
  <h2>Ready to draft your next technical post?</h2>
  <p>Launch the interactive Writing Studio to research, plan, draft, and export complete blog bundles.</p>
</section>
"""

LANDING_FOOTER_HTML = f"""
<footer class="bs-footer">
  <div>Designed &amp; Developed by Uday Prakash Rastogi</div>
  <div class="bs-footer-links">
    <a href="{GITHUB_PROFILE_URL}" target="_blank" rel="noopener noreferrer">GitHub Profile</a>
    <a href="{GITHUB_REPO_URL}" target="_blank" rel="noopener noreferrer">Repository</a>
  </div>
</footer>
"""


def _open_workspace() -> None:
    st.session_state["workspace_open"] = True
    st.rerun()


def _close_workspace() -> None:
    st.session_state["workspace_open"] = False
    st.rerun()


# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(
    page_title="BlogStudio AI — Think it. Research it. Publish it.",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="collapsed" if not st.session_state.get("workspace_open", False) else "expanded",
)

st.html(SHARED_THEME_CSS)

if "workspace_open" not in st.session_state:
    st.session_state["workspace_open"] = False

if not st.session_state["workspace_open"]:
    nav_left, nav_right = st.columns([5.3, 1.35], vertical_alignment="center")
    with nav_left:
        st.html(LANDING_BACKDROP_AND_NAV_HTML)
    with nav_right:
        if st.button("Get Started →", key="nav_get_started", type="primary", width="stretch"):
            _open_workspace()

    st.html(LANDING_HERO_HTML)

    _, hero_btn_col1, hero_btn_col2, _ = st.columns([1.4, 1.5, 1.3, 1.4], vertical_alignment="center")
    with hero_btn_col1:
        if st.button("Open Writing Studio →", key="hero_get_started", type="primary", width="stretch"):
            _open_workspace()
    with hero_btn_col2:
        st.link_button("View on GitHub", GITHUB_REPO_URL, width="stretch")

    st.html(LANDING_SECTIONS_HTML)

    _, cta_col, _ = st.columns([2, 1.8, 2])
    with cta_col:
        if st.button("Launch BlogStudio AI →", key="footer_get_started", type="primary", width="stretch"):
            _open_workspace()

    st.html(LANDING_FOOTER_HTML)
    st.stop()


# -----------------------------
# Writing Studio Workspace
# -----------------------------
st.html('<div class="bs-kicker" style="margin-bottom:0.25rem;">BlogStudio AI · Writing Studio</div>')
header_col, nav_col = st.columns([5, 1.15], vertical_alignment="center")
with header_col:
    st.title("Blog Writing Agent")
    st.caption("Think it. Research it. Publish it. Multi-agent drafting with Groq, Tavily, and Cloudflare Workers AI.")
with nav_col:
    if st.button("← Landing", key="back_to_landing", help="Return to BlogStudio AI landing page", width="stretch"):
        _close_workspace()

with st.sidebar:
    st.header("Generate New Blog")
    topic = st.text_area(
        "Topic",
        height=120,
        placeholder="e.g. Building Stateful Multi-Agent Systems with LangGraph",
    )
    as_of = st.date_input("As-of date", value=date.today())
    run_btn = st.button("🚀 Generate Blog", type="primary", width="stretch")

    st.divider()
    st.subheader("Past blogs")

    past_files = list_past_blogs()
    if not past_files:
        st.caption("No saved blogs found (*.md in current folder).")
        selected_md_file = None
    else:
        options: List[str] = []
        file_by_label: Dict[str, Path] = {}
        for p in past_files[:50]:
            try:
                md_text = read_md_file(p)
                title = extract_title_from_md(md_text, p.stem)
            except Exception:
                title = p.stem
            label = f"{title}  ·  {p.name}"
            options.append(label)
            file_by_label[label] = p

        selected_label = st.radio(
            "Select a blog to load",
            options=options,
            index=0,
            label_visibility="collapsed",
        )
        selected_md_file = file_by_label.get(selected_label)

        if st.button("📂 Load selected blog", width="stretch"):
            if selected_md_file:
                md_text = read_md_file(selected_md_file)
                st.session_state["last_out"] = {
                    "plan": None,
                    "evidence": [],
                    "image_specs": [],
                    "final": md_text,
                }
                st.session_state["topic_prefill"] = extract_title_from_md(md_text, selected_md_file.stem)


if "topic_prefill" in st.session_state and isinstance(st.session_state["topic_prefill"], str):
    pass

if "last_out" not in st.session_state:
    st.session_state["last_out"] = None

tab_plan, tab_evidence, tab_preview, tab_images, tab_logs = st.tabs(
    ["🧩 Plan", "🔎 Evidence", "📝 Markdown Preview", "🖼️ Images", "🧾 Logs"]
)

logs: List[str] = []


def log(msg: str):
    logs.append(msg)


if run_btn:
    if not topic.strip():
        st.warning("Please enter a topic.")
        st.stop()

    inputs: Dict[str, Any] = {
        "topic": topic.strip(),
        "mode": "",
        "needs_research": False,
        "queries": [],
        "evidence": [],
        "plan": None,
        "as_of": as_of.isoformat(),
        "recency_days": 7,
        "sections": [],
        "merged_md": "",
        "md_with_placeholders": "",
        "image_specs": [],
        "final": "",
    }

    status = st.status("Running graph…", expanded=True)
    progress_area = st.empty()

    current_state: Dict[str, Any] = {}
    last_node = None

    try:
        for kind, payload in try_stream(app, inputs):
            if kind in ("updates", "values"):
                node_name = None
                if isinstance(payload, dict) and len(payload) == 1 and isinstance(next(iter(payload.values())), dict):
                    node_name = next(iter(payload.keys()))
                if node_name and node_name != last_node:
                    status.write(f"➡️ Node: `{node_name}`")
                    last_node = node_name

                current_state = extract_latest_state(current_state, payload)

                plan_val = current_state.get("plan")
                task_count: Optional[int] = None
                if plan_val is not None and hasattr(plan_val, "tasks"):
                    task_count = len(plan_val.tasks)
                elif isinstance(plan_val, dict):
                    task_count = len(plan_val.get("tasks", []))

                summary = {
                    "mode": current_state.get("mode"),
                    "needs_research": current_state.get("needs_research"),
                    "queries": current_state.get("queries", [])[:5] if isinstance(current_state.get("queries"), list) else [],
                    "evidence_count": len(current_state.get("evidence", []) or []),
                    "tasks": task_count,
                    "images": len(current_state.get("image_specs", []) or []),
                    "sections_done": len(current_state.get("sections", []) or []),
                }
                progress_area.json(summary)

                log(f"[{kind}] {json.dumps(payload, default=str)[:1200]}")

            elif kind == "final":
                out = payload
                st.session_state["last_out"] = out
                status.update(label="✅ Done", state="complete", expanded=False)
                log("[final] received final state")
    except Exception as exc:
        status.update(label="❌ Generation failed", state="error", expanded=True)
        st.error(f"Blog generation failed: {exc}")
        log(f"[error] {exc}")

out = st.session_state.get("last_out")
if out:
    # --- Plan tab ---
    with tab_plan:
        st.subheader("Plan")
        plan_obj = out.get("plan")
        if not plan_obj:
            st.info("No plan found in output.")
        else:
            if hasattr(plan_obj, "model_dump"):
                plan_dict = plan_obj.model_dump()
            elif isinstance(plan_obj, dict):
                plan_dict = plan_obj
            else:
                plan_dict = json.loads(json.dumps(plan_obj, default=str))

            st.write("**Title:**", plan_dict.get("blog_title"))
            cols = st.columns(3)
            cols[0].write("**Audience:** " + str(plan_dict.get("audience")))
            cols[1].write("**Tone:** " + str(plan_dict.get("tone")))
            cols[2].write("**Blog kind:** " + str(plan_dict.get("blog_kind", "")))

            tasks = plan_dict.get("tasks", [])
            if tasks:
                df = pd.DataFrame(
                    [
                        {
                            "id": t.get("id"),
                            "title": t.get("title"),
                            "target_words": t.get("target_words"),
                            "requires_research": t.get("requires_research"),
                            "requires_citations": t.get("requires_citations"),
                            "requires_code": t.get("requires_code"),
                            "tags": ", ".join(t.get("tags") or []),
                        }
                        for t in tasks
                    ]
                ).sort_values("id")
                st.dataframe(df, width="stretch", hide_index=True)

                with st.expander("Task details"):
                    st.json(tasks)

    # --- Evidence tab ---
    with tab_evidence:
        st.subheader("Evidence")
        evidence = out.get("evidence") or []
        if not evidence:
            st.info("No evidence returned (maybe closed_book mode or no Tavily key/results).")
        else:
            rows = []
            for e in evidence:
                if hasattr(e, "model_dump"):
                    e = e.model_dump()
                rows.append(
                    {
                        "title": e.get("title"),
                        "published_at": e.get("published_at"),
                        "source": e.get("source"),
                        "url": e.get("url"),
                    }
                )
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    # --- Preview tab ---
    with tab_preview:
        st.subheader("Markdown Preview")
        final_md = out.get("final") or ""
        if not final_md:
            st.warning("No final markdown found.")
        else:
            render_markdown_with_local_images(final_md)

            plan_obj = out.get("plan")
            if hasattr(plan_obj, "blog_title"):
                blog_title = plan_obj.blog_title
            elif isinstance(plan_obj, dict):
                blog_title = plan_obj.get("blog_title", "blog")
            else:
                blog_title = extract_title_from_md(final_md, "blog")

            md_filename = f"{safe_slug(blog_title)}.md"
            st.download_button(
                "⬇️ Download Markdown",
                data=final_md.encode("utf-8"),
                file_name=md_filename,
                mime="text/markdown",
            )

            bundle = bundle_zip(final_md, md_filename, Path("images"))
            st.download_button(
                "📦 Download Bundle (MD + images)",
                data=bundle,
                file_name=f"{safe_slug(blog_title)}_bundle.zip",
                mime="application/zip",
            )

    # --- Images tab ---
    with tab_images:
        st.subheader("Images")
        specs = out.get("image_specs") or []
        images_dir = Path("images")

        if not specs and not images_dir.exists():
            st.info("No images generated for this blog.")
        else:
            if specs:
                st.write("**Image plan:**")
                st.json(specs)

            if images_dir.exists():
                files = [p for p in images_dir.iterdir() if p.is_file()]
                if not files:
                    st.warning("images/ exists but is empty.")
                else:
                    for p in sorted(files):
                        st.image(str(p), caption=p.name, width="stretch")

                z = images_zip(images_dir)
                if z:
                    st.download_button(
                        "⬇️ Download Images (zip)",
                        data=z,
                        file_name="images.zip",
                        mime="application/zip",
                    )

    # --- Logs tab ---
    with tab_logs:
        st.subheader("Logs")
        if "logs" not in st.session_state:
            st.session_state["logs"] = []
        if logs:
            st.session_state["logs"].extend(logs)

        st.text_area("Event log", value="\n\n".join(st.session_state["logs"][-80:]), height=520)
else:
    st.info("Enter a topic and click **Generate Blog**.")
