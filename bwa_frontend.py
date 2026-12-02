from __future__ import annotations

import json
import re
import zipfile
from datetime import date
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Optional, List, Iterator, Tuple

import pandas as pd
import streamlit as st

# -----------------------------
# Import your compiled LangGraph app
# -----------------------------
from bwa_backend import app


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
            st.image(src, caption=caption or (alt or None), use_container_width=True)
        else:
            img_path = _resolve_image_path(src)
            if img_path.exists():
                st.image(str(img_path), caption=caption or (alt or None), use_container_width=True)
            else:
                st.warning(f"Image not found: `{src}` (looked for `{img_path}`)")

        i += 1


# -----------------------------
# ✅ NEW: Past blogs helpers
# -----------------------------
def list_past_blogs() -> List[Path]:
    """
    Returns .md files in current working directory, newest first.
    Filters out obvious non-blog markdown files if needed.
    """
    cwd = Path(".")
    files = [p for p in cwd.glob("*.md") if p.is_file()]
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
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="Blog Writing Agent | AI Studio", page_icon="✦", layout="wide", initial_sidebar_state="expanded")

# -----------------------------
# Premium visual system
# -----------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
:root { --ink:#eaf0ff; --muted:#9aa8c7; --panel:rgba(17,25,48,.78); --line:rgba(148,163,184,.16); --accent:#8b7cff; --cyan:#53d6e8; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background: radial-gradient(ellipse at 12% 0%, rgba(92,78,190,.22), transparent 34%), radial-gradient(ellipse at 90% 12%, rgba(34,181,205,.13), transparent 30%), #080d1b; color:var(--ink); }
[data-testid="stHeader"] { background:transparent; }
.block-container { padding-top:2rem; padding-bottom:3rem; max-width:1440px; }
h1,h2,h3 { font-family:'Space Grotesk',sans-serif !important; letter-spacing:-.035em; }
h1 { font-size:2.5rem !important; }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#10182d,#0b1222); border-right:1px solid var(--line); }
[data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3 { color:#f4f6ff; }
.stButton>button, .stDownloadButton>button { border:1px solid rgba(139,124,255,.48); border-radius:12px; background:linear-gradient(110deg,#7465ed,#4a9edb); color:white; font-weight:700; padding:.62rem 1rem; transition:all .22s ease; box-shadow:0 8px 24px rgba(91,83,220,.18); }
.stButton>button:hover, .stDownloadButton>button:hover { transform:translateY(-2px); border-color:#a99fff; box-shadow:0 12px 30px rgba(91,83,220,.3); }
.stTextArea textarea, .stTextInput input { border-radius:12px !important; background:#111b31 !important; border:1px solid var(--line) !important; }
[data-testid="stTabs"] button { font-weight:600; }
[data-testid="stMetric"] { background:var(--panel); border:1px solid var(--line); border-radius:16px; padding:16px; }
[data-testid="stVerticalBlockBorderWrapper"] { border-radius:18px; }
.hero-shell { position:relative; overflow:hidden; border:1px solid rgba(150,145,255,.24); border-radius:28px; padding:clamp(28px,5vw,64px); background:linear-gradient(125deg,rgba(30,39,77,.94),rgba(14,30,52,.9) 58%,rgba(18,52,68,.84)); box-shadow:0 24px 80px rgba(0,0,0,.25); animation:rise .7s ease both; }
.hero-shell:before { content:''; position:absolute; width:360px;height:360px;right:-100px;top:-150px;border-radius:50%;background:radial-gradient(circle,rgba(118,103,255,.38),transparent 68%); animation:float 8s ease-in-out infinite; }
.hero-kicker { display:inline-block; padding:7px 12px; border:1px solid rgba(115,220,235,.35); border-radius:99px; color:#8fe8f0; font-size:.78rem; letter-spacing:.12em; text-transform:uppercase; font-weight:700; }
.hero-title { position:relative; max-width:800px; margin:22px 0 14px; font:700 clamp(2.5rem,6vw,5rem)/1.02 'Space Grotesk',sans-serif; letter-spacing:-.06em; color:#f5f7ff; }
.hero-title span { background:linear-gradient(90deg,#a99cff,#68dce9); -webkit-background-clip:text; background-clip:text; color:transparent; }
.hero-copy { max-width:650px; color:#b7c4df; font-size:1.08rem; line-height:1.8; }
.feature-grid { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:14px; margin:24px 0 8px; }
.feature-card { padding:20px; min-height:132px; border-radius:18px; border:1px solid var(--line); background:rgba(17,27,49,.72); transition:transform .22s,border-color .22s; }
.feature-card:hover { transform:translateY(-4px); border-color:rgba(119,204,232,.5); }
.feature-icon { font-size:1.5rem; margin-bottom:12px; }
.feature-card b { display:block; color:#f3f5ff; margin-bottom:5px; }
.feature-card small { color:#9eacc8; line-height:1.5; }
.section-eyebrow { color:#8fe1eb; text-transform:uppercase; letter-spacing:.15em; font-size:.72rem; font-weight:700; }
@keyframes rise { from{opacity:0;transform:translateY(14px)} to{opacity:1;transform:translateY(0)} }
@keyframes float { 0%,100%{transform:translate(0,0)} 50%{transform:translate(-24px,22px)} }
@media(max-width:800px){ .feature-grid{grid-template-columns:1fr}.hero-title{font-size:2.7rem}.block-container{padding-left:1rem;padding-right:1rem} }
@media(prefers-reduced-motion:reduce){ *,*:before,*:after{animation:none!important;transition:none!important} }
</style>
""", unsafe_allow_html=True)

# Landing screen (the existing generator workflow remains unchanged)
if not st.session_state.get("workspace_open", False):
    st.markdown("""
    <div class="hero-shell">
      <div class="hero-kicker">✦ Your AI-powered writing workspace</div>
      <div class="hero-title">From a simple idea<br>to a <span>publish-ready blog.</span></div>
      <p class="hero-copy">Research smarter. Plan with purpose. Write deeply researched, structured content with an intelligent multi-agent workflow — all from one focused studio.</p>
    </div>
    <div class="feature-grid">
      <div class="feature-card"><div class="feature-icon">🧠</div><b>Multi-agent intelligence</b><small>LangGraph orchestrates planning, research and writing in a clear workflow.</small></div>
      <div class="feature-card"><div class="feature-icon">🔎</div><b>Research-backed content</b><small>Bring useful sources and evidence into your articles with Tavily research.</small></div>
      <div class="feature-card"><div class="feature-icon">✧</div><b>Visual-ready publishing</b><small>Generate supporting visuals and export Markdown or a complete content bundle.</small></div>
    </div>
    """, unsafe_allow_html=True)
    left, center, right = st.columns([1,2,1])
    with center:
        if st.button("Open writing studio  →", type="primary", use_container_width=True):
            st.session_state["workspace_open"] = True
            st.rerun()
    st.caption("Built with LangGraph · Groq · Tavily · Cloudflare Workers AI")
    st.stop()

st.markdown('<div class="section-eyebrow">✦ AI content studio</div>', unsafe_allow_html=True)
header_col, nav_col = st.columns([5, 1])
with header_col:
    st.title("Blog Writing Agent")
    st.caption("Research, plan and create thoughtful content with your multi-agent writing workflow.")
with nav_col:
    st.write("")
    if st.button("← Landing", help="Return to the product landing page", use_container_width=True):
        st.session_state["workspace_open"] = False
        st.rerun()

with st.sidebar:
    st.header("Generate New Blog")
    topic = st.text_area(
        "Topic",
        height=120,
    )
    as_of = st.date_input("As-of date", value=date.today())
    run_btn = st.button("🚀 Generate Blog", type="primary")

    # ✅ NEW: Past blogs list (keeps everything else intact)
    st.divider()
    st.subheader("Past blogs")

    past_files = list_past_blogs()
    if not past_files:
        st.caption("No saved blogs found (*.md in current folder).")
        selected_md_file = None
    else:
        # Build labels from file name + (optional) parsed title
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

        if st.button("📂 Load selected blog"):
            if selected_md_file:
                md_text = read_md_file(selected_md_file)
                # Load into session_state as if it were a run output
                st.session_state["last_out"] = {
                    "plan": None,          # old files don't include plan
                    "evidence": [],        # old files don't include evidence
                    "image_specs": [],     # optional (not persisted)
                    "final": md_text,      # markdown body
                }
                # also update the topic input to the title (best-effort) without changing UI
                st.session_state["topic_prefill"] = extract_title_from_md(md_text, selected_md_file.stem)

    

# Keep your topic input as-is; optionally prefill for next run after loading a blog
if "topic_prefill" in st.session_state and isinstance(st.session_state["topic_prefill"], str):
    # Do not mutate widgets; just keep as a hint.
    pass

# Storage for latest run
if "last_out" not in st.session_state:
    st.session_state["last_out"] = None

# Layout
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

# Render last result (if any)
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
                st.dataframe(df, use_container_width=True, hide_index=True)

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
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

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
                # fallback: parse from markdown title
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
                        st.image(str(p), caption=p.name, use_container_width=True)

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
