

import json
import os
import re
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import cast

import altair as alt
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv()

from src.agent.state import ResearchState  # noqa: E402 - needs sys.path setup above

# ── Page config ──────────────────────────────────────────────────
st.set_page_config(
    page_title="Deep Research Agent",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS for a polished dark look ──────────────────────────
st.markdown("""
<style>
    /* Header gradient */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
    }
    .main-header h1 {
        color: white !important;
        margin: 0;
        font-size: 2rem;
    }
    .main-header p {
        color: rgba(255,255,255,0.85);
        margin: 0.3rem 0 0 0;
        font-size: 1rem;
    }

    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
    }
    .metric-card h3 {
        color: #818cf8;
        margin: 0;
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .metric-card p {
        color: white;
        font-size: 1.8rem;
        font-weight: 700;
        margin: 0.3rem 0 0 0;
    }

    /* Timeline step */
    .timeline-step {
        display: flex;
        align-items: center;
        gap: 0.5rem;
        padding: 0.5rem 0;
    }
    .timeline-dot {
        width: 12px;
        height: 12px;
        border-radius: 50%;
        flex-shrink: 0;
    }
    .timeline-dot.active { background: #22c55e; }
    .timeline-dot.pending { background: #64748b; }

    /* Source card */
    .source-card {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 0.8rem;
        margin-bottom: 0.5rem;
    }
    .source-card a { color: #818cf8; }
</style>
""", unsafe_allow_html=True)


# ── Session state ────────────────────────────────────────────────
session_defaults: dict[str, object] = {
    "history": [],
    "report": None,
    "sources": [],
    "metrics": {},
    "timeline_events": [],
}
for key, default in session_defaults.items():
    if key not in st.session_state:
        st.session_state[key] = default


# ── Helpers ──────────────────────────────────────────────────────
def save_outputs(query: str, report: str, sources: list):
    outputs_dir = Path("outputs")
    outputs_dir.mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_q = "".join(c if c.isalnum() else "_" for c in query[:30])
    rpath = outputs_dir / f"{ts}_{safe_q}.md"
    rpath.write_text(report, encoding="utf-8")
    spath = outputs_dir / f"{ts}_{safe_q}_sources.json"
    spath.write_text(json.dumps(sources, indent=2), encoding="utf-8")
    return rpath, spath


def extract_citation_domains(report: str, sources: list) -> dict[str, int]:
    """Parse [n] citations and count by domain."""
    indices = [int(m) for m in re.findall(r"\[(\d+)\]", report)]
    domain_counts: Counter = Counter()
    for idx in indices:
        if 1 <= idx <= len(sources):
            from urllib.parse import urlparse
            url = sources[idx - 1].get("url", "")
            domain = urlparse(url).netloc or "unknown"
            domain_counts[domain] += 1
    return dict(domain_counts.most_common(10))


def generate_pdf(report: str) -> bytes | None:
    """Best-effort PDF generation. Returns None if reportlab is missing."""
    try:
        import io

        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

        buf = io.BytesIO()
        doc = SimpleDocTemplate(buf, pagesize=A4)
        styles = getSampleStyleSheet()
        story = []

        for line in report.split("\n"):
            line = line.strip()
            if line.startswith("# "):
                story.append(Paragraph(line[2:], styles["Title"]))
            elif line.startswith("## "):
                story.append(Paragraph(line[3:], styles["Heading2"]))
            elif line.startswith("### "):
                story.append(Paragraph(line[4:], styles["Heading3"]))
            elif line:
                story.append(Paragraph(line, styles["BodyText"]))
            story.append(Spacer(1, 6))

        doc.build(story)
        return buf.getvalue()
    except ImportError:
        return None


# ── Research runner (with timeline + metrics) ────────────────────
def _merge_state(state: ResearchState, update: dict) -> None:
    """Apply a graph node's partial update to the accumulated state."""
    state.update(cast(ResearchState, update))


def run_research(query: str, depth: str = "standard"):
    from src.agent.graph import (
        decompose_query,
        evaluate_node,
        search_node,
        synthesize_node,
    )

    depth_map = {"quick": 2, "standard": 3, "deep": 5}
    max_iter = depth_map.get(depth, 3)

    initial_state: ResearchState = {
        "query": query,
        "sub_queries": [],
        "current_sub_query": "",
        "findings": [],
        "sources": [],
        "iteration": 0,
        "max_iterations": max_iter,
        "report": "",
        "status": "started",
        "error": "",
    }

    timeline: list[tuple[str, datetime, str | None]] = []
    t0 = time.time()

    status_container = st.status("🔬 Researching...", expanded=True)

    try:
        with status_container:
            # Decompose
            timeline.append(("Decompose", datetime.now(), None))
            st.write("📋 Decomposing query into sub-queries...")
            state = decompose_query(initial_state)
            _merge_state(initial_state, state)
            dt = round(time.time() - t0, 1)
            timeline[-1] = ("Decompose", timeline[-1][1], f"{dt}s")

            sub_queries = state.get("sub_queries", [])
            for i, sq in enumerate(sub_queries, 1):
                st.write(f"  {i}. {sq}")

            # Search + Evaluate loop
            for i, sub_q in enumerate(sub_queries[:max_iter]):
                initial_state["current_sub_query"] = sub_q
                loop_start = time.time()

                timeline.append((f"Search #{i+1}", datetime.now(), None))
                st.write(f"\n🔍 Searching: {sub_q}")
                search_result = search_node(initial_state)
                _merge_state(initial_state, search_result)
                n_sources = len(search_result.get("sources", []))
                st.write(f"  ✓ Found {n_sources} sources")

                eval_result = evaluate_node(initial_state)
                _merge_state(initial_state, eval_result)
                dt = round(time.time() - loop_start, 1)
                timeline[-1] = (f"Search #{i+1}", timeline[-1][1], f"{dt}s")

                if eval_result.get("status") == "synthesize":
                    st.write("  ✓ Sufficient information gathered")
                    break

            # Synthesize
            timeline.append(("Synthesize", datetime.now(), None))
            st.write("\n📝 Synthesizing research report...")
            synth_result = synthesize_node(initial_state)
            _merge_state(initial_state, synth_result)
            dt = round(time.time() - t0, 1)
            timeline[-1] = ("Synthesize", timeline[-1][1], f"{dt}s")

            status_container.update(label="✅ Research complete!", state="complete")

        total_time = round(time.time() - t0, 2)
        result: dict = dict(initial_state)
        result["_timeline"] = timeline
        result["_total_time"] = total_time
        return result

    except Exception as e:
        status_container.update(label=f"❌ Error: {e!s}", state="error")
        raise


# ── Main app ─────────────────────────────────────────────────────
def main():
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🔬 Deep Research Agent</h1>
        <p>AI-powered research with cited sources · LangGraph + Gemini + Tavily</p>
    </div>
    """, unsafe_allow_html=True)

    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        depth = st.selectbox(
            "Research Depth",
            ["quick", "standard", "deep"],
            index=1,
            help="Quick: 2 iter | Standard: 3 iter | Deep: 5 iter",
        )

        st.divider()
        st.header("📜 History")
        if st.session_state.history:
            for entry in reversed(st.session_state.history[-5:]):
                with st.container():
                    st.caption(f"• {entry['query'][:45]}...")
                    st.caption(f"  ⏱ {entry.get('time', '?')}s · 📎 {entry.get('sources', 0)} sources")
        else:
            st.caption("No previous runs")

        st.divider()
        st.header("ℹ️ About")  # noqa: RUF001 - info icon is intentional
        st.markdown("""
        **v2.0** — Enhanced edition
        - 🎯 Deep/Standard/Quick modes
        - 📊 Citation analytics
        - 📄 PDF export
        - 🚀 FastAPI backend
        - 🧪 Unit tests + CI
        """)

    # Input form
    with st.form("research_form"):
        query = st.text_area(
            "Research Query",
            placeholder="e.g., Compare transformer architectures: GPT vs Mamba vs RWKV for long-context tasks",
            height=100,
        )
        col_a, col_b = st.columns([3, 1])
        with col_a:
            submitted = st.form_submit_button("🚀 Start Research", type="primary", use_container_width=True)
        with col_b:
            st.caption(f"Mode: **{depth}**")

    # Run research
    if submitted and query:
        if not os.getenv("GEMINI_API_KEY") or not os.getenv("TAVILY_API_KEY"):
            st.error("Set `GEMINI_API_KEY` and `TAVILY_API_KEY` in your `.env` file")
            return

        result = run_research(query, depth)

        st.session_state.report = result.get("report", "")
        st.session_state.sources = result.get("sources", [])
        st.session_state.metrics = {
            "total_time": result.get("_total_time", 0),
            "iterations": result.get("iteration", 0),
            "source_count": len(result.get("sources", [])),
        }
        st.session_state.timeline_events = result.get("_timeline", [])

        st.session_state.history.append({
            "query": query,
            "timestamp": datetime.now().isoformat(),
            "time": result.get("_total_time", 0),
            "sources": len(result.get("sources", [])),
        })

    # Display results
    if st.session_state.report:
        # ── Metrics row ──────────────────────────────────────────
        m = st.session_state.metrics
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(f"""<div class="metric-card"><h3>Research Time</h3><p>{m.get('total_time', 0)}s</p></div>""", unsafe_allow_html=True)
        with c2:
            st.markdown(f"""<div class="metric-card"><h3>Iterations</h3><p>{m.get('iterations', 0)}</p></div>""", unsafe_allow_html=True)
        with c3:
            st.markdown(f"""<div class="metric-card"><h3>Sources</h3><p>{m.get('source_count', 0)}</p></div>""", unsafe_allow_html=True)
        with c4:
            cites = len(re.findall(r"\[\d+\]", st.session_state.report))
            st.markdown(f"""<div class="metric-card"><h3>Citations</h3><p>{cites}</p></div>""", unsafe_allow_html=True)

        st.markdown("")

        # ── Timeline ─────────────────────────────────────────────
        if st.session_state.timeline_events:
            with st.expander("⏱ Research Timeline", expanded=False):
                cols = st.columns(len(st.session_state.timeline_events))
                for col, (label, ts, dur) in zip(cols, st.session_state.timeline_events, strict=False):
                    with col:
                        st.markdown(f"**{label}**")
                        st.caption(f"{ts:%H:%M:%S}" if ts else "")
                        if dur:
                            st.caption(f"⏱ {dur}")

        # ── Report tabs ──────────────────────────────────────────
        tab_report, tab_analytics, tab_sources = st.tabs(["📄 Report", "📊 Analytics", "📎 Sources"])

        with tab_report:
            st.markdown(st.session_state.report)

        with tab_analytics:
            domains = extract_citation_domains(st.session_state.report, st.session_state.sources)
            if domains:
                st.subheader("🌐 Most Cited Domains")
                df = pd.DataFrame(list(domains.items()), columns=["Domain", "Citations"])
                chart = (
                    alt.Chart(df)
                    .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                    .encode(
                        x=alt.X("Domain:N", sort="-y"),
                        y="Citations:Q",
                        color=alt.Color("Domain:N", legend=None),
                    )
                    .properties(height=300)
                )
                st.altair_chart(chart, use_container_width=True)
            else:
                st.info("No citation data to visualize.")

            # Word count stats
            report_text = st.session_state.report
            words = len(report_text.split())
            paragraphs = len([p for p in report_text.split("\n\n") if p.strip()])
            sc1, sc2 = st.columns(2)
            with sc1:
                st.metric("Word Count", words)
            with sc2:
                st.metric("Paragraphs", paragraphs)

        with tab_sources:
            for i, source in enumerate(st.session_state.sources, 1):
                st.markdown(f"""
                <div class="source-card">
                    <strong>[{i}] {source.get('title', 'Untitled')}</strong><br>
                    <a href="{source.get('url', '#')}" target="_blank">{source.get('url', 'N/A')}</a><br>
                    <small>{source.get('snippet', '')[:250]}...</small>
                </div>
                """, unsafe_allow_html=True)

        # ── Download row ─────────────────────────────────────────
        st.divider()
        dc1, dc2, dc3, dc4 = st.columns(4)

        with dc1:
            st.download_button(
                "📥 Markdown",
                data=st.session_state.report,
                file_name="research_report.md",
                mime="text/markdown",
                use_container_width=True,
            )
        with dc2:
            sources_json = json.dumps(st.session_state.sources, indent=2)
            st.download_button(
                "📥 Sources JSON",
                data=sources_json,
                file_name="sources.json",
                mime="application/json",
                use_container_width=True,
            )
        with dc3:
            full_export = {
                "report": st.session_state.report,
                "sources": st.session_state.sources,
                "metrics": st.session_state.metrics,
            }
            st.download_button(
                "📥 Full Export",
                data=json.dumps(full_export, indent=2, default=str),
                file_name="research_full_export.json",
                mime="application/json",
                use_container_width=True,
            )
        with dc4:
            pdf_bytes = generate_pdf(st.session_state.report)
            if pdf_bytes:
                st.download_button(
                    "📥 PDF Report",
                    data=pdf_bytes,
                    file_name="research_report.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
            else:
                st.button("📥 PDF (install reportlab)", disabled=True, use_container_width=True)

        # Save button
        if st.button("💾 Save to outputs/ folder", use_container_width=True):
            q = st.session_state.history[-1]["query"] if st.session_state.history else "research"
            rp, _sp = save_outputs(q, st.session_state.report, st.session_state.sources)
            st.success(f"Saved to `{rp}`")


if __name__ == "__main__":
    main()
