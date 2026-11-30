"""NOIR / VISION — Intelligent Visitor Analytics Control Center."""
import sys
from pathlib import Path

import streamlit as st

# Ensure visitor-counter root is importable regardless of working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ui.components.layout import render_sidebar, render_top_nav
from ui.pages import live_monitor, overview, performance_lab, settings, system_logs, visitor_records
from ui.services.backend_runner import backend_python
from ui.services.data_loader import find_default_out_dir, list_output_dirs
from ui.styles.theme import CSS, TOKENS

st.set_page_config(
    page_title="NOIR / VISION — Intelligent Visitor Analytics",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(CSS, unsafe_allow_html=True)

if "page" not in st.session_state:
    st.session_state["page"] = "overview"

if "selected_out_dir" not in st.session_state:
    st.session_state["selected_out_dir"] = find_default_out_dir()

job = st.session_state.get("active_job")
telemetry = job.telemetry() if job is not None else None
running = bool(telemetry and telemetry.get("running"))

try:
    backend_python()
    backend_ok = True
except FileNotFoundError:
    backend_ok = False

active_out = Path(st.session_state["selected_out_dir"])

chosen_page = render_sidebar(st.session_state["page"], backend_ok, running, active_out)
if chosen_page != st.session_state["page"]:
    st.session_state["page"] = chosen_page
    st.rerun()

# Compact run-directory switcher in sidebar footer when browsing past outputs
def _on_sidebar_run_change():
    picked = st.session_state.get("sidebar_run_pick")
    if picked:
        st.session_state["selected_out_dir"] = (PROJECT_ROOT / "out" / picked).resolve()


with st.sidebar:
    avail_outs = list_output_dirs()
    if avail_outs and not running and st.session_state["page"] != "live":
        st.markdown('<div class="nv-kicker" style="margin-top:0.8rem;padding-left:0.25rem;">Inspect Output Run</div>',
                    unsafe_allow_html=True)
        labels = [str(p.relative_to(PROJECT_ROOT / "out")) for p in avail_outs]
        try:
            cur_rel = str(active_out.relative_to(PROJECT_ROOT / "out"))
            cur_idx = labels.index(cur_rel)
        except ValueError:
            cur_idx = 0
        st.session_state["sidebar_run_pick"] = labels[cur_idx]
        st.selectbox(
            "Run Directory",
            labels,
            index=cur_idx,
            key="sidebar_run_pick",
            label_visibility="collapsed",
            on_change=_on_sidebar_run_change,
        )

PAGES = {
    "overview": overview.render,
    "live": live_monitor.render,
    "records": visitor_records.render,
    "lab": performance_lab.render,
    "logs": system_logs.render,
    "settings": settings.render,
}

_nav_top = render_top_nav(st.session_state["page"])
if _nav_top != st.session_state["page"]:
    st.session_state["page"] = _nav_top
    st.rerun()

_page_slot = st.empty()
with _page_slot.container(key=f"page_{st.session_state['page']}"):
    PAGES[st.session_state["page"]](active_out, telemetry)

