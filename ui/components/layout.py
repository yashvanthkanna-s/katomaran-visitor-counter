"""Reusable layout, sidebar, header, and status components for NOIR / VISION."""
import time
from pathlib import Path

import streamlit as st

from ui.styles.theme import TOKENS

NAV_ITEMS = [
    ("overview", "Overview"),
    ("live", "Live Monitor"),
    ("records", "Visitor Records"),
    ("lab", "Performance Lab"),
    ("logs", "System Logs"),
    ("settings", "Settings"),
]


def _logo_svg() -> str:
    return (
        '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" '
        'xmlns="http://www.w3.org/2000/svg" style="flex-shrink:0;">'
        '<rect x="2" y="2" width="20" height="20" rx="4" stroke="#242C26" stroke-width="1.5"/>'
        '<path d="M6 9V6H9M15 6H18V9M18 15V18H15M9 18H6V15" stroke="#C8F36A" stroke-width="1.6" '
        'stroke-linecap="square"/>'
        '<circle cx="12" cy="12" r="2.2" fill="#C8F36A"/>'
        '</svg>'
    )


def status_pill(label: str, tone: str = "muted") -> str:
    color_map = {
        "accent": TOKENS["accent"],
        "success": TOKENS["success"],
        "warning": TOKENS["warning"],
        "error": TOKENS["error"],
        "muted": TOKENS["text_muted"],
    }
    dot = color_map.get(tone, TOKENS["text_muted"])
    return (
        f'<span class="nv-pill">'
        f'<span class="nv-dot" style="background:{dot};"></span>{label}</span>'
    )


def render_sidebar(active_page: str, backend_ok: bool, job_running: bool, active_out: Path) -> str:
    with st.sidebar:
        st.markdown(
            f"""
            <div style="display:flex;align-items:center;gap:0.65rem;padding:0.25rem 0.25rem 0.9rem 0.25rem;
                        border-bottom:1px solid {TOKENS['border']};margin-bottom:0.9rem;">
              {_logo_svg()}
              <div>
                <div style="font-family:'Space Grotesk',sans-serif;font-weight:700;font-size:0.95rem;
                            letter-spacing:0.06em;color:{TOKENS['text_primary']};line-height:1.1;">
                  NOIR / VISION
                </div>
                <div style="font-family:'JetBrains Mono',monospace;font-size:0.58rem;
                            letter-spacing:0.12em;color:{TOKENS['text_muted']};margin-top:0.18rem;">
                  INTELLIGENT VISITOR ANALYTICS
                </div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="nv-kicker" style="padding-left:0.25rem;">Navigation</div>', unsafe_allow_html=True)
        chosen = active_page
        for key, label in NAV_ITEMS:
            btn_type = "primary" if key == active_page else "secondary"
            if st.button(label, key=f"nav_{key}", type=btn_type, width="stretch"):
                chosen = key

        st.markdown(
            f'<hr style="border:none;border-top:1px solid {TOKENS["border"]};margin:1.15rem 0 0.9rem 0;">',
            unsafe_allow_html=True,
        )

        conn_pill = status_pill("Processing Active" if job_running else ("Backend Ready" if backend_ok else "Venv Missing"),
                                "accent" if job_running else ("success" if backend_ok else "error"))
        st.markdown(
            f"""
            <div style="padding:0.25rem;">
              <div class="nv-kicker">Runtime Link</div>
              <div style="margin:0.35rem 0 0.75rem 0;">{conn_pill}</div>
              <div class="nv-kicker">Active Workspace</div>
              <div class="nv-mono" style="font-size:0.72rem;color:{TOKENS['text_secondary']};
                          word-break:break-all;margin-bottom:0.75rem;">
                {active_out.name}
              </div>
              <div style="display:flex;justify-content:space-between;font-family:'JetBrains Mono',monospace;
                          font-size:0.68rem;color:{TOKENS['text_muted']};">
                <span>CPU / ORT</span><span>v2.0-opt</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    return chosen


def render_top_nav(active_page: str) -> str:
    """Render an always-visible horizontal page bar in the main workspace."""
    chosen = active_page
    with st.container(key="nv_topnav"):
        cols = st.columns(len(NAV_ITEMS), gap="small")
        for col, (key, label) in zip(cols, NAV_ITEMS):
            with col:
                btn_type = "primary" if key == active_page else "secondary"
                if st.button(label, key=f"topnav_{key}", type=btn_type, width="stretch"):
                    chosen = key
    return chosen


def render_header(title: str, subtitle: str, status_label: str, status_tone: str):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    st.markdown(
        f"""
        <div style="display:flex;justify-content:space-between;align-items:flex-end;gap:1rem;
                    padding-bottom:1.05rem;border-bottom:1px solid {TOKENS['border']};margin-bottom:1.45rem;">
          <div>
            <div class="nv-kicker">NOIR / VISION INSTRUMENTATION</div>
            <h1 class="nv-h1">{title}</h1>
            <p class="nv-subtitle">{subtitle}</p>
          </div>
          <div style="text-align:right;flex-shrink:0;">
            <div style="margin-bottom:0.35rem;">{status_pill(status_label, status_tone)}</div>
            <div class="nv-mono" style="font-size:0.70rem;color:{TOKENS['text_muted']};">
              UPDATED {ts}
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

