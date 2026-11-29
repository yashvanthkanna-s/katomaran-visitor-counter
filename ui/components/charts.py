"""Restrained Swiss-style comparison charts for NOIR / VISION."""
import streamlit as st

from ui.styles.theme import TOKENS


def pair_bar_html(label: str, orig_val: float, opt_val: float, unit: str, improvement_text: str) -> str:
    max_v = max(orig_val, opt_val, 1e-6)
    orig_pct = min(100.0, max(2.0, (orig_val / max_v) * 100.0))
    opt_pct = min(100.0, max(2.0, (opt_val / max_v) * 100.0))
    return (
        f'<div class="nv-bar-wrap">'
        f'<div style="display:flex;justify-content:space-between;align-items:baseline;">'
        f'<span style="font-size:0.84rem;color:{TOKENS["text_primary"]};font-weight:500;">{label}</span>'
        f'<span class="nv-mono" style="font-size:0.78rem;color:{TOKENS["accent"]};">{improvement_text}</span>'
        f'</div>'
        f'<div style="display:grid;grid-template-columns:82px 1fr 90px;align-items:center;gap:0.65rem;margin-top:0.35rem;">'
        f'<span class="nv-mono" style="font-size:0.70rem;color:{TOKENS["text_muted"]};">ORIGINAL</span>'
        f'<div class="nv-bar-track" style="margin-top:0;"><div class="nv-bar-fill-orig" style="width:{orig_pct:.1f}%;"></div></div>'
        f'<span class="nv-mono" style="font-size:0.75rem;color:{TOKENS["text_secondary"]};text-align:right;">{orig_val:.2f}{unit}</span>'
        f'</div>'
        f'<div style="display:grid;grid-template-columns:82px 1fr 90px;align-items:center;gap:0.65rem;margin-top:0.25rem;">'
        f'<span class="nv-mono" style="font-size:0.70rem;color:{TOKENS["text_secondary"]};">OPTIMIZED</span>'
        f'<div class="nv-bar-track" style="margin-top:0;"><div class="nv-bar-fill-opt" style="width:{opt_pct:.1f}%;"></div></div>'
        f'<span class="nv-mono" style="font-size:0.75rem;color:{TOKENS["text_primary"]};text-align:right;font-weight:600;">{opt_val:.2f}{unit}</span>'
        f'</div>'
        f'</div>'
    )


def render_pair_bars_panel(items: list[tuple[str, float, float, str, str]]):
    inner = "".join(pair_bar_html(*it) for it in items)
    st.markdown(f'<div class="nv-panel">{inner}</div>', unsafe_allow_html=True)
