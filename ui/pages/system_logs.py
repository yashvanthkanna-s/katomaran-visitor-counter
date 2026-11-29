"""System Logs page: inspect events.log, events.jsonl, metrics.json, and run history."""
import html
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from ui.components.layout import render_header
from ui.services.data_loader import list_output_dirs, load_events_jsonl, load_events_log, load_metrics
from ui.styles.theme import TOKENS
from ui.utils.formatting import parse_log_severity


def render(out_dir: Path, job_telemetry: dict | None):
    render_header(
        title="System logs.",
        subtitle="Application logs, detection/recognition timings, entry/exit traces, and run history.",
        status_label="Diagnostics Ready",
        status_tone="success",
    )

    tab_logs, tab_metrics, tab_history = st.tabs(["Application & Event Logs", "Metrics & Inference Timings", "Run History"])

    with tab_logs:
        raw_lines = load_events_log(out_dir, max_lines=1500)
        proc_lines = (job_telemetry or {}).get("stdout_tail", [])

        c1, c2, c3, c4 = st.columns([1.4, 0.9, 1.0, 0.7], gap="small")
        with c1:
            query = st.text_input("Search Logs", placeholder="face_id, track, registration, embedding...").strip()
        with c2:
            sev = st.selectbox("Severity", ["ALL", "EVENT", "WARN", "ERROR", "INFO"])
        with c3:
            time_prefix = st.text_input("Timestamp Prefix", placeholder="e.g. 2026-11-29 21:46").strip()
        with c4:
            st.write("")
            if st.button("Refresh Logs", type="secondary", width="stretch"):
                st.rerun()

        filtered = []
        for line in raw_lines:
            line_sev = parse_log_severity(line)
            if sev != "ALL" and line_sev != sev:
                continue
            if query and query.lower() not in line.lower():
                continue
            if time_prefix and not line.startswith(time_prefix):
                continue
            filtered.append((line_sev, line))

        rendered_lines = []
        for line_sev, line in filtered[-400:]:
            esc = html.escape(line)
            if line_sev == "ERROR":
                rendered_lines.append(f'<span style="color:{TOKENS["error"]};">{esc}</span>')
            elif line_sev == "WARN":
                rendered_lines.append(f'<span style="color:{TOKENS["warning"]};">{esc}</span>')
            elif line_sev == "EVENT":
                rendered_lines.append(f'<span style="color:{TOKENS["accent"]};">{esc}</span>')
            else:
                rendered_lines.append(esc)

        body = "\n".join(rendered_lines) if rendered_lines else "No log entries match the current filter."
        st.markdown(f'<div class="nv-log-box">{body}</div>', unsafe_allow_html=True)

        d1, d2 = st.columns([1, 3])
        with d1:
            if raw_lines:
                st.download_button(
                    "Download events.log",
                    data="\n".join(raw_lines),
                    file_name=f"{out_dir.name}_events.log",
                    mime="text/plain",
                    width="stretch",
                )
        with d2:
            if proc_lines:
                with st.expander("Subprocess stdout / stderr"):
                    st.code("\n".join(proc_lines), language="text")

    with tab_metrics:
        metrics = load_metrics(out_dir)
        events = load_events_jsonl(out_dir)
        if metrics:
            st.markdown('<div class="nv-kicker">METRICS.JSON & PERFORMANCE INTELLIGENCE</div>', unsafe_allow_html=True)
            st.json(metrics)
        else:
            st.info("metrics.json not yet available for this directory (written cleanly when run.py exits).")

        if events:
            st.markdown('<div class="nv-kicker" style="margin-top:0.8rem;">EVENTS.JSONL STREAM</div>', unsafe_allow_html=True)
            st.code("\n".join(json.dumps(e) for e in events[:50]), language="json")

    with tab_history:
        dirs = list_output_dirs()
        hist = []
        for d in dirs[:30]:
            m = load_metrics(d)
            pi = (m.get("performance_intelligence") or {}) if m else {}
            hist.append(
                {
                    "Output Dir": d.name,
                    "Frames": int(m["frames_processed"]) if m and m.get("frames_processed") is not None else None,
                    "FPS": float(m["fps"]) if m and m.get("fps") is not None else None,
                    "p50 (ms)": float(m["latency_ms_p50"]) if m and m.get("latency_ms_p50") is not None else None,
                    "YOLO Calls": int(pi["yolo_calls"]) if pi.get("yolo_calls") is not None else None,
                    "ArcFace Cached Skips": int(pi["arcface_skipped_cached"]) if pi.get("arcface_skipped_cached") is not None else None,
                }
            )
        if hist:
            st.dataframe(pd.DataFrame(hist), width="stretch", hide_index=True)
        else:
            st.info("No previous run directories found under out/.")

