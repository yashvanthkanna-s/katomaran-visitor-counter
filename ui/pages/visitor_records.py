"""Visitor Records page: inspect SQLite/JSONL visitor events and cropped face images."""
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from ui.components.layout import render_header
from ui.services.data_loader import load_db_snapshot, load_events_jsonl
from ui.styles.theme import TOKENS


def render(out_dir: Path, job_telemetry: dict | None):
    running = bool(job_telemetry and job_telemetry.get("running"))
    render_header(
        title="Visitor records.",
        subtitle=f"Audited entry/exit database records and saved crops in {out_dir.name}.",
        status_label="Live Updating" if running else "Synced",
        status_tone="accent" if running else "success",
    )

    visitors_cnt, db_events = load_db_snapshot(out_dir)
    events = db_events if db_events else load_events_jsonl(out_dir)

    if not events:
        st.markdown(
            f'<div class="nv-panel" style="color:{TOKENS["text_muted"]};">'
            'No visitor events found in this output directory. Run a video on Live Monitor or choose an existing output directory.'
            '</div>',
            unsafe_allow_html=True,
        )
        return

    c1, c2, c3, c4 = st.columns([1.2, 1.0, 1.0, 0.8], gap="medium")
    with c1:
        search_id = st.text_input("Search Visitor ID", placeholder="e.g. 1 or 3").strip()
    with c2:
        event_filter = st.selectbox("Event Type", ["All", "entry", "exit"])
    with c3:
        sort_order = st.selectbox("Sort Timestamp", ["Ascending (Video Time)", "Descending (Video Time)"])
    with c4:
        st.markdown(
            f"""
            <div class="nv-panel" style="padding:0.55rem 0.85rem;text-align:right;margin-top:0.2rem;">
              <div class="nv-kicker" style="margin-bottom:0.1rem;">VISITORS</div>
              <div class="nv-mono" style="font-size:1.15rem;color:{TOKENS['accent']};font-weight:600;">
                {visitors_cnt if visitors_cnt is not None else len({e['face_id'] for e in events})}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    filtered = events
    if search_id:
        filtered = [e for e in filtered if str(e.get("face_id")) == search_id or search_id in str(e.get("face_id"))]
    if event_filter != "All":
        filtered = [e for e in filtered if e.get("event") == event_filter]

    filtered = sorted(
        filtered,
        key=lambda e: float(e.get("video_time_s", 0.0)),
        reverse=("Descending" in sort_order),
    )

    rows = []
    for e in filtered:
        crop_rel = e.get("crop", "")
        crop_exists = (out_dir / crop_rel).is_file() if crop_rel else False
        rows.append(
            {
                "Visitor ID": e.get("face_id"),
                "Event": str(e.get("event", "")).upper(),
                "Video Time (s)": round(float(e.get("video_time_s", 0.0)), 2),
                "Crop Status": "Available" if crop_exists else "Missing",
                "BBox [x1,y1,x2,y2]": str(e.get("bbox", [])),
                "Created At": e.get("created_at", "—"),
                "Crop Path": crop_rel,
            }
        )

    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.markdown('<hr class="nv-divider">', unsafe_allow_html=True)
    st.markdown('<div class="nv-kicker">FACE CROP PREVIEW GALLERY</div>', unsafe_allow_html=True)

    if not filtered:
        st.info("No matching records for the selected filter.")
        return

    preview_items = filtered[:12]
    cols = st.columns(6, gap="small")
    for idx, ev in enumerate(preview_items):
        col = cols[idx % 6]
        crop_rel = ev.get("crop", "")
        crop_path = out_dir / crop_rel if crop_rel else None
        with col:
            st.markdown(
                f'<div class="nv-mono" style="font-size:0.70rem;color:{TOKENS["text_secondary"]};margin-bottom:0.25rem;">'
                f'#{ev["face_id"]} {ev["event"].upper()} · {float(ev["video_time_s"]):.2f}s</div>',
                unsafe_allow_html=True,
            )
            if crop_path and crop_path.is_file():
                try:
                    img = Image.open(crop_path)
                    st.image(img, use_container_width=True)
                except Exception:
                    st.caption("Decode error")
            else:
                st.caption("Crop missing")

