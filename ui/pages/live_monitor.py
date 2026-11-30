"""Live Monitor page: launch/stop run.py, monitor real process telemetry, logs, and metrics."""
import html
from pathlib import Path

import streamlit as st

from ui.components.layout import render_header, status_pill
from ui.services.backend_runner import start_backend_run, stop_backend_run
from ui.services.data_loader import (
    CONFIG_PATH,
    DATA_DIR,
    PROJECT_ROOT,
    list_videos,
    load_db_snapshot,
    load_events_log,
    load_metrics,
)
from ui.styles.theme import TOKENS
from ui.utils.formatting import fmt_num, safe_rel_out


def _render_telemetry_panel(resolved_out: Path):
    job = st.session_state.get("active_job")
    job_telemetry = job.telemetry() if job is not None else None
    running = bool(job_telemetry and job_telemetry.get("running"))

    # If job just finished during fragment refresh, trigger one full-app rerun to unlock controls.
    was_running = st.session_state.get("_was_running", False)
    st.session_state["_was_running"] = running
    if was_running and not running:
        st.rerun(scope="app")

    metrics = load_metrics(resolved_out)
    visitors_cnt, db_events = load_db_snapshot(resolved_out)
    pi = (metrics or {}).get("performance_intelligence", {})

    fps_disp = fmt_num((metrics or {}).get("fps"), " fps", 2, "Running..." if running else "Waiting for metrics")
    frames_disp = (
        f"{metrics['frames_processed']} / {metrics['frames_read']}"
        if metrics and "frames_processed" in metrics
        else ("Scanning..." if running else "Waiting for metrics")
    )
    vis_disp = str(visitors_cnt) if visitors_cnt is not None else ("0" if running else "Waiting for metrics")
    mem_disp = (
        f"{job_telemetry['rss_mb']} MB"
        if running and job_telemetry and job_telemetry.get("rss_mb") is not None
        else ("Sampling..." if running else "Waiting for metrics")
    )
    det_ms = fmt_num(pi.get("yolo_time_ms"), " ms", 1, f"{job_telemetry['elapsed_s']}s elapsed" if running and job_telemetry else "Waiting for metrics")
    rec_ms = fmt_num(pi.get("arcface_time_ms"), " ms", 1, f"{len(db_events)} events" if running else "Waiting for metrics")
    state_badge = (
        status_pill(f"Running ({job_telemetry['elapsed_s']}s)", "accent")
        if running and job_telemetry
        else (
            status_pill(f"Exited ({job_telemetry['returncode']})", "success" if job_telemetry["returncode"] == 0 else "error")
            if job_telemetry and job_telemetry.get("returncode") is not None
            else status_pill("Idle", "muted")
        )
    )

    st.markdown('<div class="nv-kicker">PIPELINE TELEMETRY</div>', unsafe_allow_html=True)
    if running and job_telemetry:
        st.markdown(
            f"""
            <div class="nv-panel-elev" style="border-left:3px solid {TOKENS['accent']};margin-bottom:0.85rem;">
              <div class="nv-mono" style="font-size:0.80rem;color:{TOKENS['accent']};font-weight:600;">
                ● RUNNING ON CPU — {job_telemetry.get('elapsed_s', 0.0)}s ELAPSED
              </div>
              <div style="font-size:0.82rem;color:{TOKENS['text_secondary']};margin-top:0.25rem;">
                Loading ONNX sessions and scanning frames into <span class="nv-mono">{resolved_out.name}</span>.
                Entry/exit events stream below; final FPS and latency appear on completion.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif job_telemetry and job_telemetry.get("returncode") == 0 and metrics:
        st.markdown(
            f"""
            <div class="nv-panel-elev" style="border-left:3px solid {TOKENS['success']};margin-bottom:0.85rem;">
              <div class="nv-mono" style="font-size:0.80rem;color:{TOKENS['success']};font-weight:600;">
                ✓ COMPLETED IN {job_telemetry.get('elapsed_s', 0.0)}s — {metrics.get('frames_processed')} FRAMES AT {metrics.get('fps')} FPS
              </div>
              <div style="font-size:0.82rem;color:{TOKENS['text_secondary']};margin-top:0.25rem;">
                Saved <span class="nv-mono">{visitors_cnt if visitors_cnt is not None else 0}</span> unique visitors and
                <span class="nv-mono">{len(db_events)}</span> events in <span class="nv-mono">{resolved_out.name}</span>.
                Switch to <strong style="color:{TOKENS['text_primary']};">Visitor Records</strong> to inspect crops.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif job_telemetry and job_telemetry.get("returncode") not in (None, 0):
        st.error(f"Pipeline exited with code {job_telemetry['returncode']}. Check process log below.")
    st.markdown(
        f"""
        <div class="nv-panel" style="margin-bottom:0.85rem;">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.9rem;">
            <span class="nv-mono" style="font-size:0.78rem;color:{TOKENS['text_secondary']};">
              OUT: {resolved_out.name}
            </span>
            {state_badge}
          </div>
          <div style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:0.75rem;
                      border-top:1px solid {TOKENS['border']};padding-top:0.85rem;">
            <div>
              <div class="nv-kicker">FPS</div>
              <div class="nv-num" style="font-size:1.35rem;color:{TOKENS['accent'] if metrics else TOKENS['text_muted']};">{fps_disp}</div>
            </div>
            <div>
              <div class="nv-kicker">FRAMES</div>
              <div class="nv-num" style="font-size:1.35rem;color:{TOKENS['text_primary'] if metrics else TOKENS['text_muted']};">{frames_disp}</div>
            </div>
            <div>
              <div class="nv-kicker">UNIQUE VISITORS</div>
              <div class="nv-num" style="font-size:1.35rem;color:{TOKENS['text_primary'] if visitors_cnt is not None else TOKENS['text_muted']};">{vis_disp}</div>
            </div>
            <div>
              <div class="nv-kicker">MEMORY (LIVE)</div>
              <div class="nv-num" style="font-size:1.15rem;color:{TOKENS['text_primary'] if running else TOKENS['text_muted']};">{mem_disp}</div>
            </div>
            <div>
              <div class="nv-kicker">DETECTION TIME</div>
              <div class="nv-num" style="font-size:1.15rem;color:{TOKENS['text_primary'] if pi else TOKENS['text_muted']};">{det_ms}</div>
            </div>
            <div>
              <div class="nv-kicker">RECOGNITION TIME</div>
              <div class="nv-num" style="font-size:1.15rem;color:{TOKENS['text_primary'] if pi else TOKENS['text_muted']};">{rec_ms}</div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if pi:
        st.markdown(
            f"""
            <div class="nv-panel-elev">
              <div class="nv-kicker">INFERENCE EFFICIENCY (ACTUAL RUN STATS)</div>
              <div class="nv-mono" style="font-size:0.78rem;color:{TOKENS['text_secondary']};line-height:1.7;">
                YOLO calls: <strong style="color:{TOKENS['text_primary']};">{pi.get('yolo_calls')}</strong>
                (mirror: {pi.get('yolo_mirror_calls')}, skipped frames: {pi.get('yolo_skipped_frames')})<br>
                ArcFace calls: <strong style="color:{TOKENS['text_primary']};">{pi.get('arcface_calls')}</strong>
                (cached skips: <span style="color:{TOKENS['accent']};">{pi.get('arcface_skipped_cached')}</span>,
                prefilter skips: {pi.get('arcface_skipped_prefilter')})
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return db_events, job_telemetry, running


def _render_bottom_tails(resolved_out: Path, db_events, job_telemetry):
    st.markdown('<hr class="nv-divider">', unsafe_allow_html=True)
    l_col, r_col = st.columns([1.15, 0.85], gap="large")
    with l_col:
        st.markdown('<div class="nv-kicker">BACKEND PROCESS OUTPUT & EVENTS.LOG TAIL</div>', unsafe_allow_html=True)
        tail = load_events_log(resolved_out, max_lines=25)
        proc_tail = (job_telemetry or {}).get("stdout_tail", [])[-10:]
        combined = proc_tail + (["--- events.log ---"] + tail if tail else [])
        if combined:
            log_text = html.escape("\n".join(combined))
        elif job_telemetry and job_telemetry.get("running"):
            log_text = (
                f"[active] run.py running on CPU ({job_telemetry.get('elapsed_s', 0.0)}s elapsed, "
                f"RSS {job_telemetry.get('rss_mb') or '...'} MB) — loading ONNX models / scanning frames..."
            )
        else:
            log_text = "Click Start Processing to run run.py and stream backend logs here."
        st.markdown(f'<div class="nv-log-box" style="max-height:240px;">{log_text}</div>', unsafe_allow_html=True)
    with r_col:
        st.markdown('<div class="nv-kicker">LATEST ENTRY / EXIT EVENTS</div>', unsafe_allow_html=True)
        if db_events:
            rows_html = "".join(
                f'<div class="nv-kv-row"><span class="nv-mono" style="color:{TOKENS["accent"] if e["event"] == "entry" else TOKENS["text_secondary"]};">'
                f'#{e["face_id"]} {e["event"].upper()}</span>'
                f'<span class="nv-mono" style="color:{TOKENS["text_muted"]};">{e["video_time_s"]:.2f}s</span></div>'
                for e in db_events[:6]
            )
            st.markdown(f'<div class="nv-panel">{rows_html}</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="nv-panel" style="color:#768176;">Waiting for entry/exit events...</div>',
                        unsafe_allow_html=True)


def render(out_dir: Path, job_telemetry: dict | None):
    job = st.session_state.get("active_job")
    running = bool(job_telemetry and job_telemetry.get("running"))

    render_header(
        title="Live monitor.",
        subtitle="Controlled execution of run.py via project virtual environment.",
        status_label="Processing Active" if running else "Ready",
        status_tone="accent" if running else "success",
    )

    videos = list_videos()
    video_options = [str(v.relative_to(PROJECT_ROOT)) for v in videos]

    c_ctrl, c_tel = st.columns([1.05, 1.35], gap="large")

    with c_ctrl:
        st.markdown('<div class="nv-kicker">JOB CONFIGURATION</div>', unsafe_allow_html=True)
        source_mode = st.radio(
            "Input Mode",
            ["Dataset Video", "Upload Video", "RTSP Stream URL"],
            horizontal=True,
            disabled=running,
        )

        selected_source = ""
        if source_mode == "Dataset Video":
            if video_options:
                default_idx = next(
                    (i for i, v in enumerate(video_options) if "video_sample1" in v),
                    next((i for i, v in enumerate(video_options) if "190324" in v), 0),
                )
                chosen_rel = st.selectbox("Video File (data/)", video_options, index=default_idx, disabled=running)
                selected_source = str(PROJECT_ROOT / chosen_rel)
            else:
                st.warning("No .mp4 files found in data/.")
        elif source_mode == "Upload Video":
            up = st.file_uploader("Upload MP4/AVI/MKV/MOV", type=["mp4", "avi", "mkv", "mov"], disabled=running)
            if up is not None:
                upload_dir = DATA_DIR / "uploads"
                upload_dir.mkdir(parents=True, exist_ok=True)
                safe_name = Path(up.name).name
                dest = upload_dir / safe_name
                if not dest.exists() or dest.stat().st_size != up.size:
                    dest.write_bytes(up.getbuffer())
                selected_source = str(dest)
                st.caption(f"Saved upload to `data/uploads/{safe_name}`")
        else:
            selected_source = st.text_input(
                "RTSP URL",
                placeholder="rtsp://user:password@camera-ip:554/stream1",
                disabled=running,
            ).strip()

        profile = st.selectbox(
            "Execution Profile",
            ["balanced", "accuracy", "performance"],
            index=0,
            disabled=running,
        )
        out_input = st.text_input(
            "Output Directory",
            value=str(st.session_state.get("out_dir_str", "out/ui_run")),
            disabled=running,
        )
        resolved_out = safe_rel_out(PROJECT_ROOT, out_input)
        st.session_state["out_dir_str"] = out_input
        st.session_state["selected_out_dir"] = resolved_out

        btn_col1, btn_col2, btn_col3 = st.columns([1, 1, 1])
        with btn_col1:
            start_clicked = st.button(
                "Start Processing",
                type="primary",
                disabled=running or not selected_source,
                width="stretch",
            )
        with btn_col2:
            stop_clicked = st.button(
                "Stop Safely",
                type="secondary",
                disabled=not running,
                width="stretch",
            )
        with btn_col3:
            if st.button("Refresh", type="secondary", width="stretch"):
                st.rerun()

        if start_clicked and not running and selected_source:
            cfg_override = st.session_state.get("override_config_path")
            cfg_to_use = Path(cfg_override) if cfg_override and Path(cfg_override).exists() else CONFIG_PATH
            new_job = start_backend_run(selected_source, profile, resolved_out, cfg_to_use)
            st.session_state["active_job"] = new_job
            st.session_state["_was_running"] = True
            st.session_state["last_run_profile"] = profile
            st.session_state["last_run_source"] = selected_source
            st.rerun()

        if running and job_telemetry:
            st.info(
                f"Processing `{Path(job.source).name}` ({job.profile}) → `{resolved_out.name}` "
                f"— {job_telemetry.get('elapsed_s', 0.0)}s elapsed"
            )

        if stop_clicked and running and job is not None:
            stop_backend_run(job)
            st.session_state["_was_running"] = False
            st.rerun()

    with c_tel:
        @st.fragment(run_every=2 if running else None)
        def _tel_fragment():
            _render_telemetry_panel(resolved_out)

        _tel_fragment()

    @st.fragment(run_every=2 if running else None)
    def _tail_fragment():
        j = st.session_state.get("active_job")
        tel = j.telemetry() if j is not None else None
        still_running = bool(tel and tel.get("running"))
        _, db_events = load_db_snapshot(resolved_out)
        _render_bottom_tails(resolved_out, db_events, tel)
        if still_running:
            st.markdown(
                f'<div class="nv-mono" style="font-size:0.72rem;color:{TOKENS["text_muted"]};margin-top:0.65rem;">'
                'Live monitoring active — telemetry refreshing every 2s.</div>',
                unsafe_allow_html=True,
            )

    _tail_fragment()
