"""Overview page: editorial visitor intelligence, KPIs, benchmark comparison, and recent activity."""
from pathlib import Path

import pandas as pd
import streamlit as st

from ui.components.charts import render_pair_bars_panel
from ui.components.layout import render_header, status_pill
from ui.services.data_loader import (
    load_benchmarks,
    load_config_raw,
    load_db_snapshot,
    load_events_jsonl,
    load_metrics,
    model_status,
)
from ui.styles.theme import TOKENS
from ui.utils.formatting import fmt_num


def render(out_dir: Path, job_telemetry: dict | None):
    cfg = load_config_raw()
    metrics = load_metrics(out_dir)
    db_visitors, db_events = load_db_snapshot(out_dir)
    jsonl_events = load_events_jsonl(out_dir)
    benchmarks = load_benchmarks()
    mstat = model_status(cfg)

    running = bool(job_telemetry and job_telemetry.get("running"))
    render_header(
        title="Visitor intelligence.",
        subtitle="Real-time detection, tracking and recognition analytics.",
        status_label="Active Pipeline" if running else ("Run Loaded" if metrics else "Standby"),
        status_tone="accent" if running else ("success" if metrics else "muted"),
    )

    visitors_val = db_visitors if db_visitors is not None else (len({e["face_id"] for e in jsonl_events}) if jsonl_events else None)
    fps_val = metrics.get("fps") if metrics else None
    p50_val = metrics.get("latency_ms_p50") if metrics else None

    # Peak RAM from live process or saved scorecard if present
    peak_ram = None
    if job_telemetry and job_telemetry.get("rss_mb") is not None:
        peak_ram = job_telemetry["rss_mb"]
    else:
        sc_path = out_dir / "scorecard.json"
        if sc_path.exists():
            from ui.services.data_loader import load_scorecard
            sc = load_scorecard(out_dir)
            if sc:
                peak_ram = sc.get("memory_mb", {}).get("peak")

    # Asymmetric editorial KPI layout: hero visitor metric + 3-column telemetry strip
    c_hero, c_strip = st.columns([1.05, 2.35], gap="medium")
    with c_hero:
        st.markdown(
            f"""
            <div class="nv-kpi-hero">
              <div class="nv-kicker">UNIQUE VISITORS</div>
              <div class="nv-num-hero">{visitors_val if visitors_val is not None else '—'}</div>
              <div style="font-size:0.82rem;color:{TOKENS['text_secondary']};margin-top:0.35rem;">
                {len(db_events) if db_events else len(jsonl_events)} logged entry/exit events in
                <span class="nv-mono" style="color:{TOKENS['text_primary']};">{out_dir.name}</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_strip:
        fps_str = fmt_num(fps_val, " fps", 2, "Waiting for metrics")
        p50_str = fmt_num(p50_val, " ms", 1, "Waiting for metrics")
        ram_str = fmt_num(peak_ram, " MB", 0, "Waiting for metrics")
        st.markdown(
            f"""
            <div class="nv-kpi-strip" style="height:100%;">
              <div class="nv-kpi-cell">
                <div class="nv-kicker">PROCESSING FPS</div>
                <div class="nv-num" style="color:{TOKENS['accent'] if fps_val else TOKENS['text_muted']};
                                           font-size:{'2.05rem' if fps_val else '1.05rem'};">{fps_str}</div>
                <div class="nv-mono" style="font-size:0.72rem;color:{TOKENS['text_muted']};margin-top:0.35rem;">
                  {f"{metrics.get('frames_processed', 0)} frames" if metrics else "Written on completion"}
                </div>
              </div>
              <div class="nv-kpi-cell">
                <div class="nv-kicker">P50 LATENCY</div>
                <div class="nv-num" style="font-size:{'2.05rem' if p50_val else '1.05rem'};
                                           color:{TOKENS['text_primary'] if p50_val else TOKENS['text_muted']};">{p50_str}</div>
                <div class="nv-mono" style="font-size:0.72rem;color:{TOKENS['text_muted']};margin-top:0.35rem;">
                  {f"p95 {metrics.get('latency_ms_p95')} ms" if metrics else "Read-to-finish"}
                </div>
              </div>
              <div class="nv-kpi-cell">
                <div class="nv-kicker">MEMORY FOOTPRINT</div>
                <div class="nv-num" style="font-size:{'2.05rem' if peak_ram is not None else '1.05rem'};
                                           color:{TOKENS['text_primary'] if peak_ram is not None else TOKENS['text_muted']};">{ram_str}</div>
                <div class="nv-mono" style="font-size:0.72rem;color:{TOKENS['text_muted']};margin-top:0.35rem;">
                  {"Live RSS" if running else "Scorecard peak RSS"}
                </div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<hr class="nv-divider">', unsafe_allow_html=True)

    col_left, col_right = st.columns([1.05, 1.35], gap="large")
    with col_left:
        st.markdown('<div class="nv-kicker">SYSTEM & RUNTIME STATE</div>', unsafe_allow_html=True)
        models_ok = all(mstat.values()) if mstat else False
        active_profile = (st.session_state.get("last_run_profile") or cfg.get("execution_profile", "balanced")).upper()
        active_source = st.session_state.get("last_run_source") or "No active run started in session"
        run_id = job_telemetry.get("run_id") if job_telemetry else "—"
        proc_state = "RUNNING" if running else ("COMPLETED" if metrics else "IDLE")

        st.markdown(
            f"""
            <div class="nv-panel">
              <div class="nv-kv-row"><span style="color:{TOKENS['text_secondary']};">Execution Profile</span>
                <span class="nv-mono" style="color:{TOKENS['accent']};">{active_profile}</span></div>
              <div class="nv-kv-row"><span style="color:{TOKENS['text_secondary']};">Execution Provider</span>
                <span class="nv-mono">CPUExecutionProvider (No CUDA)</span></div>
              <div class="nv-kv-row"><span style="color:{TOKENS['text_secondary']};">ONNX Models</span>
                <span>{status_pill("YOLOv8n-face + ArcFace Ready" if models_ok else "Model Missing", "success" if models_ok else "error")}</span></div>
              <div class="nv-kv-row"><span style="color:{TOKENS['text_secondary']};">Processing Status</span>
                <span class="nv-mono">{proc_state}</span></div>
              <div class="nv-kv-row"><span style="color:{TOKENS['text_secondary']};">Video Source</span>
                <span class="nv-mono" style="font-size:0.78rem;">{Path(active_source).name if '://' not in active_source else active_source}</span></div>
              <div class="nv-kv-row"><span style="color:{TOKENS['text_secondary']};">Current Run ID</span>
                <span class="nv-mono" style="font-size:0.78rem;">{run_id}</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_right:
        st.markdown('<div class="nv-kicker">BENCHMARK DELTA — RECORD_20250620_190324.MP4 (SAVED EVAL.PY DATA)</div>',
                    unsafe_allow_html=True)
        b_data = (benchmarks.get("baseline") or {}).get("videos", {}).get("record_20250620_190324.mp4", {}).get("scorecard", {})
        o_data = (benchmarks.get("optimized") or {}).get("videos", {}).get("record_20250620_190324.mp4", {}).get("scorecard", {})
        if b_data and o_data:
            b_fps, o_fps = b_data["fps"], o_data["speed"]["fps"]
            b_wall, o_wall = b_data["wall_s_end_to_end"], o_data["speed"]["wall_s_end_to_end"]
            b_ram, o_ram = b_data["peak_rss_mb"], o_data["memory_mb"]["peak"]
            b_p50, o_p50 = b_data["latency_ms_p50"], o_data["latency_ms"]["p50"]
            render_pair_bars_panel([
                ("Throughput (FPS)", b_fps, o_fps, " fps", f"+{(o_fps/b_fps - 1)*100:.1f}% ({o_fps/b_fps:.2f}x)"),
                ("Processing Time", b_wall, o_wall, " s", f"-{(b_wall - o_wall)/b_wall*100:.1f}% runtime"),
                ("Peak Memory (RSS)", b_ram, o_ram, " MB", f"-{(b_ram - o_ram)/b_ram*100:.1f}% RAM"),
                ("Median Latency (p50)", b_p50, o_p50, " ms", f"-{(b_p50 - o_p50)/b_p50*100:.1f}% latency"),
            ])
        else:
            st.info("Saved benchmark files not found in results/.")

    st.markdown('<hr class="nv-divider">', unsafe_allow_html=True)
    st.markdown('<div class="nv-kicker">RECENT VISITOR ACTIVITY</div>', unsafe_allow_html=True)
    events = db_events[:12] if db_events else list(reversed(jsonl_events[-12:]))
    if events:
        rows = [
            {
                "Visitor ID": f"#{e['face_id']}",
                "Event": e["event"].upper(),
                "Video Time (s)": f"{float(e['video_time_s']):.2f}",
                "BBox": str(e["bbox"]),
                "Crop": e["crop"],
            }
            for e in events
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.markdown('<div class="nv-panel" style="color:#768176;">No visitor events recorded in this output directory yet.</div>',
                    unsafe_allow_html=True)

