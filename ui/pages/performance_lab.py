"""Performance Lab page: verified benchmark comparisons and engineering breakdown."""
from pathlib import Path

import pandas as pd
import streamlit as st

from ui.components.charts import render_pair_bars_panel
from ui.components.layout import render_header
from ui.services.data_loader import load_benchmarks
from ui.styles.theme import TOKENS

IMPROVEMENTS = [
    (
        "Persistent ONNX Runtime Sessions",
        "Eliminates per-frame InferenceSession reconstruction in Detector.detect(), loading YOLOv8n-face once at startup.",
    ),
    (
        "Physical-Core CPU Thread Tuning",
        "Targets physical cores (8) rather than logical SMT threads (16): PAR-2 (intra=8, inter=2) for YOLO and ORT_SEQUENTIAL (intra=8, inter=1) for ArcFace.",
    ),
    (
        "Adaptive Detection Scheduling",
        "Pure-NumPy 2x2 MotionProbe + tracker state machine stretches idle scenes (skip=6 in balanced, 10 in performance) while keeping empty-motion skip=2 in balanced (6 in performance), waking immediately on movement.",
    ),
    (
        "Track-Aware Recognition Caching",
        "Pre-filters low-quality faces before warpAffine/Laplacian and caches confirmed embeddings with invalidation on crossing tracks, scale jumps, or interval expiry.",
    ),
    (
        "Velocity-Assisted IoU Tracking",
        "EMA center-velocity projection prevents premature track drops across skipped cycles and detects overlapping tracks for identity safety.",
    ),
    (
        "Bounded Prefetch & Async Frame I/O",
        "Reduces prefetch queue from 48 to 4 (1 for RTSP), slashing 4K RAM by 55% and moving 4K PNG writes onto a bounded background queue.",
    ),
    (
        "Crash-Safe Storage Ordering",
        "Writes JPEG crops atomically via .tmp.jpg + os.replace() before SQLite commit, resolving the baseline --kill-after failure.",
    ),
]


def render(out_dir: Path, job_telemetry: dict | None):
    render_header(
        title="Performance lab.",
        subtitle="Saved eval.py benchmark results (distinct from live monitor telemetry).",
        status_label="Saved Benchmarks",
        status_tone="muted",
    )

    benchmarks = load_benchmarks()
    b_all = (benchmarks.get("baseline") or {}).get("videos", {})
    o_all = (benchmarks.get("optimized") or {}).get("videos", {})
    profiles = (benchmarks.get("optimized") or {}).get("execution_profiles", {})
    ds23 = benchmarks.get("dataset_23")

    st.markdown(
        f"""
        <div class="nv-panel-elev" style="margin-bottom:1.2rem;border-left:2px solid {TOKENS['accent']};">
          <div class="nv-kicker" style="color:{TOKENS['accent']};">MEASUREMENT INTEGRITY NOTICE</div>
          <div style="font-size:0.86rem;color:{TOKENS['text_secondary']};">
            All figures below are static saved outputs from <span class="nv-mono">results/baseline_results.json</span>,
            <span class="nv-mono">results/optimized_results.json</span>, and <span class="nv-mono">eval.py</span>
            scorecards on an 8-core / 16-thread laptop CPU (<span class="nv-mono">CPUExecutionProvider</span>).
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    pair_keys = ["record_20250620_190324.mp4", "record_20250620_183903.mp4", "video_sample1.mp4"]
    table_rows = []
    for vid in pair_keys:
        bs = (b_all.get(vid) or {}).get("scorecard")
        os_sc = (o_all.get(vid) or {}).get("scorecard")
        if not bs or not os_sc:
            continue
        sp = os_sc["speed"]
        mem = os_sc["memory_mb"]
        lat = os_sc["latency_ms"]
        oc = os_sc["output_check"]
        table_rows.append(
            {
                "Video": vid,
                "Orig FPS": bs["fps"],
                "Opt FPS (Balanced)": sp["fps"],
                "FPS Gain": f"+{(sp['fps']/bs['fps']-1)*100:.1f}% ({sp['fps']/bs['fps']:.2f}x)",
                "Orig Time (s)": bs["wall_s_end_to_end"],
                "Opt Time (s)": sp["wall_s_end_to_end"],
                "Time Saved": f"-{(bs['wall_s_end_to_end']-sp['wall_s_end_to_end'])/bs['wall_s_end_to_end']*100:.1f}%",
                "Orig RAM (MB)": bs["peak_rss_mb"],
                "Opt RAM (MB)": mem["peak"],
                "RAM Saved": f"-{(bs['peak_rss_mb']-mem['peak'])/bs['peak_rss_mb']*100:.1f}%",
                "p50 Lat (ms)": f"{bs['latency_ms_p50']} -> {lat['p50']}",
                "Visitors (Orig/Opt)": f"{bs['visitors']} / {oc['visitors']}",
            }
        )

    if table_rows:
        st.markdown('<div class="nv-kicker">ORIGINAL VS. OPTIMIZED (BALANCED DEFAULT)</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)

    st.markdown('<hr class="nv-divider">', unsafe_allow_html=True)
    col_a, col_b = st.columns([1.15, 0.85], gap="large")
    with col_a:
        st.markdown('<div class="nv-kicker">VISUAL COMPARISON BY BENCHMARK VIDEO</div>', unsafe_allow_html=True)
        chosen_vid = st.selectbox("Select Benchmark Video", [v for v in pair_keys if v in b_all and v in o_all])
        if chosen_vid:
            bs = b_all[chosen_vid]["scorecard"]
            os_sc = o_all[chosen_vid]["scorecard"]
            render_pair_bars_panel([
                ("Average FPS", bs["fps"], os_sc["speed"]["fps"], " fps", f"{os_sc['speed']['fps']/bs['fps']:.2f}x speedup"),
                ("End-to-End Runtime", bs["wall_s_end_to_end"], os_sc["speed"]["wall_s_end_to_end"], " s",
                 f"-{(bs['wall_s_end_to_end']-os_sc['speed']['wall_s_end_to_end'])/bs['wall_s_end_to_end']*100:.1f}%"),
                ("Peak RSS Memory", bs["peak_rss_mb"], os_sc["memory_mb"]["peak"], " MB",
                 f"-{(bs['peak_rss_mb']-os_sc['memory_mb']['peak'])/bs['peak_rss_mb']*100:.1f}%"),
                ("Median Latency (p50)", bs["latency_ms_p50"], os_sc["latency_ms"]["p50"], " ms",
                 f"-{(bs['latency_ms_p50']-os_sc['latency_ms']['p50'])/bs['latency_ms_p50']*100:.1f}%"),
            ])

    with col_b:
        st.markdown('<div class="nv-kicker">EXECUTION PROFILES (RECORD_20250620_190324.MP4)</div>', unsafe_allow_html=True)
        prof_rows = []
        for pname in ["accuracy", "balanced", "performance"]:
            sc = (profiles.get(pname) or {}).get("record_20250620_190324.mp4")
            if sc:
                prof_rows.append(
                    {
                        "Profile": pname.upper(),
                        "FPS": sc["speed"]["fps"],
                        "Real-Time": f"{sc['speed']['x_real_time']}x",
                        "Time (s)": sc["speed"]["wall_s_end_to_end"],
                        "p50 (ms)": sc["latency_ms"]["p50"],
                        "RAM (MB)": sc["memory_mb"]["peak"],
                        "Visitors": sc["output_check"]["visitors"],
                    }
                )
        if prof_rows:
            st.dataframe(pd.DataFrame(prof_rows), width="stretch", hide_index=True)

        if ds23 and ds23.get("videos"):
            st.markdown('<div class="nv-kicker" style="margin-top:1rem;">FULL 23-VIDEO DATASET COVERAGE</div>',
                        unsafe_allow_html=True)
            vids_23 = ds23["videos"]
            st.markdown(
                f"""
                <div class="nv-panel">
                  <div class="nv-kv-row"><span>Videos Evaluated</span><span class="nv-mono">{ds23['total_videos']} / 23</span></div>
                  <div class="nv-kv-row"><span>Output Checks Passed</span><span class="nv-mono" style="color:{TOKENS['success']};">{ds23['passed_count']} / {ds23['total_videos']}</span></div>
                  <div class="nv-kv-row"><span>Zero-Visitor Videos</span><span class="nv-mono">{len(ds23.get('zero_visitor_videos', []))}</span></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown('<hr class="nv-divider">', unsafe_allow_html=True)
    st.markdown('<div class="nv-kicker">ENGINEERING IMPROVEMENTS IMPLEMENTED</div>', unsafe_allow_html=True)
    imp_cols = st.columns(2, gap="medium")
    for idx, (title, desc) in enumerate(IMPROVEMENTS):
        with imp_cols[idx % 2]:
            st.markdown(
                f"""
                <div class="nv-panel" style="margin-bottom:0.65rem;padding:0.85rem 1rem;">
                  <div style="font-size:0.88rem;font-weight:600;color:{TOKENS['text_primary']};margin-bottom:0.25rem;">
                    <span class="nv-mono" style="color:{TOKENS['accent']};font-size:0.76rem;margin-right:0.45rem;">0{idx+1}</span>{title}
                  </div>
                  <div style="font-size:0.82rem;color:{TOKENS['text_secondary']};line-height:1.45;">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

