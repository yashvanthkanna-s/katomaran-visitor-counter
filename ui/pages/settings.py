"""Settings page: inspect and safely validate real backend configuration options."""
import json
from pathlib import Path

import streamlit as st

from ui.components.layout import render_header
from ui.services.data_loader import CONFIG_PATH, OUT_ROOT, PROJECT_ROOT, load_config_raw
from ui.styles.theme import TOKENS


def _validate_cfg_values(skip, det_size, num_threads, prefetch, rec_interval, det_conf, match_thresh):
    errs = []
    if det_size < 32 or det_size % 32 != 0:
        errs.append("det_input_size must be a positive multiple of 32.")
    if skip < 1:
        errs.append("detection_frame_skip must be >= 1.")
    if num_threads < 0:
        errs.append("num_threads must be >= 0 (0 = auto physical cores).")
    if prefetch < 1:
        errs.append("prefetch_frames must be >= 1.")
    if rec_interval < 0.0:
        errs.append("recognition_interval_s must be >= 0.")
    if not (0.0 < det_conf <= 1.0):
        errs.append("det_conf must be in (0, 1].")
    if not (-1.0 <= match_thresh <= 1.0):
        errs.append("match_threshold must be in [-1, 1].")
    return errs


def render(out_dir: Path, job_telemetry: dict | None):
    running = bool(job_telemetry and job_telemetry.get("running"))
    render_header(
        title="Settings.",
        subtitle="Validated backend parameters from config.json (no silent backend mutations).",
        status_label="Locked During Run" if running else "Read-Sync",
        status_tone="warning" if running else "success",
    )

    cfg = load_config_raw()
    if not cfg:
        st.error("Unable to read config.json.")
        return

    c_left, c_right = st.columns([1.2, 0.8], gap="large")

    with c_left:
        st.markdown('<div class="nv-kicker">BACKEND PARAMETERS (EXACT CONFIG.JSON SCHEMA)</div>', unsafe_allow_html=True)
        with st.form("cfg_override_form"):
            r1, r2 = st.columns(2)
            with r1:
                exec_profile = st.selectbox(
                    "Default Execution Profile",
                    ["balanced", "accuracy", "performance"],
                    index=["balanced", "accuracy", "performance"].index(cfg.get("execution_profile", "balanced")),
                    help="Preset applied when --profile is selected or used as default.",
                )
                det_skip = st.number_input(
                    "detection_frame_skip",
                    min_value=1,
                    max_value=30,
                    value=int(cfg.get("detection_frame_skip", 2)),
                    help="Base interval between detection frames (1 = every frame).",
                )
                det_size = st.selectbox(
                    "det_input_size (px)",
                    [640, 512, 480],
                    index=[640, 512, 480].index(int(cfg.get("det_input_size", 640))) if int(cfg.get("det_input_size", 640)) in [640, 512, 480] else 0,
                    help="YOLOv8n-face input resolution (640 recommended; 512 can drop ~40px faces).",
                )
                num_threads = st.number_input(
                    "num_threads (0 = auto physical cores)",
                    min_value=0,
                    max_value=32,
                    value=int(cfg.get("num_threads", 0)),
                    help="CPU threads for ONNX Runtime and OpenCV. 0 resolves physical core count.",
                )
            with r2:
                prefetch = st.number_input(
                    "prefetch_frames",
                    min_value=1,
                    max_value=48,
                    value=int(cfg.get("prefetch_frames", 4)),
                    help="Decoded file-frame buffer depth (LiveSource RTSP always uses 1).",
                )
                adaptive = st.checkbox(
                    "adaptive_detection",
                    value=bool(cfg.get("adaptive_detection", True)),
                    help="Stretch detection cadence on idle/steady scenes; wake immediately on motion.",
                )
                emb_cache = st.checkbox(
                    "embedding_cache_enabled",
                    value=bool(cfg.get("embedding_cache_enabled", True)),
                    help="Reuse confirmed track embeddings with crossover/scale/time invalidation.",
                )
                rec_interval = st.number_input(
                    "recognition_interval_s",
                    min_value=0.0,
                    max_value=10.0,
                    step=0.1,
                    value=float(cfg.get("recognition_interval_s", 1.0)),
                    help="Maximum seconds between ArcFace refreshes on a locked track.",
                )

            c_det, c_mat = st.columns(2)
            with c_det:
                det_conf = st.slider("det_conf", 0.1, 0.95, float(cfg.get("det_conf", 0.5)), 0.05)
            with c_mat:
                match_thresh = st.slider("match_threshold", 0.1, 0.9, float(cfg.get("match_threshold", 0.4)), 0.05)

            out_dir_pref = st.text_input(
                "Default Output Directory",
                value=str(st.session_state.get("out_dir_str", "out/ui_run")),
            )

            b1, b2 = st.columns(2)
            with b1:
                save_session_btn = st.form_submit_button("Apply as Session Override", type="primary", disabled=running)
            with b2:
                clear_override_btn = st.form_submit_button("Use Repository config.json", type="secondary", disabled=running)

        if save_session_btn:
            errs = _validate_cfg_values(det_skip, det_size, num_threads, prefetch, rec_interval, det_conf, match_thresh)
            if errs:
                for e in errs:
                    st.error(e)
            else:
                override = dict(cfg)
                override.update(
                    {
                        "execution_profile": exec_profile,
                        "detection_frame_skip": int(det_skip),
                        "det_input_size": int(det_size),
                        "num_threads": int(num_threads),
                        "prefetch_frames": int(prefetch),
                        "adaptive_detection": bool(adaptive),
                        "embedding_cache_enabled": bool(emb_cache),
                        "recognition_interval_s": float(rec_interval),
                        "det_conf": float(det_conf),
                        "match_threshold": float(match_thresh),
                        "models": {
                            k: str((PROJECT_ROOT / v).resolve()) if not Path(v).is_absolute() else v
                            for k, v in cfg["models"].items()
                        },
                    }
                )
                OUT_ROOT.mkdir(parents=True, exist_ok=True)
                override_path = OUT_ROOT / "_ui_override_config.json"
                override_path.write_text(json.dumps(override, indent=2), encoding="utf-8")
                st.session_state["override_config_path"] = str(override_path)
                st.session_state["out_dir_str"] = out_dir_pref
                st.success("Session override config validated and staged (repository config.json remains untouched).")

        if clear_override_btn:
            st.session_state.pop("override_config_path", None)
            st.session_state["out_dir_str"] = out_dir_pref
            st.info("Switched back to repository config.json.")

    with c_right:
        st.markdown('<div class="nv-kicker">EFFECTIVE CONFIGURATION STATE</div>', unsafe_allow_html=True)
        active_cfg_path = st.session_state.get("override_config_path") or str(CONFIG_PATH)
        st.markdown(
            f"""
            <div class="nv-panel" style="margin-bottom:0.85rem;">
              <div class="nv-kv-row"><span style="color:{TOKENS['text_secondary']};">Config Source</span>
                <span class="nv-mono" style="font-size:0.75rem;">{Path(active_cfg_path).name}</span></div>
              <div class="nv-kv-row"><span style="color:{TOKENS['text_secondary']};">Detector Model</span>
                <span class="nv-mono" style="font-size:0.75rem;">{cfg['models']['detector']}</span></div>
              <div class="nv-kv-row"><span style="color:{TOKENS['text_secondary']};">Recognizer Model</span>
                <span class="nv-mono" style="font-size:0.75rem;">{cfg['models']['recognizer']}</span></div>
              <div class="nv-kv-row"><span style="color:{TOKENS['text_secondary']};">Mirror Fallback</span>
                <span class="nv-mono">{cfg.get('mirror_fallback', 'auto')}</span></div>
              <div class="nv-kv-row"><span style="color:{TOKENS['text_secondary']};">Min Quality / Face Px</span>
                <span class="nv-mono">{cfg.get('registration_min_quality')} / {cfg.get('min_face_px')}px</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.expander("Raw config.json"):
            st.json(cfg)

