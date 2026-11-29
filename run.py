"""Unique visitor counter.

    python run.py --source <video file | rtsp://...> --config config.json --out <dir>
"""
import argparse
import json
import os
import signal
import threading
from pathlib import Path

from vcount.models import load_models
from vcount.pipeline import Pipeline, run
from vcount.source import open_source
from vcount.store import Store


def validate_config(cfg):
    if int(cfg["det_input_size"]) < 32 or int(cfg["det_input_size"]) % 32 != 0:
        raise ValueError("det_input_size must be a positive multiple of 32")
    if int(cfg["detection_frame_skip"]) < 1:
        raise ValueError("detection_frame_skip must be >= 1")
    if not (0.0 < float(cfg["det_conf"]) <= 1.0):
        raise ValueError("det_conf must be in (0, 1]")
    if int(cfg["min_face_px"]) < 1:
        raise ValueError("min_face_px must be >= 1")
    if float(cfg["track_max_age_s"]) <= 0 or float(cfg["exit_grace_s"]) < 0:
        raise ValueError("track_max_age_s must be > 0 and exit_grace_s >= 0")
    if not (0.0 <= float(cfg["registration_min_quality"]) <= 1.0):
        raise ValueError("registration_min_quality must be in [0, 1]")
    if not (-1.0 <= float(cfg["match_threshold"]) <= 1.0):
        raise ValueError("match_threshold must be in [-1, 1]")
    mirror_mode = str(cfg.get("mirror_fallback", "auto")).lower()
    if mirror_mode not in {"auto", "always", "never"}:
        raise ValueError("mirror_fallback must be 'auto', 'always', or 'never'")


def load_config(path, profile=None):
    cfg = json.loads(Path(path).read_text())
    profiles = cfg.get("profiles") or {}
    chosen = profile or cfg.get("execution_profile")
    if profile and profile not in profiles:
        raise ValueError(f"unknown execution profile '{profile}'; available: {sorted(profiles)}")
    if chosen and chosen in profiles:
        # Apply profile settings when explicitly selected via CLI or when top-level keys match defaults.
        if profile:
            cfg.update(profiles[chosen])
    base = Path(path).resolve().parent
    cfg["models"] = {k: str(base / v) for k, v in cfg["models"].items()}
    validate_config(cfg)
    return cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="video file or rtsp:// URL")
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--out", required=True, help="output directory (rerunning into it continues it)")
    ap.add_argument("--profile", choices=["accuracy", "balanced", "performance"], default=None,
                    help="optional execution profile preset overriding config.json scheduling knobs")
    args = ap.parse_args()

    cfg = load_config(args.config, profile=args.profile)
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())

    store = Store(args.out)
    detector, embedder = load_models(cfg)
    pipeline = Pipeline(cfg, detector, embedder, store)
    source = open_source(args.source)
    try:
        metrics = run(pipeline, source, stop)
    finally:
        source.close()
        visitors = store.db.execute("SELECT COUNT(*) FROM faces").fetchone()[0]
        store.close()

    tmp = Path(args.out) / "metrics.json.tmp"
    tmp.write_text(json.dumps(metrics, indent=2))
    os.replace(tmp, Path(args.out) / "metrics.json")
    print(f"{metrics['frames_processed']} frames at {metrics['fps']} fps, {visitors} unique visitors")


if __name__ == "__main__":
    main()
