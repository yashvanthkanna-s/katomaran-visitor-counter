"""Read-only data loaders for Visitor Counter outputs, SQLite DB, logs, and benchmarks."""
import json
import sqlite3
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
OUT_ROOT = PROJECT_ROOT / "out"
RESULTS_DIR = PROJECT_ROOT / "results"
CONFIG_PATH = PROJECT_ROOT / "config.json"


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def load_config_raw() -> dict[str, Any]:
    return _read_json(CONFIG_PATH) or {}


def list_videos() -> list[Path]:
    if not DATA_DIR.exists():
        return []
    exts = {".mp4", ".avi", ".mkv", ".mov"}
    files = [p for p in DATA_DIR.rglob("*") if p.is_file() and p.suffix.lower() in exts]
    return sorted(files, key=lambda p: p.relative_to(DATA_DIR).as_posix())


def list_output_dirs() -> list[Path]:
    if not OUT_ROOT.exists():
        return []
    dirs = [p for p in OUT_ROOT.iterdir() if p.is_dir() and not p.name.startswith("_")]
    # Also include nested dataset_23 subdirectories if present
    ds23 = OUT_ROOT / "dataset_23"
    if ds23.is_dir():
        dirs.extend([p for p in ds23.iterdir() if p.is_dir()])
    return sorted(dirs, key=lambda p: p.stat().st_mtime, reverse=True)


def find_default_out_dir() -> Path:
    for candidate in ["ui_run", "v2_190324", "final_190324", "v2_sample1", "final_sample1", "v2_183903", "final_183903"]:
        p = OUT_ROOT / candidate
        if p.is_dir():
            return p
    dirs = list_output_dirs()
    return dirs[0] if dirs else (OUT_ROOT / "ui_run")


def load_metrics(out_dir: Path) -> dict[str, Any] | None:
    return _read_json(out_dir / "metrics.json")


def load_scorecard(out_dir: Path) -> dict[str, Any] | None:
    return _read_json(out_dir / "scorecard.json")


def load_events_jsonl(out_dir: Path) -> list[dict[str, Any]]:
    path = out_dir / "events.jsonl"
    if not path.exists():
        return []
    events = []
    try:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    except OSError:
        return []
    return events


def load_db_snapshot(out_dir: Path) -> tuple[int | None, list[dict[str, Any]]]:
    """Read-only SQLite query (`mode=ro`) to avoid write conflicts with run.py."""
    db_path = out_dir / "visitors.db"
    if not db_path.exists():
        return None, []
    try:
        conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True, timeout=0.5)
        try:
            visitors = conn.execute("SELECT COUNT(*) FROM faces").fetchone()[0]
            rows = conn.execute(
                "SELECT id, face_id, event, video_time_s, x1, y1, x2, y2, crop, created_at "
                "FROM events ORDER BY id DESC"
            ).fetchall()
            events = [
                {
                    "id": r[0],
                    "face_id": r[1],
                    "event": r[2],
                    "video_time_s": r[3],
                    "bbox": [r[4], r[5], r[6], r[7]],
                    "crop": r[8],
                    "created_at": r[9],
                }
                for r in rows
            ]
            return int(visitors), events
        finally:
            conn.close()
    except sqlite3.Error:
        return None, []


def load_events_log(out_dir: Path, max_lines: int = 1000) -> list[str]:
    path = out_dir / "events.log"
    if not path.exists():
        return []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return lines[-max_lines:]
    except OSError:
        return []


def load_benchmarks() -> dict[str, Any]:
    return {
        "baseline": _read_json(RESULTS_DIR / "baseline_results.json"),
        "optimized": _read_json(RESULTS_DIR / "optimized_results.json"),
        "dataset_23": _read_json(RESULTS_DIR / "dataset_23_results.json"),
    }


def model_status(cfg: dict[str, Any]) -> dict[str, bool]:
    models = cfg.get("models") or {}
    out = {}
    for k, rel in models.items():
        p = Path(rel)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        out[k] = p.exists()
    return out

