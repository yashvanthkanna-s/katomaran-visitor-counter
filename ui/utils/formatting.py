"""Formatting and path validation helpers for NOIR / VISION UI."""
from pathlib import Path


def fmt_num(val, suffix="", decimals=2, fallback="Waiting for metrics"):
    if val is None:
        return fallback
    try:
        if isinstance(val, int) and decimals == 0:
            return f"{val}{suffix}"
        return f"{float(val):.{decimals}f}{suffix}"
    except (TypeError, ValueError):
        return fallback


def fmt_pct(delta):
    if delta is None:
        return "—"
    return f"{delta:+.1f}%"


def safe_rel_out(project_root: Path, raw_out: str) -> Path:
    """Resolve output path safely inside the project root when relative."""
    cleaned = (raw_out or "out/ui_run").strip()
    p = Path(cleaned)
    if not p.is_absolute():
        p = (project_root / p).resolve()
    return p


def parse_log_severity(line: str) -> str:
    low = line.lower()
    if "traceback" in low or "error" in low or "failed" in low or "exception" in low:
        return "ERROR"
    if "warn" in low or "lost" in low:
        return "WARN"
    if "registration" in low or "entry" in low or "exit" in low or "recognition" in low:
        return "EVENT"
    return "INFO"

