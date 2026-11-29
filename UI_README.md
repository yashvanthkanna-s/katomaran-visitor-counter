# NOIR / VISION — UI README

**NOIR / VISION** (`INTELLIGENT VISITOR ANALYTICS`) is the Swiss-industrial control center frontend for the CPU-optimized Visitor Counter backend.

It wraps the existing `run.py` CLI and `eval.py` output artifacts via read-only inspection and controlled subprocess execution—never modifying or duplicating YOLO, ArcFace, tracking, or SQLite write logic inside the frontend.

---

## Architecture

```text
ui/
  app.py                      # Streamlit entrypoint, CSS injection, navigation, output-run selector
  requirements-ui.txt         # UI-only dependencies (kept separate from backend requirements.txt)
  styles/
    theme.py                  # NOIR / VISION color tokens (#101311, #151A17, #C8F36A) & custom CSS
  services/
    backend_runner.py         # Single-job subprocess launcher for .venv/.../run.py + psutil telemetry
    data_loader.py            # Read-only loaders for SQLite (?mode=ro), JSONL, logs, crops & benchmarks
  components/
    layout.py                 # Brand SVG mark, compact sidebar, editorial header, status pills
    charts.py                 # Restrained original-vs-optimized horizontal comparison bars
  pages/
    overview.py               # "Visitor intelligence." KPIs, runtime state, delta bars, recent events
    live_monitor.py           # Dataset/Upload/RTSP selector, profile selector, Start/Stop, live tail
    visitor_records.py        # Searchable/sortable event table + saved entry/exit face crop gallery
    performance_lab.py        # Saved eval.py benchmarks, profile comparisons, 23-video summary
    system_logs.py            # Search/severity/time-filtered events.log, metrics.json, run history
    settings.py               # Validated config.json view & safe session-override staging
  utils/
    formatting.py             # Formatters, safe path resolution, log severity parser
.streamlit/
  config.toml                 # Dark base theme alignment
```

---

## Separate UI Installation

The backend runs inside `.venv/` using `requirements.txt`. The frontend uses `ui/requirements-ui.txt` (can be installed in a separate environment or global Python, while spawning `.venv` exclusively for `run.py`):

```powershell
# Example using a separate UI virtual environment (or system Python with Streamlit installed)
python -m venv .venv-ui
.\.venv-ui\Scripts\Activate.ps1
pip install -r ui\requirements-ui.txt
```

If Streamlit is already installed in your system Python (verified on Python `3.14.3` with `streamlit==1.65.0`), no extra install is needed.

---

## Exact Startup Command

From `C:\Users\Yashvanth Kanna\OneDrive\Desktop\Katomaran_project\visitor-counter`:

```powershell
streamlit run ui/app.py
```

Or explicitly via the Python interpreter containing Streamlit:

```powershell
& "C:\Users\Yashvanth Kanna\AppData\Local\Python\bin\python.exe" -m streamlit run ui/app.py
```

---

## Reviewer Demo Sequence

1. **Overview**: Inspect the `Visitor intelligence.` editorial KPIs (`Unique Visitors`, `Processing FPS`, `p50 Latency`, `Memory Footprint`), runtime state, `190324` benchmark delta, and recent events.
2. **Live Monitor**: Select `data/video_sample1.mp4` (or `data/record_20250620_190324.mp4`), choose `balanced`, set output directory (e.g. `out/ui_demo`), click **Start Processing**. Observe live subprocess RSS memory, `events.log` tail, and live entry/exit events as they commit; wait for completion (`metrics.json` populates FPS, frames, YOLO/ArcFace timings).
3. **Visitor Records**: Switch to **Visitor Records**, filter by `Visitor ID` or `entry`/`exit`, and verify decoded face crop previews alongside timestamps.
4. **Performance Lab**: Review the saved `eval.py` comparisons across `190324`, `183903`, `video_sample1`, the `47.75 fps` `performance` profile, and the 23-video dataset coverage summary.
5. **System Logs**: Filter `events.log` by severity (`EVENT`, `WARN`, `ERROR`), inspect `metrics.json` `performance_intelligence`, and review run history across `out/`.
6. **Settings**: Inspect active `config.json` parameters and optionally stage a validated session override without altering the repository `config.json`.

---

## Backend Safety Guarantees

- **Single-Job Lock**: Only one `run.py` subprocess can run per session; Start is disabled while active.
- **Read-Only SQLite Access**: `visitors.db` is always opened with `uri=True` (`?mode=ro`) to prevent database write locks against `run.py`.
- **Safe Termination**: Stop sends `CTRL_BREAK_EVENT` / `SIGINT` first, then `terminate()` / `kill()` fallback; `Store` writes crops atomically before DB commit so abrupt stops remain consistent.
- **No Fabricated Metrics**: Before `metrics.json` is written at shutdown, FPS/latency/inference-time fields explicitly show `"Waiting for metrics"`.

