# Demo Guide — Visitor Counter (CPU-Optimized)

## 1. Prerequisites & Environment Check
From inside `visitor-counter/`:
```powershell
# Activate virtual environment (Windows PowerShell)
.\.venv\Scripts\Activate.ps1

# Verify CPU-only ONNX Runtime and models are present
python -c "import onnxruntime as ort; print(ort.get_available_providers())"
```
If starting from a fresh environment:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/download_models.py
```

## 2. Run the Visitor Counter on a Sample Video
Default (`balanced` profile — adaptive scheduling + recognition caching):
```powershell
python run.py --source data/record_20250620_190324.mp4 --config config.json --out out/demo_balanced
```
Switch execution profiles from the CLI without editing `config.json`:
```powershell
# Maximum throughput (~47.8 fps on 190324)
python run.py --source data/record_20250620_190324.mp4 --config config.json --profile performance --out out/demo_perf

# Fixed non-adaptive cadence + always-on mirror fallback
python run.py --source data/record_20250620_190324.mp4 --config config.json --profile accuracy --out out/demo_acc
```
Inspect outputs in `out/demo_balanced/`:
- `visitors.db`: SQLite database (`faces` and `events` tables)
- `events.jsonl`: structured entry/exit event log
- `events.log`: detailed decision trace (tracking, embeddings, cache, entries/exits)
- `metrics.json`: FPS, p50/p95/max latency, `fps_by_tenth`, and `performance_intelligence` counters
- `logs/entries/`, `logs/exits/`, `logs/frames/`: cropped face JPEGs and event PNG frames

## 3. Run the Official Evaluation Scorecard (`eval.py`)
Compare against the saved unmodified baseline:
```powershell
python eval.py --source data/record_20250620_190324.mp4 --config config.json --out out/eval_190324 --baseline results/baseline_190324.json
```
Expected highlights vs. baseline (`4.88 fps`, `309.6 s`, `956 MB`, `11137 ms` p50):
- ~`21.7 fps` (`balanced` default, **4.45x** faster) / `47.75 fps` (`performance` profile, **9.78x** faster)
- `432 MB` peak RAM (**-54.8%**)
- `233.6 ms` p50 latency (**-97.9%**)
- `3` unique visitors, `6` events, `Output check PASS`

Test crash recovery (`--kill-after`):
```powershell
python eval.py --source data/video_sample1.mp4 --config config.json --out out/eval_kill --kill-after 3
```
Verify `Output check PASS` after abrupt kill and rerun recovery.

## 4. Run Automated Regression & RTSP Simulation Tests
```powershell
python -m pytest tests -v
```
All 10 tests cover gallery memory bounds, velocity-assisted tracking, track crossover invalidation, adaptive motion wake-up, crash-safe DB/crop ordering, config validation, simulated RTSP reconnection/bounded buffering, and end-to-end sample video smoke testing.

## 5. Run on a Live RTSP Camera Stream
```powershell
python run.py --source rtsp://<user>:<password>@<camera-ip>:554/stream1 --config config.json --out out/rtsp_live
```
- `LiveSource` decodes continuously on a background thread holding only the latest frame (no unbounded queue).
- `Prefetcher` automatically sets `depth=1` for `LiveSource` to keep stream latency minimal.
- If the stream disconnects, `LiveSource` reconnects after `reconnect_s = 1.0` while preserving strictly increasing `video_time_s` timestamps.
- Press `Ctrl+C` (or send `SIGTERM`) for graceful shutdown: pending events and `metrics.json` are flushed cleanly and background PNG writes drain before exit.

