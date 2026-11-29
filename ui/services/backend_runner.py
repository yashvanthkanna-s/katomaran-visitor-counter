"""Subprocess runner for Visitor Counter backend (`run.py`) with single-job safety."""
import os
import signal
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque

try:
    import psutil
except ImportError:
    psutil = None

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def backend_python() -> Path:
    venv_py = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
    if venv_py.exists():
        return venv_py
    venv_nix = PROJECT_ROOT / ".venv" / "bin" / "python"
    if venv_nix.exists():
        return venv_nix
    raise FileNotFoundError(f"Backend virtual environment Python not found under {PROJECT_ROOT / '.venv'}")


@dataclass
class RunJob:
    run_id: str
    source: str
    profile: str
    out_dir: Path
    config_path: Path
    proc: subprocess.Popen
    started_at: float
    logs: Deque[str] = field(default_factory=lambda: deque(maxlen=400))
    lock: threading.Lock = field(default_factory=threading.Lock)
    ended_at: float | None = None
    returncode: int | None = None
    _reader_thread: threading.Thread | None = None

    def start_reader(self):
        def _pump():
            try:
                if self.proc.stdout is not None:
                    for raw in iter(self.proc.stdout.readline, ""):
                        line = raw.rstrip("\r\n")
                        if line:
                            with self.lock:
                                self.logs.append(line)
            finally:
                rc = self.proc.wait()
                with self.lock:
                    self.returncode = rc
                    if self.ended_at is None:
                        self.ended_at = time.time()

        t = threading.Thread(target=_pump, daemon=True)
        t.start()
        self._reader_thread = t

    @property
    def is_running(self) -> bool:
        return self.proc.poll() is None

    def telemetry(self) -> dict:
        running = self.is_running
        elapsed = (time.time() if running else (self.ended_at or time.time())) - self.started_at
        cpu_pct = None
        rss_mb = None
        if running and psutil is not None:
            try:
                p = psutil.Process(self.proc.pid)
                cpu_pct = round(p.cpu_percent(interval=None), 1)
                rss = p.memory_info().rss
                for ch in p.children(recursive=True):
                    try:
                        rss += ch.memory_info().rss
                    except psutil.Error:
                        pass
                rss_mb = round(rss / (1024 * 1024), 1)
            except psutil.Error:
                pass
        elif running and os.name == "nt":
            try:
                out = subprocess.check_output(
                    ["tasklist", "/FI", f"PID eq {self.proc.pid}", "/FO", "CSV", "/NH"],
                    text=True,
                    timeout=1.5,
                ).strip()
                if out and "," in out:
                    mem_col = out.split('","')[-1].replace('"', "").replace(" K", "").replace(",", "").strip()
                    if mem_col.isdigit():
                        rss_mb = round(int(mem_col) / 1024.0, 1)
            except (subprocess.SubprocessError, OSError, ValueError):
                pass
        with self.lock:
            tail = list(self.logs)
            rc = self.returncode if not running else None
        return {
            "run_id": self.run_id,
            "running": running,
            "returncode": rc,
            "elapsed_s": round(elapsed, 1),
            "cpu_pct": cpu_pct,
            "rss_mb": rss_mb,
            "stdout_tail": tail,
        }


def start_backend_run(source: str, profile: str, out_dir: Path, config_path: Path) -> RunJob:
    py = backend_python()
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(py),
        "-u",
        str(PROJECT_ROOT / "run.py"),
        "--source",
        str(source),
        "--config",
        str(config_path),
        "--profile",
        profile,
        "--out",
        str(out_dir),
    ]
    creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    proc = subprocess.Popen(
        cmd,
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        creationflags=creationflags,
    )
    job = RunJob(
        run_id=time.strftime("run_%Y%m%d_%H%M%S"),
        source=str(source),
        profile=profile,
        out_dir=out_dir,
        config_path=config_path,
        proc=proc,
        started_at=time.time(),
    )
    job.start_reader()
    return job


def stop_backend_run(job: RunJob, timeout_s: float = 5.0) -> None:
    if not job or not job.is_running:
        return
    try:
        if os.name == "nt":
            job.proc.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            job.proc.send_signal(signal.SIGINT)
        job.proc.wait(timeout=timeout_s)
    except (subprocess.TimeoutExpired, OSError, ValueError):
        try:
            job.proc.terminate()
            job.proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            job.proc.kill()
            job.proc.wait()
    with job.lock:
        job.returncode = job.proc.returncode
        job.ended_at = time.time()
