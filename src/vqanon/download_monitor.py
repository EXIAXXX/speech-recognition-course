"""Read-only, loopback-only download dashboard. Does not import Torch or resume jobs."""
from __future__ import annotations

import argparse
import errno
import json
import math
import os
import re
import sys
import threading
import time
from collections import deque
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from urllib.parse import urlsplit
import urllib.error
import urllib.request
import webbrowser

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_JOB = ROOT / "data/acquisition/librispeech_clean100_001"
ACTIVE_DOWNLOAD = {"downloading", "parallel_downloading", "download_retry"}
PROCESSING = {"merging_ranges", "verifying_official_checksum", "verifying_existing_archive",
              "extracting", "indexing", "creating_splits"}
PHASES = {"downloading": "下载", "parallel_downloading": "下载", "download_retry": "网络重试",
          "merging_ranges": "合并分块", "verifying_official_checksum": "校验文件",
          "verifying_existing_archive": "校验文件", "extracting": "解压语料", "indexing": "检查标签与音频",
          "creating_splits": "生成数据划分", "data_ready": "数据就绪", "failed": "任务失败"}


def read_json(path: Path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else None
    except (OSError, ValueError, UnicodeError):
        return None


def worker_holds_lock(job: Path) -> bool | None:
    """Probe the existing OS lock without changing file bytes or starting a worker."""
    try:
        handle = (job / ".acquisition.lock").open("r+b")
    except FileNotFoundError:
        return False
    except OSError:
        return None
    with handle:
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except OSError as error:
            if error.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                return True
            return None
    return False


def classify(phase, running, age, idle, ready):
    if phase == "data_ready":
        return ("complete", "数据已就绪", "下载、校验、解压和数据划分均已完成。") if ready else (
            "warning", "完成信息待核对", "状态标记完成，但完成凭据不全，请检查任务文件。")
    if running is False:
        if phase == "failed":
            return "failed", "下载任务已停止", "后台进程已退出；断点仍保留，可恢复下载。"
        return "interrupted", "后台任务未运行", "这不是正在下载：未检测到任务锁，旧进度不会继续增加。"
    if running is None:
        return "warning", "无法确认后台任务", "无法读取任务锁，请结合更新时间和文件增长判断，不把旧状态当作正在运行。"
    if phase == "failed":
        return "warning", "正在恢复任务", "后台已运行，正在等待新的状态；下方保留上次错误。"
    if phase in PROCESSING:
        return "processing", PHASES[phase], "后台任务仍在运行。这一步不是网络下载，进度条停在100%属于正常现象。"
    if age is None or age > 45:
        return "warning", "状态更新延迟", "后台任务锁仍在，但状态较久未更新，可能正在等待网络或重试。"
    if phase == "download_retry" or idle > 45:
        return "warning", "等待网络 / 可能重试", "后台仍在运行，但近期没有新数据写入；若进程退出，本页会明确显示已停止。"
    if phase in ACTIVE_DOWNLOAD:
        return "downloading", "正在下载", "后台任务在运行；本页每2秒检查一次文件增长和任务锁。"
    return "warning", "等待状态", "后台仍在运行，尚未取得可识别的阶段状态。"


class DownloadMonitor:
    def __init__(self, job: Path):
        self.job = job.resolve()
        self.samples = deque(maxlen=90)
        self.previous_status = {}
        self.guard = threading.Lock()

    def snapshot(self, now=None, monotonic=None):
        with self.guard:
            return self._snapshot(time.time() if now is None else now,
                                  time.monotonic() if monotonic is None else monotonic)

    def _snapshot(self, now, monotonic):
        status = read_json(self.job / "status.json")
        status_read_error = status is None
        if status is None:
            status = self.previous_status
        else:
            self.previous_status = status
        source = read_json(self.job / "source.json") or {}
        total = source.get("bytes", status.get("total_bytes", 6387309499))
        total = total if isinstance(total, int) and total > 0 else 6387309499
        current, latest_write = 0, 0
        part_count = 0
        try:
            for path in (self.job / "range_parts").glob("*.part"):
                match = re.fullmatch(r"(\d+)-(\d+)\.part", path.name)
                if not match:
                    continue
                start, end = map(int, match.groups())
                if not 0 <= start < end <= total:
                    continue
                info = path.stat()
                current += min(info.st_size, end - start)
                latest_write = max(latest_write, info.st_mtime)
                part_count += 1
            # Do not count archive + chunks twice. Single-connection downloads
            # have no range parts and use a separate partial file.
            for name in ("train-clean-100.tar.gz", "train-clean-100.tar.gz.part"):
                path = self.job / name
                if path.is_file():
                    info = path.stat()
                    current = max(current, info.st_size)
                    latest_write = max(latest_write, info.st_mtime)
        except OSError:
            pass  # A transient sharing error must not shut down the dashboard.
        current = min(total, current)
        try:
            stamp = datetime.fromisoformat(status.get("time_utc", "").replace("Z", "+00:00"))
            if stamp.tzinfo is None:
                raise ValueError("Status timestamp has no timezone")
            status_time = stamp.timestamp()
            age = max(0, now - status_time)
        except (ValueError, TypeError):
            status_time, age = None, None
        running = worker_holds_lock(self.job)
        phase = status.get("phase", "unknown")
        verified = read_json(self.job / "verified_archive.json") or {}
        extraction = read_json(self.job / "extraction_complete.json") or {}
        protocol_exists = (self.job / "splits/protocol.json").is_file()
        ready = bool(verified.get("official_md5_verified") and verified.get("pinned_sha256_verified")
                     and extraction.get("archive_sha256") == verified.get("sha256") and protocol_exists)
        if verified.get("official_md5_verified"):
            current = total
        self.samples.append((monotonic, current))
        while len(self.samples) > 2 and monotonic - self.samples[0][0] > 30:
            self.samples.popleft()
        elapsed = monotonic - self.samples[0][0]
        speed = max(0, current - self.samples[0][1]) / elapsed if elapsed >= 5 else None
        idle = max(0, now - latest_write) if latest_write else float("inf")
        kind, title, message = classify(phase, running, age, idle, ready)
        if phase not in ACTIVE_DOWNLOAD or running is not True:
            speed = 0 if running is False or phase in PROCESSING or phase == "data_ready" else None
        eta = (total - current) / speed if speed and speed > 1024 and phase in ACTIVE_DOWNLOAD else None
        return {"schema": 1, "service": "vqanon-download-monitor", "job": str(self.job),
                "dataset": source.get("dataset", "LibriSpeech/train-clean-100"),
                "state": kind, "title": title, "message": message, "phase": phase,
                "phase_label": PHASES.get(phase, "等待状态"), "worker_running": running,
                "downloaded_bytes": current, "total_bytes": total,
                "percent": round(current / total * 100, 2), "range_files": part_count,
                "recent_bytes_per_second": speed, "eta_seconds": eta,
                "task_updated_utc": status.get("time_utc"), "status_age_seconds": age,
                "last_file_write_utc": datetime.fromtimestamp(latest_write, timezone.utc).isoformat() if latest_write else None,
                "idle_seconds": idle if math.isfinite(idle) else None,
                "server_time_utc": datetime.fromtimestamp(now, timezone.utc).isoformat(),
                "status_read_error": status_read_error, "error": str(status.get("error", "")),
                "error_type": status.get("error_type"), "files_extracted": status.get("files", extraction.get("files")),
                "verified": bool(verified.get("official_md5_verified") and verified.get("pinned_sha256_verified")),
                "extracted": bool(extraction), "protocol_exists": protocol_exists,
                "summary": status.get("summary"), "refresh_seconds": 2}


def make_handler(monitor: DownloadMonitor, page="download"):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            allowed = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
            if self.headers.get("Host", "") not in allowed:
                self.send_error(403, "Loopback Host required")
                return
            route = urlsplit(self.path).path
            if route == "/api/status":
                body = json.dumps(monitor.snapshot(), ensure_ascii=False, allow_nan=False).encode("utf-8")
                content_type = "application/json; charset=utf-8"
            elif route == "/health":
                body = json.dumps({"service": getattr(monitor, "service", "vqanon-download-monitor"), "job": str(monitor.job)}).encode()
                content_type = "application/json; charset=utf-8"
            elif route in ("/", f"/{page}.js", "/download.css"):
                name = f"{page}.html" if route == "/" else route[1:]
                body = files("vqanon").joinpath("web", name).read_bytes()
                content_type = {".html": "text/html", ".css": "text/css", ".js": "text/javascript"}[Path(name).suffix] + "; charset=utf-8"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass  # Do not fill disk with a log entry every two seconds.
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, default=DEFAULT_JOB)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="Open the page; reuse a matching running monitor")
    args = parser.parse_args()
    if not args.job.is_dir():
        parser.error("Job directory does not exist")
    if not 1 <= args.port <= 65535:
        parser.error("Invalid port")
    url = f"http://127.0.0.1:{args.port}/"
    if args.open:
        try:
            with urllib.request.urlopen(url + "health", timeout=2) as response:
                health = json.load(response)
        except (OSError, ValueError, urllib.error.URLError):
            health = None
        if health is not None:
            if health.get("service") != "vqanon-download-monitor" or health.get("job") != str(args.job.resolve()):
                parser.error("Port is used by another service/job; choose another --port")
            webbrowser.open(url)
            return
    monitor = DownloadMonitor(args.job)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(monitor))
    if sys.stdout is not None:
        print(f"Download dashboard: {url}", flush=True)
    if args.open:
        threading.Timer(.3, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever(poll_interval=.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
