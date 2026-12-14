"""Local-only upload/anonymous-speech demo for the course project."""
from __future__ import annotations

import json
import argparse
import io
import subprocess
import sys
import threading
import time
import uuid
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from .common import ROOT

JOB = ROOT / "artifacts/multispeaker_pilot_20261026_001"
TRAINING = JOB / "local_mains_continuous_20261119"
POOL = JOB / "speaker_pool.pt"
RUNS = ROOT / "artifacts/local_demo/runs"
WEB = ROOT / "src/vqanon/web/demo.html"
HOST = "127.0.0.1"
PORT = 8767
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_DURATION_SECONDS = 30
ALLOWED_EXTENSIONS = {".wav", ".flac"}
INFERENCE_LOCK = threading.Lock()
EXPLICIT_CHECKPOINT = None
EXPLICIT_METADATA = None


def latest_checkpoint() -> Path:
    if EXPLICIT_CHECKPOINT is not None:
        if not EXPLICIT_CHECKPOINT.is_file() or not POOL.is_file():
            raise RuntimeError("请检查 --checkpoint 与 --pool 文件。")
        return EXPLICIT_CHECKPOINT
    state = json.loads((TRAINING / "state.json").read_text(encoding="utf-8"))
    control = json.loads((TRAINING / "control.json").read_text(encoding="utf-8"))
    if state.get("state") != "paused_by_user" or control.get("enabled") is not False:
        raise RuntimeError("为避免读取正在写入的权重，请先暂停训练后再使用前端。")
    pointer = json.loads((TRAINING / "latest.json").read_text(encoding="utf-8"))
    checkpoint = Path(pointer["checkpoint"]).resolve()
    if not checkpoint.is_relative_to(TRAINING.resolve()) or not checkpoint.is_file():
        raise RuntimeError("最新检查点路径无效。")
    if not POOL.is_file():
        raise RuntimeError("缺少真实多说话人池 artifacts/multispeaker_pilot_20261026_001/speaker_pool.pt。")
    return checkpoint


def parse_multipart(content_type: str, body: bytes) -> dict[str, tuple[str, bytes]]:
    message = BytesParser(policy=policy.default).parsebytes(
        f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("ascii") + body
    )
    if not message.is_multipart():
        raise ValueError("请使用表单上传 WAV 或 FLAC 文件。")
    fields = {}
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        filename = part.get_filename() or ""
        fields[name] = (filename, part.get_payload(decode=True) or b"")
    return fields


def _json_bytes(value: dict) -> bytes:
    return json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")


class DemoHandler(BaseHTTPRequestHandler):
    server_version = "VQAnonLocalDemo/1.0"

    def log_message(self, fmt, *args):
        print(f"[{time.strftime('%H:%M:%S')}] {self.address_string()} {fmt % args}", flush=True)

    def send_json(self, status: int, value: dict):
        payload = _json_bytes(value)
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/":
            if not WEB.is_file():
                return self.send_json(500, {"error": "前端页面文件缺失。"})
            payload = WEB.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        if path == "/example.wav":
            filename = "source_reconstruction_controls/trial_02_source.wav"
            candidates = [ROOT / "artifacts/anonymization_dev_20261125_002" / filename,
                          ROOT / "examples" / filename]
            example = next((item for item in candidates if item.is_file()), None)
            if example is None:
                return self.send_error(404)
            payload = example.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        if path == "/api/health":
            try:
                checkpoint = latest_checkpoint()
                pointer = (json.loads((TRAINING / "latest.json").read_text(encoding="utf-8"))
                           if EXPLICIT_CHECKPOINT is None else EXPLICIT_METADATA)
                return self.send_json(200, {"ready": True, "step": pointer.get("step"),
                                            "model_updates": pointer.get("model_updates"),
                                            "pool_path": str(POOL), "checkpoint": checkpoint.name,
                                            "privacy_evaluated": False})
            except Exception as error:
                return self.send_json(503, {"ready": False, "error": str(error)})
        if path.startswith("/runs/") and path.endswith("/output.wav"):
            parts = path.split("/")
            if len(parts) != 4:
                return self.send_error(404)
            run_id = parts[2]
            try:
                uuid.UUID(run_id)
            except ValueError:
                return self.send_error(404)
            output = (RUNS / run_id / "output.wav").resolve()
            if not output.is_relative_to(RUNS.resolve()) or not output.is_file():
                return self.send_error(404)
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(output.stat().st_size))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Disposition", 'inline; filename="anonymous.wav"')
            self.end_headers()
            with output.open("rb") as audio:
                while chunk := audio.read(1024 * 128):
                    self.wfile.write(chunk)
            return
        self.send_error(404)

    def do_POST(self):
        if urlsplit(self.path).path != "/api/infer":
            return self.send_error(404)
        try:
            origin = self.headers.get("Origin")
            host = self.headers.get("Host", "")
            if origin and origin != f"http://{host}":
                return self.send_json(403, {"ok": False, "error": "仅接受本机页面发起的请求。"})
            if host.split(":")[0] not in {"127.0.0.1", "localhost"}:
                return self.send_json(403, {"ok": False, "error": "无效本机地址。"})
            checkpoint = latest_checkpoint()
            length = int(self.headers.get("Content-Length", "0"))
            if length < 1 or length > MAX_UPLOAD_BYTES + 1024 * 1024:
                raise ValueError("上传大小必须不超过 25 MiB。")
            content_type = self.headers.get("Content-Type", "")
            if not content_type.lower().startswith("multipart/form-data;"):
                raise ValueError("请求格式不正确，请重新选择文件。")
            fields = parse_multipart(content_type, self.rfile.read(length))
            filename, audio = fields.get("audio", ("", b""))
            suffix = Path(filename).suffix.lower()
            if suffix not in ALLOWED_EXTENSIONS or not audio:
                raise ValueError("请选择 WAV 或 FLAC 音频文件。")
            if len(audio) > MAX_UPLOAD_BYTES:
                raise ValueError("上传大小必须不超过 25 MiB。")
            import soundfile as sf
            try:
                info = sf.info(io.BytesIO(audio))
            except (RuntimeError, sf.LibsndfileError) as error:
                raise ValueError("无法读取音频，请上传有效的 WAV 或 FLAC。") from error
            if not 0.25 <= info.duration <= MAX_DURATION_SECONDS:
                raise ValueError("请选择 0.25 到 30 秒的音频。")
            if info.channels > 2 or info.samplerate > 192000:
                raise ValueError("仅接受单声道或双声道，采样率不超过 192 kHz。")
            strategy = fields.get("f0_strategy", ("random", b"random"))[1].decode("utf-8", "strict")
            if strategy not in {"original", "random", "target_mean"}:
                raise ValueError("请选择一种有效的音高策略。")
            seed_text = fields.get("seed", ("", b"42"))[1].decode("ascii", "strict")
            seed = int(seed_text)
            if not 0 <= seed <= 2**31 - 1:
                raise ValueError("随机种子需在 0 到 2147483647 之间。")
            source_speaker = fields.get("source_speaker", ("", b""))[1].decode("utf-8", "strict").strip()
            if len(source_speaker) > 120:
                raise ValueError("说话人标签过长。")

            run_id = str(uuid.uuid4())
            run_dir = RUNS / run_id
            run_dir.mkdir(parents=True, exist_ok=False)
            input_path = run_dir / f"input{suffix}"
            output_path = run_dir / "output.wav"
            input_path.write_bytes(audio)
            command = [sys.executable, "-m", "vqanon.cli", "infer",
                       "--input", str(input_path), "--checkpoint", str(checkpoint),
                       "--pool", str(POOL), "--f0-strategy", strategy,
                       "--seed", str(seed), "--max-seconds", str(MAX_DURATION_SECONDS),
                       "--device", "auto", "--compare-audio", "--output", str(output_path)]
            if source_speaker:
                command.extend(["--source-speaker", source_speaker])
            if not INFERENCE_LOCK.acquire(blocking=False):
                input_path.unlink(missing_ok=True)
                run_dir.rmdir()
                return self.send_json(409, {"ok": False, "error": "已有推理任务运行，请稍后重试。"})
            try:
                try:
                    completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                                               encoding="utf-8", errors="replace", timeout=900,
                                               check=False)
                finally:
                    INFERENCE_LOCK.release()
            finally:
                input_path.unlink(missing_ok=True)
            if completed.returncode:
                detail = completed.stderr.strip().splitlines()[-1:] or completed.stdout.strip().splitlines()[-1:]
                raise RuntimeError(detail[0] if detail else "模型推理失败，请查看本机终端日志。")
            sidecar = output_path.with_suffix(".json")
            if not output_path.is_file() or not sidecar.is_file():
                raise RuntimeError("推理进程未生成完整音频与结果记录。")
            metadata = json.loads(sidecar.read_text(encoding="utf-8"))
            return self.send_json(200, {"ok": True, "run_id": run_id,
                                        "audio_url": f"/runs/{run_id}/output.wav",
                                        "metadata": metadata,
                                        "warning": "单句余弦相似度只反映这两段录音的声纹接近程度。"})
        except (ValueError, UnicodeError, json.JSONDecodeError) as error:
            return self.send_json(400, {"ok": False, "error": str(error)})
        except subprocess.TimeoutExpired:
            return self.send_json(504, {"ok": False, "error": "推理超时，请换更短的音频后重试。"})
        except Exception as error:
            return self.send_json(500, {"ok": False, "error": str(error)})


def main():
    global EXPLICIT_CHECKPOINT, EXPLICIT_METADATA, POOL, PORT
    parser = argparse.ArgumentParser(description="Local speech anonymization demo")
    parser.add_argument("--checkpoint", type=Path, help="Optional portable inference checkpoint")
    parser.add_argument("--pool", type=Path, default=POOL)
    parser.add_argument("--port", type=int, default=PORT)
    args = parser.parse_args()
    if args.checkpoint:
        EXPLICIT_CHECKPOINT = args.checkpoint.resolve()
        manifest = EXPLICIT_CHECKPOINT.parent / "manifest.json"
        if manifest.is_file():
            from .corpus import file_sha256
            bundle = json.loads(manifest.read_text(encoding="utf-8"))
            expected = {item["path"]: item["sha256"] for item in bundle.get("files", [])}
            for name, path in (("model.pt", EXPLICIT_CHECKPOINT), ("speaker_pool.pt", args.pool.resolve())):
                if name in expected and file_sha256(path) != expected[name]:
                    raise RuntimeError(f"权重校验失败：{name}")
            EXPLICIT_METADATA = {"step": bundle.get("step"), "model_updates": bundle.get("model_updates")}
        else:
            EXPLICIT_METADATA = {"step": None, "model_updates": "推理权重"}
    POOL, PORT = args.pool.resolve(), args.port
    RUNS.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer((HOST, PORT), DemoHandler)
    print(f"本地匿名化演示已就绪：http://{HOST}:{PORT}/", flush=True)
    print("服务仅绑定本机；训练需保持暂停。按 Ctrl+C 停止。", flush=True)
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        print("本地演示已停止。", flush=True)


if __name__ == "__main__":
    main()
