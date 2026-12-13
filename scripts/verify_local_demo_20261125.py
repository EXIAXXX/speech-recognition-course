"""Bounded real HTTP smoke test of the local demo. No training."""
from __future__ import annotations

import argparse
import time
import io
import json
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf

from vqanon.common import ROOT, save_json


def request(base_url, path, body=None, headers=None):
    req = urllib.request.Request(base_url + path, data=body, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=180) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/demo_http_verification_20261125.json")
    parser.add_argument("--trial", type=Path, default=ROOT / "artifacts/anonymization_dev_20261125_002/source_reconstruction_controls/trial_02_source.wav")
    args = parser.parse_args()
    output = args.output
    base_url = f"http://127.0.0.1:{args.port}"
    if output.exists():
        raise FileExistsError("Preserving previous smoke-test result")
    status, body = request(base_url, "/")
    assert status == 200 and b"<form" in body
    status, body = request(base_url, "/api/health")
    assert status == 200 and json.loads(body)["ready"]
    checks = {"page": True, "health": True}
    status, _ = request(base_url, "/api/infer", b"bad", {"Content-Type": "text/plain"})
    assert status == 400
    checks["invalid_content_type_rejected"] = True
    status, _ = request(base_url, "/api/infer", b"bad", {"Content-Type": "text/plain", "Origin": "https://untrusted.example"})
    assert status == 403
    checks["cross_origin_write_rejected"] = True
    boundary = uuid.uuid4().hex
    trial = args.trial
    multipart = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"audio\"; filename=\"example.wav\"\r\n"
                 "Content-Type: audio/wav\r\n\r\n").encode() + trial.read_bytes()
    for name, value in (("f0_strategy", "random"), ("seed", "42")):
        multipart += f"\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}".encode()
    multipart += f"\r\n--{boundary}--\r\n".encode()
    started = time.monotonic()
    status, body = request(base_url, "/api/infer", multipart, {"Content-Type": f"multipart/form-data; boundary={boundary}"})
    elapsed = time.monotonic() - started
    result = json.loads(body)
    assert status == 200 and result["ok"], result
    assert result["metadata"]["inference_protocol"] == "context32_v1"
    checks["real_upload_inference"] = True
    status, audio = request(base_url, result["audio_url"])
    assert status == 200
    wave, sample_rate = sf.read(io.BytesIO(audio), dtype="float32")
    assert sample_rate == 16000 and wave.size > 0 and np.isfinite(wave).all()
    checks["download_finite_pcm_audio"] = True
    run_dir = ROOT / "artifacts/local_demo/runs" / result["run_id"]
    assert not list(run_dir.glob("input.*"))
    checks["uploaded_input_removed"] = True
    save_json(output, {"checks": checks, "all_passed": True, "run_id": result["run_id"],
                       "model_step": result["metadata"]["checkpoint_step"], "audio_samples": wave.size, "input_seconds": sf.info(trial).duration, "http_inference_seconds": elapsed,
                       "browser_visual_review": False, "training_performed": False})
    print(json.dumps(checks))


if __name__ == "__main__":
    main()
