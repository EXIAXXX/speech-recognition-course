"""Pinned ECAPA files with Git-blob / LFS integrity checks before deserialization."""
from __future__ import annotations

import concurrent.futures
import hashlib
import os
import urllib.request
from pathlib import Path

from .common import save_json

REVISION = "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286"
# File identifiers from the pinned repository tree. Large files use LFS SHA256;
# other files use Git SHA1 (which includes the standard blob header).
FILES = {
    "embedding_model.ckpt": (83316686, "sha256", "0575cb64845e6b9a10db9bcb74d5ac32b326b8dc90352671d345e2ee3d0126a2"),
    "classifier.ckpt": (5534328, "sha256", "fd9e3634fe68bd0a427c95e354c0c677374f62b3f434e45b78599950d860d535"),
    "hyperparams.yaml": (1919, "gitsha1", "70e4cd0beb74ca08a2df9de6bd79d938670a4d15"),
    "label_encoder.txt": (128619, "gitsha1", "72c6fa7b170cbfd169df5e09326cd97febdf086a"),
    "mean_var_norm_emb.ckpt": (1921, "gitsha1", "1978c5e7f20d5ffd14c8a932a7e85a09816f3da9"),
}


def valid_file(path: Path, size: int, kind: str, expected: str) -> bool:
    if not path.is_file() or path.stat().st_size != size:
        return False
    digest = hashlib.sha256() if kind == "sha256" else hashlib.sha1(f"blob {size}\0".encode())
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest() == expected


def ensure_ecapa(folder: Path) -> None:
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    folder.mkdir(parents=True, exist_ok=True)

    def fetch(filename):
        size, kind, digest = FILES[filename]
        path = folder / filename
        if valid_file(path, size, kind, digest):
            return
        url = f"{endpoint}/speechbrain/spkrec-ecapa-voxceleb/resolve/{REVISION}/{filename}?download=true"
        print(f"Downloading ECAPA {filename} ({size / 2**20:.1f} MiB)", flush=True)
        temporary = path.with_name(path.name + ".download")
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url, timeout=45) as response, temporary.open("wb") as handle:
                    while block := response.read(512 * 1024):
                        handle.write(block)
                if not valid_file(temporary, size, kind, digest):
                    raise RuntimeError(f"ECAPA integrity check failed: {filename}")
                temporary.replace(path)
                print(f"Verified ECAPA {filename}", flush=True)
                return
            except Exception:
                if attempt == 2:
                    raise
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        list(executor.map(fetch, FILES))
    save_json(folder / "source.json", {"repository": "speechbrain/spkrec-ecapa-voxceleb",
                                      "revision": REVISION, "endpoint": endpoint,
                                      "verified_files": FILES})
