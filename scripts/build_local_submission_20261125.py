"""Prepare a reviewable local source/evidence bundle; never publish or push."""
from __future__ import annotations

import json
import argparse
import re
import shutil
import subprocess
from pathlib import Path

from vqanon.common import ROOT, save_json
from vqanon.corpus import file_sha256

SCRIPTS = ["evaluate_anonymization_dev_20261125.py", "evaluate_reconstruction_control_20261125.py",
           "build_evaluation_cases_20261125.py", "export_submission_weights.py",
           "build_local_submission_20261125.py", "verify_local_demo_20261125.py",
           "download_whisper_evaluator.ps1", "setup.ps1"]
TESTS = ["test_core.py", "test_inference_checkpoint.py", "test_coverage_inference.py",
         "test_demo_server.py", "test_emotion_metrics.py", "test_eer_dev.py"]
DOCS = ["encoder_audit_20261026.md", "method.md", "aligned_excitation_pair_20261102.md",
        "mains_contamination_repair_20261116.md"]


def copy(source: Path, destination: Path):
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "submission_local_20261125")
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError("Preserving existing local submission bundle")
    repo = out / "source"
    repo.mkdir(parents=True)
    for filename in ("README.md", "pyproject.toml", ".gitignore", "requirements-evaluator.txt",
                     "requirements-lock.txt", "运行匿名化演示.cmd"):
        copy(ROOT / filename, repo / filename)
    for source in (ROOT / "src").rglob("*"):
        if source.is_file() and "__pycache__" not in source.parts and source.suffix in {".py", ".html", ".css", ".js"}:
            copy(source, repo / source.relative_to(ROOT))
    for source in (ROOT / "configs").glob("*.yaml"):
        copy(source, repo / "configs" / source.name)
    for name in SCRIPTS:
        copy(ROOT / "scripts" / name, repo / "scripts" / name)
    for name in TESTS:
        copy(ROOT / "tests" / name, repo / "tests" / name)
    for source in (ROOT / "docs/delivery").glob("*.md"):
        copy(source, repo / "docs/delivery" / source.name)
    for name in DOCS:
        copy(ROOT / "docs" / name, repo / "docs" / name)
    # Keep the large evidence/audio folder local and separate from the Git repository.
    evidence_source = ROOT / "artifacts/anonymization_dev_20261125_002"
    shutil.copytree(evidence_source, out / "evidence/anonymization_dev_20261125_002")
    copy(ROOT / "artifacts/demo_http_verification_20261125.json", out / "evidence/demo_http_verification.json")
    weights = ROOT / "artifacts/submission_weights_20261125"
    copy(weights / "manifest.json", out / "weight_manifest.json")
    # Refuse recognizable private keys, known private deployment endpoints and large blobs.
    secret = re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|AKIA[0-9A-Z]{16}")
    checked = []
    for source in repo.rglob("*"):
        if not source.is_file():
            continue
        if source.stat().st_size > 5 * 1024 * 1024 or source.suffix.lower() in {".pem", ".key", ".pt", ".ckpt", ".wav", ".flac"}:
            raise ValueError(f"Excluded blob or credential extension: {source.relative_to(repo)}")
        # This scanner script contains its own detection patterns.
        if source.name != Path(__file__).name and secret.search(source.read_text(encoding="utf-8-sig")):
            raise ValueError(f"Review potential secret in {source.relative_to(repo)}")
        addresses = re.findall(r"\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b", source.read_text(encoding="utf-8-sig"))
        if source.suffix != ".txt" and any(address not in {"127.0.0.1", "0.0.0.0"} for address in addresses):
            raise ValueError(f"Review nonlocal IP address in {source.relative_to(repo)}")
        checked.append({"path": source.relative_to(repo).as_posix(), "sha256": file_sha256(source),
                        "bytes": source.stat().st_size})
    subprocess.run(["git", "init", "--initial-branch=main", str(repo)], check=True)
    # No git add/commit/push. All files remain available for human review.
    save_json(out / "package_manifest.json", {
        "source_files": checked, "published": False, "committed": False,
        "private_endpoint_scan": "known-pattern scan only; not a proof of absence of all secrets",
        "audio_in_source_repository": False, "cloud_in_source_repository": False,
        "weights_external_local_folder": str(weights),
        "missing": ["Public repository URL", "Public weight URL", "Emotion-labelled SER evaluation",
                    "Final test", "Formal DOCX/PPTX", "Second member and real contributions", "Cloud deployment excluded by user"],
    })
    print(out)


if __name__ == "__main__":
    main()
