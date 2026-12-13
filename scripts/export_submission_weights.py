"""Export local inference weights without optimizer or private path metadata."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch

from vqanon.common import ROOT, load_tensor_file, save_json
from vqanon.corpus import file_sha256
from vqanon.training import _inference_checkpoint_parts


def main():
    training = ROOT / "artifacts/multispeaker_pilot_20261026_001/local_mains_continuous_20261119"
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/submission_weights_20261125")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Preserving existing weight bundle")
    control = json.loads((training / "control.json").read_text(encoding="utf-8"))
    status = json.loads((training / "state.json").read_text(encoding="utf-8"))
    if control.get("enabled") is not False or status.get("state") != "paused_by_user":
        raise RuntimeError("Keep training paused before exporting")
    latest = json.loads((training / "latest.json").read_text(encoding="utf-8"))
    source = Path(latest["checkpoint"]).resolve()
    if not source.is_relative_to(training.resolve()):
        raise ValueError("Checkpoint outside audited training directory")
    state = load_tensor_file(source, "cpu")
    config, weights, step = _inference_checkpoint_parts(state)
    args.output.mkdir(parents=True)
    torch.save({"schema": "vqanon-inference-v1", "config": config, "model": weights,
                "step": step, "model_updates": latest["model_updates"],
                "inference_protocol": "context32_v1",
                "architecture_note": "Independent VQ-VAE/HiFi-GAN implementation with aligned F0 harmonic excitation extension"},
               args.output / "model.pt")
    shutil.copy2(training.parent / "speaker_pool.pt", args.output / "speaker_pool.pt")
    # These pinned public upstream files belong in the documented project cache.
    from vqanon.model_download import REVISION
    ecapa = ROOT / "data/models/ecapa" / REVISION
    shutil.copytree(ecapa, args.output / "ecapa" / REVISION)
    files = [{"path": p.relative_to(args.output).as_posix(), "bytes": p.stat().st_size,
              "sha256": file_sha256(p)} for p in sorted(args.output.rglob("*")) if p.is_file()]
    save_json(args.output / "manifest.json", {
        "schema": "vqanon-weight-manifest-v1", "files": files,
        "source_checkpoint_sha256": file_sha256(source), "step": step,
        "model_updates": latest["model_updates"], "inference_only": True,
        "training_resume_supported": False,
        "ecapa_copy_destination": f"data/models/ecapa/{REVISION}",
        "redistribution": "Check upstream model/data licenses before public upload; this local bundle is not published.",
    })
    print(args.output)


if __name__ == "__main__":
    main()
