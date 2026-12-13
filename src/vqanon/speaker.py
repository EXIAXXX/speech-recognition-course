from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .common import ROOT, load_tensor_file
from .model_download import REVISION, ensure_ecapa

BACKBONE = "speechbrain/spkrec-ecapa-voxceleb"
MODEL_REVISION = REVISION


class SpeakerExtractor:
    def __init__(self, device: torch.device):
        from speechbrain.inference.speaker import EncoderClassifier
        from speechbrain.utils.fetching import LocalStrategy
        from hyperpyyaml import load_hyperpyyaml
        folder = ROOT / "data/models/ecapa" / MODEL_REVISION
        ensure_ecapa(folder)
        with (folder / "hyperparams.yaml").open(encoding="utf-8") as handle:
            hparams = load_hyperpyyaml(handle, {"pretrained_path": folder.as_posix()})
        hparams["savedir"] = str(folder)
        pretrainer = hparams["pretrainer"]
        pretrainer.set_collect_in(folder)
        pretrainer.collect_files(default_source=folder.as_posix(), local_strategy=LocalStrategy.COPY)
        pretrainer.load_collected()
        self.model = EncoderClassifier(modules=hparams["modules"], hparams=hparams,
                                       run_opts={"device": str(device)})
        self.device = device

    @torch.inference_mode()
    def __call__(self, wave: np.ndarray) -> torch.Tensor:
        value = torch.from_numpy(wave).unsqueeze(0).to(self.device)
        embedding = self.model.encode_batch(value, normalize=False).reshape(-1).cpu()
        if embedding.numel() != 192 or not torch.isfinite(embedding).all():
            raise ValueError("ECAPA produced an invalid embedding")
        return embedding


def build_pool(manifest: dict, output: Path) -> dict:
    protocol = manifest.get("data_protocol")
    if protocol and protocol.get("split") != "train":
        raise ValueError("Speaker pool must use training data, never dev/test")
    if protocol and protocol.get("purpose") == "engineering":
        raise ValueError("Engineering split labels cannot establish a formal speaker pool")
    if output.exists():
        raise FileExistsError("Preserving existing pool; choose a fresh output path")
    groups: dict[str, list] = {}
    for row in manifest["items"]:
        group = row.get("speaker_id")
        if not group:
            raise ValueError("Every pool item needs speaker_id; use a CSV manifest")
        if "unverified" in group.lower() or row.get("formal_data_issues"):
            raise ValueError("Unverified/missing-provenance data cannot establish a formal speaker pool")
        feature = load_tensor_file(row["features"])
        if feature["metadata"]["speaker_source"] != BACKBONE:
            raise ValueError("A speaker pool must use real ECAPA embeddings")
        groups.setdefault(group, []).append(feature)
    names, embeddings, means = [], [], []
    for name, rows in sorted(groups.items()):
        names.append(name)
        embeddings.append(torch.stack([row["speaker"] for row in rows]).mean(0))
        voiced = [row["f0"][row["f0"] > 0] for row in rows]
        voiced = torch.cat(voiced)
        means.append(float(voiced.mean()) if len(voiced) else 0.0)
    result = {"speaker_ids": names, "embeddings": torch.stack(embeddings),
              "f0_means": torch.tensor(means), "backbone": BACKBONE,
              "data_protocol": protocol,
              "provenance_status": "audited_protocol" if protocol else "legacy_labels_not_formally_audited"}
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, output)
    return {"speakers": len(names), "utterances": len(manifest["items"]), "path": str(output.resolve())}


def select_pseudo(source: torch.Tensor, pool: dict, seed: int, debug_pool=False,
                  exclude_speaker: str | None = None) -> tuple[torch.Tensor, float, dict]:
    if pool.get("backbone") != BACKBONE:
        raise ValueError("Pool backbone does not match ECAPA")
    allowed = [i for i, name in enumerate(pool["speaker_ids"]) if name != exclude_speaker]
    if not allowed:
        raise ValueError("Speaker pool is empty after excluding source speaker")
    if len(allowed) < 200 and not debug_pool:
        raise ValueError("Paper strategy requires >=200 non-source speakers. --debug-pool is diagnostic only")
    indices = torch.tensor(allowed)
    distances = torch.linalg.vector_norm(pool["embeddings"][indices] - source.cpu(), dim=1)
    farthest = indices[torch.topk(distances, min(200, len(allowed))).indices]
    generator = torch.Generator().manual_seed(seed)
    selected = farthest[torch.randperm(len(farthest), generator=generator)[:min(100, len(farthest))]]
    pseudo = pool["embeddings"][selected].mean(0)
    f0 = pool["f0_means"][selected]
    positive = f0[f0 > 0]
    target = float(positive.mean()) if len(positive) else 0.0
    metadata = {"strategy": "euclidean_far200_random100_mean", "diagnostic_small_pool": len(allowed) < 200,
                "selected_ids": [pool["speaker_ids"][i] for i in selected.tolist()],
                "candidate_speakers": len(allowed), "seed": seed}
    return pseudo, target, metadata
