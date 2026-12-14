from __future__ import annotations

import base64
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from .audio import MelTransform, extract_pitch, make_prosody, read_audio
from .common import atomic_save_json, save_json
from .corpus import file_sha256, fresh_directory, metadata_issues, read_csv
from .speaker import BACKBONE, MODEL_REVISION, SpeakerExtractor


def plot_features(wave, mel, f0, config, output: Path) -> None:
    import matplotlib.pyplot as plt
    sr, hop = config["sample_rate"], config["hop_length"]
    figure, axes = plt.subplots(3, 1, figsize=(10, 7), constrained_layout=True)
    axes[0].plot(np.arange(len(wave)) / sr, wave, linewidth=0.6)
    axes[0].set(ylabel="Amplitude", title="Input waveform")
    axes[1].imshow(mel, origin="lower", aspect="auto",
                   extent=(0, mel.shape[-1] * hop / sr, 0, config["n_mels"]))
    axes[1].set(ylabel="Mel bin", title="Log-magnitude mel spectrogram")
    visible = np.where(f0 > 0, f0, np.nan)
    axes[2].plot(np.arange(len(f0)) * hop / sr, visible)
    axes[2].set(xlabel="Time (s)", ylabel="F0 (Hz)", title=f"Pitch: {config['pitch_method']}")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=130)
    plt.close(figure)


def process_audio(path: Path, config: dict, extractor: SpeakerExtractor,
                  speaker_id: str | None = None) -> dict:
    started = time.perf_counter()
    wave = read_audio(path, config["sample_rate"], remove_dc=config.get('remove_dc', False))
    mel_fn = MelTransform(config)
    with torch.no_grad():
        mel, energy = mel_fn(torch.from_numpy(wave).unsqueeze(0))
    mel, energy = mel[0], energy[0]
    f0 = torch.from_numpy(extract_pitch(wave, config, mel.size(-1)))
    speaker = extractor(wave)
    return {
        "mel": mel, "f0": f0, "energy": energy,
        "prosody": make_prosody(f0, energy), "speaker": speaker,
        "wave": torch.from_numpy(wave), "audio_config": dict(config),
        "metadata": {"path": str(path.resolve()), "speaker_id": speaker_id,
                     "speaker_source": BACKBONE, "duration_seconds": len(wave) / config["sample_rate"],
                     "speaker_model_revision": MODEL_REVISION,
                     "model_download_endpoint": os.environ.get("HF_ENDPOINT", "https://huggingface.co"),
                     "pitch_method": config["pitch_method"], "preprocessing_seconds": time.perf_counter() - started,
                     "dc_removal": bool(config.get('remove_dc', False)),
                     "voiced_fraction": float((f0 > 0).float().mean())},
    }


def prepare(args, config: dict, device: torch.device) -> dict:
    output = Path(args.output).resolve()
    if args.manifest:
        source = Path(args.manifest).resolve()
        sources = read_csv(source)
    else:
        source = Path(args.input).resolve()
        files = [source] if source.is_file() else sorted(
            p for p in source.rglob("*") if p.suffix.lower() in (".wav", ".flac")
        )
        sources = [{"path": str(p.resolve()), "speaker_id": args.speaker_id,
                    "purpose": "engineering"} for p in files]
    protocol = None
    if any(row.get("protocol_id") or row.get("split") for row in sources):
        fields = ("protocol_id", "inventory_id", "split_protocol", "split", "purpose")
        for field in fields:
            values = {row.get(field, "") for row in sources}
            if len(values) != 1 or not next(iter(values)):
                raise ValueError(f"Mixed/missing split metadata: {field}")
        role = sources[0]["split"]
        if role not in ("train", "dev", "test"):
            raise ValueError("Unknown data split role")
        sidecar = source.parent / "protocol.json"
        if not sidecar.exists():
            raise ValueError("Split CSV must remain alongside its protocol.json")
        audit = json.loads(sidecar.read_text(encoding="utf-8"))
        if (audit.get("protocol_id") != sources[0]["protocol_id"]
                or audit.get("csv_sha256", {}).get(source.stem) != file_sha256(source)):
            raise ValueError("Split CSV differs from its frozen protocol; regenerate splits")
        protocol = {field: sources[0][field] for field in fields}
        protocol["source_csv_sha256"] = file_sha256(source)
        protocol["source_csv"] = str(source)
        protocol["subset_limited"] = bool(args.limit)
        if audit.get("selection"):
            protocol["selection"] = audit["selection"]
            protocol["parent_protocol"] = audit.get("parent_protocol")
    if args.limit is not None and args.limit < 1:
        raise ValueError("limit must be positive")
    if args.limit:
        sources = sources[:args.limit]
    if not sources:
        raise ValueError("No WAV/FLAC files found")
    # Never silently replace earlier caches or combine different split roles.
    output = fresh_directory(output)
    extractor = SpeakerExtractor(device)
    result = {"schema": 2, "audio_config": config["audio"], "data_protocol": protocol, "items": []}
    started = time.perf_counter()
    for i, provenance in enumerate(sources):
        path, speaker_id = Path(provenance["path"]), provenance.get("speaker_id")
        print(f"[{i + 1}/{len(sources)}] {path}", flush=True)
        digest = file_sha256(path)
        if provenance.get("sha256") and provenance["sha256"] != digest:
            raise ValueError(f"Audio content changed after inventory: {path}")
        features = process_audio(path, config["audio"], extractor, speaker_id)
        if file_sha256(path) != digest:
            raise ValueError(f"Audio changed during preprocessing: {path}")
        metadata = features["metadata"]
        metadata["audio_sha256"] = digest
        metadata["data_provenance"] = dict(provenance, sha256=digest)
        metadata["formal_data_issues"] = metadata_issues(provenance)
        feature_path = output / f"{path.stem}_{digest[:16]}.pt"
        if feature_path.exists():
            raise ValueError(f"Duplicate feature output; audit/deduplicate the input CSV first: {path}")
        torch.save(features, feature_path)
        save_json(feature_path.with_suffix(".json"), metadata)
        if args.plots:
            plot_features(features["wave"].numpy(), features["mel"].numpy(), features["f0"].numpy(),
                          config["audio"], feature_path.with_suffix(".png"))
        result["items"].append({"audio": str(path.resolve()), "features": str(feature_path),
                                "speaker_id": speaker_id, "duration_seconds": metadata["duration_seconds"],
                                "audio_sha256": digest, "transcript": provenance.get("transcript", ""),
                                "corpus_id": provenance.get("corpus_id", ""),
                                "split": provenance.get("split"),
                                "formal_data_issues": metadata["formal_data_issues"]})
        # Save after every successful file so an interrupted run retains usable results.
        save_json(output / "manifest.json", result)
        progress = {"phase": "preparing", "completed": i + 1, "total": len(sources),
                    "elapsed_seconds": time.perf_counter() - started,
                    "audio_seconds": sum(row["duration_seconds"] for row in result["items"]),
                    "last_speaker": speaker_id, "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        atomic_save_json(output / "progress.json", progress, critical=False)
    return {"manifest": str(output / "manifest.json"), "utterances": len(result["items"]),
            "hours": sum(row["duration_seconds"] for row in result["items"]) / 3600}


def read_manifest(path: str | Path) -> dict:
    with Path(path).open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    if not manifest.get("items"):
        raise ValueError("Manifest is empty")
    return manifest

@torch.inference_mode()
def compare_audio(data: dict, output: Path, extractor: SpeakerExtractor) -> dict:
    """Display the two signals with shared amplitude and log-mel scales."""
    config = data["audio_config"]
    pcm = read_audio(output, config["sample_rate"], remove_dc=config.get("remove_dc", False))
    generated = torch.from_numpy(pcm)
    mel, _ = MelTransform(config)(generated[None])
    cosine = torch.nn.functional.cosine_similarity(data["speaker"], extractor(pcm), dim=0)
    low = min(float(data["mel"].min()), float(mel.min()))
    high = max(float(data["mel"].max()), float(mel.max()))

    def preview(wave, spectrum):
        peaks = torch.nn.functional.adaptive_max_pool1d(wave.abs()[None, None], 448)
        scaled = (spectrum - low) / max(high - low, 1e-6)
        pixels = torch.nn.functional.interpolate(scaled[None, None], size=(80, 448),
                                                  mode="bilinear", align_corners=False)[0, 0]
        matrix = (pixels.flip(0) * 255).clamp(0, 255).byte().numpy()
        return {"peaks": peaks.flatten().tolist(),
                "mel": base64.b64encode(matrix.tobytes()).decode("ascii")}

    return {"cosine": float(cosine), "source": preview(data["wave"], data["mel"]),
            "output": preview(generated, mel[0])}
