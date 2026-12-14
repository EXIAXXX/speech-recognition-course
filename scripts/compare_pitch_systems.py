"""Matched pitch ablation. Requires the archived dev plan, CREMA-D panel and model caches."""
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from evaluate_anonymization_dev_20261125 import eer
from evaluate_cremad_uar import DATA, LABELS, load_ser
from vqanon.audio import bound_excitation_pitch, make_prosody, read_audio, transform_f0
from vqanon.common import ROOT, atomic_save_json, configure_runtime, load_tensor_file
from vqanon.corpus import file_sha256
from vqanon.coverage_inference import reconstruct_utterance
from vqanon.emotion_metrics import evaluate
from vqanon.features import process_audio
from vqanon.speaker import SpeakerExtractor, select_pseudo
from vqanon.training import _inference_checkpoint_parts, _inference_model
from vqanon.vocoder_adaptation import configure_decoder_precision

DEV = ROOT / "artifacts/anonymization_dev_20261125_002"
OUT = ROOT / "artifacts/pitch_comparison_20261214"
WEIGHTS = ROOT / "artifacts/submission_weights_20261125"
MODES = ("original", "random", "target_mean")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def score_matrix(scores):
    if scores.shape != (25, 25) or not np.isfinite(scores).all():
        raise ValueError("Expected 25 aligned speakers")
    targets = np.eye(25, dtype=bool)
    hits = (scores.argmax(axis=1) == np.arange(25))
    return {"eer": eer(targets.flatten(), scores.flatten()), "top1_correct": int(hits.sum()),
            "top1": float(hits.mean()), "scores": scores.tolist()}


def conditions(data, pool, seed, model, device, identity):
    pseudo, mean, selection = select_pseudo(data["speaker"], pool, seed, exclude_speaker=identity)
    factor = float(np.random.default_rng(seed).uniform(.8, 1.2))
    waves = {"source": data["wave"]}
    selection["bounded_frames"] = {}
    for mode in MODES:
        f0 = transform_f0(data["f0"], mode, factor, mean)
        f0, count = bound_excitation_pitch(f0)
        selection["bounded_frames"][mode] = count
        inputs = {"speaker": pseudo, "mel": data["mel"], "prosody": make_prosody(f0, data["energy"])}
        waves[mode] = reconstruct_utterance(model, inputs, device, data["audio_config"]["hop_length"])
    return waves, selection


def evaluate_dev(plan, config, model, pool, extractor, device):
    previous = read(DEV / "exports.json")["items"]
    enrollment = []
    embeddings = {key: [] for key in ("source", *MODES)}
    records = []
    for i, pair in enumerate(plan["pairs"], 1):
        identity = pair["speaker_id"]
        for role in ("enrollment", "trial"):
            path = Path(pair[role + "_path"])
            if file_sha256(path) != pair[role + "_sha256"]:
                raise ValueError(f"Changed input: {path}")
        enrollment.append(extractor(read_audio(Path(pair["enrollment_path"]), 16000,
                                               remove_dc=config["audio"].get("remove_dc", False))))
        data = process_audio(Path(pair["trial_path"]), config["audio"], extractor, identity)
        waves, selection = conditions(data, pool, plan["seed"] + i, model, device, identity)
        if selection["selected_ids"] != previous[i-1]["speaker_selection"]["selected_ids"]:
            raise ValueError("Pseudo identity changed")
        digests = {}
        for mode, wave in waves.items():
            embeddings[mode].append(extractor(wave.numpy()))
            path = OUT / f"{i:02d}_{mode}.wav"
            sf.write(path, wave.numpy(), 16000, subtype="PCM_16")
            digests[mode] = file_sha256(path)
        records.append({"speaker_id": identity, "seed": plan["seed"] + i, "hashes": digests, "bounded_frames": selection["bounded_frames"],
                        "random_matches_archive": digests["random"] == previous[i-1]["anonymous_sha256"]})
        print("Dev", i, flush=True)
    enroll = F.normalize(torch.stack(enrollment), dim=-1)
    scores = {}
    for mode, vectors in embeddings.items():
        scores[mode] = score_matrix((F.normalize(torch.stack(vectors), dim=-1) @ enroll.T).numpy())
    atomic_save_json(OUT / "asv.json", {"records": records, "metrics": scores})


def evaluate_emotion(config, model, pool, extractor, device):
    frontend, ser = load_ser(device)
    rows = {key: [] for key in ("source", *MODES)}
    for i, item in enumerate(read(DATA / "panel.json")["items"], 1):
        path = DATA / (item["utterance_id"] + ".wav")
        if file_sha256(path) != item["sha256"]:
            raise ValueError(path)
        data = process_audio(path, config["audio"], extractor)
        waves, selection = conditions(data, pool, 20261125 + i, model, device, None)
        for mode, wave in waves.items():
            features = frontend(wave.numpy(), sampling_rate=16000, return_tensors="pt")
            pred = ser.config.id2label[int(ser(**features.to(device)).logits.argmax().item())]
            rows[mode].append({**item, "prediction": pred, "bounded_frames": selection["bounded_frames"].get(mode, 0)})
        print("CREMA-D", i, flush=True)
    metrics = {mode: evaluate(group, list(LABELS.values())) for mode, group in rows.items()}
    atomic_save_json(OUT / "emotion.json", {"records": rows, "metrics": metrics})


@torch.inference_mode()
def main():
    configure_runtime()
    configure_decoder_precision()
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    plan = read(DEV / "plan.json")
    manifest = read(WEIGHTS / "manifest.json")
    if plan["checkpoint_sha256"] != manifest["source_checkpoint_sha256"]:
        raise ValueError("Model differs from the archived dev checkpoint")
    for item in manifest["files"]:
        if item["path"].endswith(".pt") and file_sha256(WEIGHTS / item["path"]) != item["sha256"]:
            raise ValueError("Weights or pool changed")
    OUT.mkdir(exist_ok=True)
    pool = load_tensor_file(WEIGHTS / "speaker_pool.pt", "cpu")
    config, weights, _ = _inference_checkpoint_parts(load_tensor_file(WEIGHTS / "model.pt", "cpu"))
    model = _inference_model(config, weights, device)
    model.load_state_dict(weights, strict=True)
    extractor = SpeakerExtractor(torch.device("cpu"))
    if not (OUT / "asv.json").exists():
        evaluate_dev(plan, config, model, pool, extractor, device)
    if not (OUT / "emotion.json").exists():
        evaluate_emotion(config, model, pool, extractor, device)


if __name__ == "__main__":
    main()

