"""Four-class, audio-voted CREMA-D paired evaluation with a frozen SUPERB ER classifier."""
import csv
from transformers import Wav2Vec2Config
import json
from pathlib import Path

import numpy as np
import torch
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForSequenceClassification

from prepare_cremad_evaluation import DATA, LABELS, REV
from vqanon.audio import make_prosody, transform_f0
from vqanon.common import ROOT, configure_runtime, load_tensor_file, save_json
from vqanon.corpus import file_sha256
from vqanon.coverage_inference import reconstruct_utterance
from vqanon.emotion_metrics import evaluate
from vqanon.features import process_audio
from vqanon.speaker import SpeakerExtractor, select_pseudo
from vqanon.training import _inference_checkpoint_parts, _inference_model
from vqanon.vocoder_adaptation import configure_decoder_precision

SER_REV = "441a7599c3b22107314dcbd9166621c5c83f2cc5"
SER_HASH = "dac0f46128deec048751ce33eb1a9caecb570904d3d6cf732d6ec345cd6c2e1b"
OUT = ROOT / "artifacts/ser_cremad_frozen_20261213"


def load_ser(device):
    ser_dir = ROOT / "data/models/superb_er" / SER_REV
    if file_sha256(ser_dir / "pytorch_model.bin") != SER_HASH:
        raise ValueError("SER weight digest mismatch")
    frontend = Wav2Vec2FeatureExtractor.from_pretrained(ser_dir, local_files_only=True)
    ser = Wav2Vec2ForSequenceClassification(Wav2Vec2Config.from_pretrained(ser_dir, local_files_only=True))
    state = torch.load(ser_dir / "pytorch_model.bin", map_location="cpu", weights_only=True)
    # Torch 2.4 stores weight normalization under parametrizations; preserve both learned tensors.
    prefix = "wav2vec2.encoder.pos_conv_embed.conv."
    if prefix + "parametrizations.weight.original0" in ser.state_dict():
        state[prefix + "parametrizations.weight.original0"] = state.pop(prefix + "weight_g")
        state[prefix + "parametrizations.weight.original1"] = state.pop(prefix + "weight_v")
    ser.load_state_dict(state, strict=True)
    del state
    ser.to(device).eval()
    return frontend, ser


@torch.inference_mode()
def main():
    configure_runtime()
    configure_decoder_precision()
    torch.set_num_threads(3)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    panel = json.loads((DATA / "panel.json").read_text())["items"]
    frontend, ser = load_ser(device)
    weights_dir = ROOT / "artifacts/submission_weights_20261125"
    for filename in ("model.pt", "speaker_pool.pt"):
        manifest = json.loads((weights_dir / "manifest.json").read_text())
        expected = next(row["sha256"] for row in manifest["files"] if row["path"] == filename)
        if file_sha256(weights_dir / filename) != expected:
            raise ValueError(f"{filename} digest mismatch")
    pool = load_tensor_file(weights_dir / "speaker_pool.pt", "cpu")
    config, weights, step = _inference_checkpoint_parts(load_tensor_file(weights_dir / "model.pt", "cpu"))
    model = _inference_model(config, weights, device)
    model.load_state_dict(weights, strict=True)
    del weights
    extractor = SpeakerExtractor(torch.device("cpu"))
    OUT.mkdir(exist_ok=True)
    if (OUT / "result.json").exists():
        raise FileExistsError("Existing final scores")
    rows = {condition: [] for condition in ("source", "reconstruction", "anonymous")}
    for idx, item in enumerate(panel, 1):
        name = item["utterance_id"]
        path = DATA / (name + ".wav")
        if file_sha256(path) != item["sha256"]:
            raise ValueError(name)
        data = process_audio(path, config["audio"], extractor, "CREMAD:" + item["actor"])
        seed = 20261125 + idx
        speaker, mean, _ = select_pseudo(data["speaker"], pool, seed)
        factor = float(np.random.default_rng(seed).uniform(.8, 1.2))
        f0 = transform_f0(data["f0"], "random", factor, mean)
        waves = {"source": data["wave"]}
        for condition, prosody, identity in (("reconstruction", data["prosody"], data["speaker"]),
                                              ("anonymous", make_prosody(f0, data["energy"]), speaker)):
            waves[condition] = reconstruct_utterance(model, {"mel": data["mel"], "prosody": prosody,
                        "speaker": identity}, device, config["audio"]["hop_length"])
        for condition, wave in waves.items():
            features = frontend(wave.cpu().numpy().reshape(-1), sampling_rate=16000, return_tensors="pt")
            logits = ser(**features.to(device)).logits
            pred = ser.config.id2label[int(logits.argmax(-1).item())]
            rows[condition].append({**item, "prediction": pred})
        print(f"Scored {idx}/{len(panel)}", flush=True)
    result = {}
    for condition, records in rows.items():
        with (OUT / f"{condition}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        result[condition] = evaluate(records, list(LABELS.values()))
    save_json(OUT / "result.json", {"cremad_revision": REV, "panel_sha256": file_sha256(DATA / "panel.json"),
              "source_labels": "audio-only unique majority vote", "speakers": len(set(x["actor"] for x in panel)),
              "ser_model": "superb/wav2vec2-base-superb-er", "ser_revision": SER_REV, "ser_sha256": SER_HASH,
              "anonymizer_step": step, "conditions": result})


if __name__ == "__main__":
    main()

