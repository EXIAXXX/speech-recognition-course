"""Paired source/reconstruction/anonymization listening and ASR control."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from vqanon.common import ROOT, choose_device, configure_runtime, load_tensor_file, save_json
from vqanon.corpus import file_sha256
from vqanon.features import process_audio
from vqanon.intelligibility import token_errors
from vqanon.speaker import SpeakerExtractor
from vqanon.training import _inference_checkpoint_parts, _inference_model
from vqanon.vocoder_adaptation import configure_decoder_precision
from vqanon.coverage_inference import reconstruct_utterance


def main():
    configure_runtime()
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    split = parser.parse_args().split
    out = ROOT / "artifacts" / ("anonymization_final_20261213" if split == "test" else "anonymization_dev_20261125_002")
    if (out / "controls.json").exists():
        raise FileExistsError("Preserving previous paired control results")
    plan = json.loads((out / "plan.json").read_text(encoding="utf-8"))
    exports = json.loads((out / "exports.json").read_text(encoding="utf-8"))
    training = ROOT / "artifacts/multispeaker_pilot_20261026_001/local_mains_continuous_20261119"
    latest = json.loads((training / "latest.json").read_text(encoding="utf-8"))
    checkpoint_path = Path(latest["checkpoint"])
    if file_sha256(checkpoint_path) != plan["checkpoint_sha256"]:
        raise ValueError("Checkpoint changed since anonymous trials were generated")
    checkpoint = load_tensor_file(checkpoint_path, "cpu")
    config, weights, step = _inference_checkpoint_parts(checkpoint)
    if step != plan["checkpoint_step"]:
        raise ValueError("Checkpoint step differs from fixed anonymous trials")
    device = choose_device("cuda")
    extractor = SpeakerExtractor(torch.device("cpu"))
    configure_decoder_precision()
    model = _inference_model(config, weights, device)
    model.load_state_dict(weights, strict=True)
    root = out / "source_reconstruction_controls"
    root.mkdir()
    for item in exports["items"]:
        trial_path = Path(item["trial_path"])
        if file_sha256(trial_path) != item["trial_sha256"]:
            raise ValueError("Trial audio no longer matches frozen manifest")
        data = process_audio(trial_path, config["audio"], extractor, item["speaker_id"])
        wave = reconstruct_utterance(model, {"mel": data["mel"], "prosody": data["prosody"],
                                             "speaker": data["speaker"]}, device,
                                    config["audio"]["hop_length"])
        source_out = root / f"trial_{item['index']:02d}_source.wav"
        recon_out = root / f"trial_{item['index']:02d}_reconstruction.wav"
        sf.write(source_out, data["wave"].numpy(), config["audio"]["sample_rate"], subtype="PCM_16")
        sf.write(recon_out, wave.numpy(), config["audio"]["sample_rate"], subtype="PCM_16")
    del model, checkpoint, weights
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    whisper_path = ROOT / "data/models/whisper_base_en/911407f4214e0e1d82085af863093ec0b66f9cd6"
    processor = WhisperProcessor.from_pretrained(whisper_path, local_files_only=True)
    asr = WhisperForConditionalGeneration.from_pretrained(whisper_path, local_files_only=True,
                                                          use_safetensors=True).cuda().eval().requires_grad_(False)
    conditions = {"source": [], "reconstruction": [], "anonymous": []}
    records = []
    with torch.inference_mode():
        for item in exports["items"]:
            waves = {
                "source": sf.read(root / f"trial_{item['index']:02d}_source.wav", dtype="float32")[0],
                "reconstruction": sf.read(root / f"trial_{item['index']:02d}_reconstruction.wav", dtype="float32")[0],
                "anonymous": sf.read(out / "anonymous_audio" / f"trial_{item['index']:02d}.wav", dtype="float32")[0],
            }
            reference = processor.tokenizer._normalize(item["transcript"]).split()
            result = {"index": item["index"], "speaker_id": item["speaker_id"], "trial_path": item["trial_path"],
                      "transcript": item["transcript"]}
            for name, wave in waves.items():
                features = processor(wave, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
                tokens = asr.generate(input_features=features.input_features.cuda(),
                                      attention_mask=features.attention_mask.cuda(),
                                      do_sample=False, num_beams=1, max_new_tokens=192)
                hypothesis = processor.batch_decode(tokens, skip_special_tokens=True)[0]
                norm = processor.tokenizer._normalize(hypothesis).split()
                err = token_errors(reference, norm)
                conditions[name].append(err)
                result[name] = {"hypothesis": hypothesis, **err}
            records.append(result)
            save_json(out / "controls_partial.json", {"items": records})
            print(f"Scored source/reconstruction/anonymous {item['index']}/25", flush=True)
    summary = {}
    for name, rows in conditions.items():
        words = sum(row["reference_words"] for row in rows)
        errors = sum(row["errors"] for row in rows)
        summary[name] = {"utterances": len(rows), "reference_words": words, "errors": errors,
                         "wer": errors / words}
    save_json(out / "controls.json", {"items": records, "summary": summary,
        "interpretation": f"Paired fixed-{split} ASR diagnostic; source speaker reconstruction isolates the analysis/synthesis route from identity/F0 anonymization. No subjective acceptance claim.",
        "test_opened": split == "test", "training_performed": False})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
