"""Fixed 25-speaker development evaluation of the paused main checkpoint.

Uses one enrollment and one different-utterance trial per speaker. Final test
audio is never read. The EER is a local ECAPA diagnostic, not a VoicePrivacy
benchmark or a claim that anonymity has passed.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from vqanon.common import ROOT, choose_device, configure_runtime, load_tensor_file, save_json
from vqanon.corpus import file_sha256, read_csv
from vqanon.features import process_audio
from vqanon.intelligibility import token_errors
from vqanon.speaker import SpeakerExtractor, select_pseudo
from vqanon.audio import make_prosody, transform_f0
from vqanon.training import _inference_checkpoint_parts, _inference_model
from vqanon.vocoder_adaptation import configure_decoder_precision
from vqanon.coverage_inference import reconstruct_utterance

JOB = ROOT / "artifacts/multispeaker_pilot_20261026_001"
TRAINING = JOB / "local_mains_continuous_20261119"
SPLITS = ROOT / "data/acquisition/librispeech_clean100_001/splits"
DEV_CSV = SPLITS / "dev.csv"
DEV_PROTOCOL = SPLITS / "protocol.json"
POOL_PATH = JOB / "speaker_pool.pt"
WHISPER = ROOT / "data/models/whisper_base_en/911407f4214e0e1d82085af863093ec0b66f9cd6"
OUT = ROOT / "artifacts/anonymization_dev_20261125_002"
SEED = 20261125


def select_pairs(rows: list[dict], expected_speakers: int = 25, split: str = "dev") -> list[dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if row.get("split") != split or row.get("split_protocol") != "speaker-disjoint":
            raise ValueError("Manifest split or speaker-disjoint protocol mismatch")
        if row.get("purpose") != "research" or not row.get("transcript"):
            raise ValueError("Formal-provenance transcript rows are required")
        if float(row.get("duration_seconds", 0)) > 30:
            continue
        groups[row["speaker_id"]].append(row)
    if len(groups) != expected_speakers:
        raise ValueError(f"Expected {expected_speakers} dev speakers; found {len(groups)}")
    selected = []
    for speaker in sorted(groups):
        candidates = sorted(groups[speaker], key=lambda row: row["path"])
        if len(candidates) < 2:
            raise ValueError(f"Need two distinct utterances for {speaker}")
        start = int(hashlib.sha256(f"{SEED}:{speaker}".encode()).hexdigest(), 16) % len(candidates)
        enrollment = candidates[start]
        trial = next((candidates[(start + offset) % len(candidates)]
                      for offset in range(1, len(candidates))
                      if candidates[(start + offset) % len(candidates)]["sha256"] != enrollment["sha256"]), None)
        if trial is None:
            raise ValueError(f"Could not select a distinct trial utterance for {speaker}")
        selected.append({"speaker_id": speaker, "enrollment": enrollment, "trial": trial})
    return selected


def eer(targets: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    targets = targets[order].astype(bool)
    positives, negatives = int(targets.sum()), int((~targets).sum())
    if not positives or not negatives:
        raise ValueError("EER requires both genuine and impostor trials")
    # A single threshold includes every tied score, regardless of label order.
    ends = np.r_[np.flatnonzero(np.diff(sorted_scores)), len(scores) - 1]
    tpr = np.r_[0.0, np.cumsum(targets)[ends] / positives]
    fpr = np.r_[0.0, np.cumsum(~targets)[ends] / negatives]
    fnr = 1 - tpr
    delta = fnr - fpr
    crossing = np.flatnonzero(delta[:-1] * delta[1:] <= 0)
    if len(crossing):
        i = int(crossing[0])
        weight = delta[i] / (delta[i] - delta[i + 1]) if delta[i] != delta[i + 1] else 0.0
        return float(fpr[i] + weight * (fpr[i + 1] - fpr[i]))
    i = int(np.argmin(np.abs(delta)))
    return float((fpr[i] + fnr[i]) / 2)


def asr_one(model, processor, wave: np.ndarray) -> tuple[str, bool]:
    inputs = processor(wave, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
    tokens = model.generate(input_features=inputs.input_features.cuda(),
                            attention_mask=inputs.attention_mask.cuda(),
                            do_sample=False, num_beams=1, max_new_tokens=192)
    return processor.batch_decode(tokens, skip_special_tokens=True)[0], tokens.size(-1) < 192


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    split = parser.parse_args().split
    final = split == "test"
    out = ROOT / "artifacts/anonymization_final_20261213" if final else OUT
    manifest = SPLITS / f"{split}.csv"
    configure_runtime()
    torch.set_num_threads(4)
    if out.exists():
        raise FileExistsError(f"Preserving previous result; choose a fresh directory: {out}")
    state_info = json.loads((TRAINING / "state.json").read_text(encoding="utf-8"))
    control = json.loads((TRAINING / "control.json").read_text(encoding="utf-8"))
    if state_info.get("state") != "paused_by_user" or control.get("enabled") is not False:
        raise RuntimeError("Training must remain paused during fixed inference evaluation")
    latest = json.loads((TRAINING / "latest.json").read_text(encoding="utf-8"))
    checkpoint = Path(latest["checkpoint"]).resolve()
    if not checkpoint.is_relative_to(TRAINING.resolve()):
        raise ValueError("Latest checkpoint is outside the training directory")
    manifest_hash = file_sha256(manifest)
    frozen_protocol = json.loads(DEV_PROTOCOL.read_text(encoding="utf-8"))
    if frozen_protocol.get("protocol") != "speaker-disjoint" or frozen_protocol.get("purpose") != "research":
        raise ValueError("Frozen speaker-disjoint research protocol required")
    if frozen_protocol.get("csv_sha256", {}).get(split) != manifest_hash:
        raise ValueError("Dev CSV does not match its frozen protocol")
    if final:
        reference = json.loads((OUT / "plan.json").read_text(encoding="utf-8"))
        if file_sha256(checkpoint) != reference["checkpoint_sha256"] or SEED != reference["seed"]:
            raise ValueError("Final model or selection seed differs from development")
    rows = read_csv(manifest)
    pairs = select_pairs(rows, split=split)
    pool = load_tensor_file(POOL_PATH, "cpu")
    if len(pool["speaker_ids"]) != 201 or pool["data_protocol"].get("split") != "train":
        raise ValueError("Expected the audited 201-speaker train-only pool")
    if set(pool["speaker_ids"]) & {pair["speaker_id"] for pair in pairs}:
        raise ValueError("Speaker overlap between training pool and dev is not permitted")
    from vqanon.common import load_tensor_file as load
    checkpoint_state = load(checkpoint, "cpu")
    config, weights, step = _inference_checkpoint_parts(checkpoint_state)
    if step != latest["step"]:
        raise ValueError("Checkpoint step differs from latest pointer")

    out.mkdir(parents=True)
    (out / "anonymous_audio").mkdir()
    plan = {
        "kind": f"speaker_disjoint_{split}_anonymization_evaluation", "split": split,
        "seed": SEED, "sample_size": {"speakers": 25, "enrollment_utterances": 25, "trial_utterances": 25},
        "selection": "SHA256(seed:speaker_id) start; enrollment and trial are distinct LibriSpeech utterances",
        "enrollment_role": "raw enrollment; never used for training or speaker-pool construction",
        "trial_role": "one separate utterance per speaker; raw and anonymous both scored",
        "checkpoint": str(checkpoint), "checkpoint_sha256": file_sha256(checkpoint),
        "checkpoint_step": step, "model_updates": latest["model_updates"],
        "pool": str(POOL_PATH), "pool_speakers": len(pool["speaker_ids"]),
        "pool_split": "train only", "split_protocol": str(DEV_PROTOCOL),
        "split_protocol_id": frozen_protocol["protocol_id"], f"{split}_csv_sha256": manifest_hash,
        "pairs": [{"speaker_id": pair["speaker_id"],
                   "enrollment_path": pair["enrollment"]["path"],
                   "enrollment_sha256": pair["enrollment"]["sha256"],
                   "trial_path": pair["trial"]["path"],
                   "trial_sha256": pair["trial"]["sha256"],
                   "transcript": pair["trial"]["transcript"]} for pair in pairs],
        "asv": "SpeechBrain ECAPA VoxCeleb embeddings; cosine similarity; one raw enrollment per speaker; all 25 identities as claims",
        "asr": "local Whisper base.en, deterministic greedy decode; same normalization for source and anonymous",
        "f0_strategy": "random factor 0.8-1.2, per-trial seed derived from the fixed seed and trial index",
        "inference_protocol": "context32_v1; zero prosody/log-floor mel padding, full-utterance forward, crop both edges",
        "limitations": [f"Internal {split} evaluation with one trial per speaker.",
                        "ECAPA cosine/EER is a fixed-attacker proxy, not adaptive or universal anonymity.",
                        "No emotion-labelled dataset is present; SER UAR is not computed."],
        "test_opened": final, "cloud_used": False, "training_performed": False,
        "quality_accepted": False,
    }
    save_json(out / "plan.json", plan)

    device = choose_device("cuda")
    extractor = SpeakerExtractor(torch.device("cpu"))
    configure_decoder_precision()
    model = _inference_model(config, weights, device)
    model.load_state_dict(weights, strict=True)
    del checkpoint_state, weights
    enroll_embeddings = []
    source_trial_embeddings = []
    anon_trial_embeddings = []
    trial_records = []
    selected_ids = set()
    started = time.perf_counter()
    for index, pair in enumerate(pairs, 1):
        enrollment = pair["enrollment"]
        trial = pair["trial"]
        for row in (enrollment, trial):
            if file_sha256(row["path"]) != row["sha256"]:
                raise ValueError(f"Source audio hash mismatch: {row['path']}")
        enroll_data = process_audio(Path(enrollment["path"]), config["audio"], extractor, pair["speaker_id"])
        trial_data = process_audio(Path(trial["path"]), config["audio"], extractor, pair["speaker_id"])
        speaker, target_mean, selection = select_pseudo(trial_data["speaker"], pool,
                                                         SEED + index, exclude_speaker=pair["speaker_id"])
        if len(selection["selected_ids"]) != 100 or selection["candidate_speakers"] != 201:
            raise ValueError("Paper-style farthest-200/random-100 speaker selection failed")
        if pair["speaker_id"] in selection["selected_ids"]:
            raise ValueError("Source identity entered selected pseudo-speaker set")
        selected_ids.update(selection["selected_ids"])
        factor = float(np.random.default_rng(SEED + index).uniform(.8, 1.2))
        f0 = transform_f0(trial_data["f0"], "random", factor, target_mean)
        rhythm = make_prosody(f0, trial_data["energy"])
        with torch.inference_mode():
            generated, stats = reconstruct_utterance(model,
                {"mel": trial_data["mel"], "prosody": rhythm, "speaker": speaker},
                device, config["audio"]["hop_length"], return_stats=True)
        generated = generated.numpy()
        anonymous_path = out / "anonymous_audio" / f"trial_{index:02d}.wav"
        sf.write(anonymous_path, generated, config["audio"]["sample_rate"], subtype="PCM_16")
        anon_embedding = extractor(generated)
        enroll_embeddings.append(enroll_data["speaker"])
        source_trial_embeddings.append(trial_data["speaker"])
        anon_trial_embeddings.append(anon_embedding)
        trial_records.append({"index": index, "speaker_id": pair["speaker_id"],
                              "trial_path": trial["path"], "trial_sha256": trial["sha256"],
                              "anonymous_path": str(anonymous_path),
                              "anonymous_sha256": file_sha256(anonymous_path),
                              "transcript": trial["transcript"],
                              "source_wave": trial_data["wave"].numpy(),
                              "anonymous_wave": generated,
                              "speaker_selection": selection, "f0_factor": factor,
                              "active_codes": int(stats["active_codes"]),
                              "clipped_fraction": float((np.abs(generated) >= .999).mean())})
        save_json(out / "progress.json", {"completed": index, "total": 25,
                                          "stage": "anonymous_inference",
                                          "elapsed_seconds": time.perf_counter() - started})
        print(f"Generated anonymous {split} trial {index}/25", flush=True)
    save_json(out / "exports.json", {"inference_protocol": "context32_v1", "items": [
        {key: value for key, value in record.items() if key not in {"source_wave", "anonymous_wave"}}
        for record in trial_records]})
    del model
    gc.collect()
    torch.cuda.empty_cache()

    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    if file_sha256(WHISPER / "model.safetensors") != "d4dd5542fd6a1d35639e21384238f3bfe6c557c849d392b5905d33ee29e71db5":
        raise ValueError("Whisper checkpoint hash differs from the fixed local evaluator")
    processor = WhisperProcessor.from_pretrained(WHISPER, local_files_only=True)
    asr = WhisperForConditionalGeneration.from_pretrained(WHISPER, local_files_only=True,
                                                          use_safetensors=True).cuda().eval().requires_grad_(False)
    asr_records = []
    with torch.inference_mode():
        for index, record in enumerate(trial_records, 1):
            source_raw, source_complete = asr_one(asr, processor, record["source_wave"])
            anon_raw, anon_complete = asr_one(asr, processor, record["anonymous_wave"])
            reference = processor.tokenizer._normalize(record["transcript"])
            source_hyp = processor.tokenizer._normalize(source_raw)
            anon_hyp = processor.tokenizer._normalize(anon_raw)
            asr_records.append({"speaker_id": record["speaker_id"], "transcript": record["transcript"],
                                "source_hypothesis": source_raw, "anonymous_hypothesis": anon_raw,
                                "source_complete": source_complete, "anonymous_complete": anon_complete,
                                "source": token_errors(reference.split(), source_hyp.split()),
                                "anonymous": token_errors(reference.split(), anon_hyp.split())})
            save_json(out / "asr_partial.json", {"items": asr_records, "test_opened": final})
            save_json(out / "progress.json", {"completed": index, "total": 25,
                                              "stage": "whisper_source_and_anonymous",
                                              "elapsed_seconds": time.perf_counter() - started})
            print(f"Scored Whisper source/anonymous {index}/25", flush=True)
    del asr
    gc.collect()
    torch.cuda.empty_cache()

    enroll = F.normalize(torch.stack(enroll_embeddings).float(), dim=-1)
    source_trials = F.normalize(torch.stack(source_trial_embeddings).float(), dim=-1)
    anon_trials = F.normalize(torch.stack(anon_trial_embeddings).float(), dim=-1)
    source_scores = (source_trials @ enroll.T).numpy().reshape(-1)
    anon_scores = (anon_trials @ enroll.T).numpy().reshape(-1)
    targets = np.eye(len(pairs), dtype=bool).reshape(-1)

    def wer_summary(key):
        rows = [row[key] for row in asr_records]
        reference_words = sum(row["reference_words"] for row in rows)
        errors = sum(row["errors"] for row in rows)
        return {"utterances": len(rows), "reference_words": reference_words,
                "errors": errors, "wer": errors / reference_words,
                "complete_decodes": sum(row["source_complete" if key == "source" else "anonymous_complete"]
                                         for row in asr_records)}

    summary = {
        "complete": True,
        "checkpoint_step": step,
        "model_updates": latest["model_updates"],
        "speakers": len(pairs), "enrollment_utterances": len(pairs), "trial_utterances": len(pairs),
        "asr": {"source": wer_summary("source"), "anonymous": wer_summary("anonymous")},
        "asv_ecapa": {
            "trial_scores": int(len(targets)), "genuine_trials": int(targets.sum()),
            "impostor_trials": int((~targets).sum()),
            "source_eer": eer(targets, source_scores),
            "anonymous_eer": eer(targets, anon_scores),
            "source_genuine_mean_cosine": float(source_scores[targets].mean()),
            "anonymous_genuine_mean_cosine": float(anon_scores[targets].mean()),
            "impostor_mean_cosine": float(anon_scores[~targets].mean()),
            "interpretation": "Higher anonymous EER/lower target cosine suggests reduced linkability against this fixed ECAPA attacker; no universal privacy guarantee.",
        },
        "ser_uar": {"status": "not_computed", "reason": "LibriSpeech has no emotion labels; do not infer UAR from ASR or prosody scores."},
        "selected_pseudo_speaker_union_size": len(selected_ids),
        "anonymous_clipped_fraction_max": max(row["clipped_fraction"] for row in trial_records),
        "test_opened": final, "cloud_used": False, "training_performed": False,
        "quality_accepted": False,
        "elapsed_seconds": time.perf_counter() - started,
    }
    save_json(out / "asr.json", {"items": asr_records})
    save_json(out / "asv_scores.json", {
        "speaker_ids": [pair["speaker_id"] for pair in pairs],
        "source_trial_scores": source_scores.reshape(len(pairs), len(pairs)).tolist(),
        "anonymous_trial_scores": anon_scores.reshape(len(pairs), len(pairs)).tolist(),
        "trial_order_matches_enrollment_order": True,
    })
    save_json(out / "result.json", summary)
    save_json(out / "progress.json", {"completed": 25, "total": 25, "stage": "complete",
                                      "elapsed_seconds": summary["elapsed_seconds"]})
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
