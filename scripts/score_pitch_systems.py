"""Score every utterance. Retain archived test WER and add a second ASR diagnostic."""
from statistics import median

import soundfile as sf
import torch
import torchaudio
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from compare_pitch_systems import DEV, MODES, OUT, read
from evaluate_anonymization_dev_20261125 import WHISPER
from vqanon.common import ROOT, atomic_save_json, configure_runtime
from vqanon.corpus import file_sha256
from vqanon.intelligibility import greedy_ctc, token_errors

FINAL = ROOT / "artifacts/anonymization_final_20261213"


def summarize(rows):
    errors = sum(row["errors"] for row in rows)
    words = sum(row["reference_words"] for row in rows)
    return {"errors": errors, "words": words, "wer": errors / words,
            "median": median(row["wer"] for row in rows),
            "capped": [i for i, r in enumerate(rows, 1) if r.get("capped")]}


def recordings(split):
    folder = DEV if split == "dev" else FINAL
    for i, pair in enumerate(read(folder / "plan.json")["pairs"], 1):
        controls = folder / "source_reconstruction_controls"
        paths = {"source": controls / f"trial_{i:02d}_source.wav",
                 "reconstruction": controls / f"trial_{i:02d}_reconstruction.wav",
                 "random": folder / "anonymous_audio" / f"trial_{i:02d}.wav"}
        if split == "dev":
            for mode in ("source", *MODES):
                paths[mode] = OUT / f"{i:02d}_{mode}.wav"
        for mode, path in paths.items():
            wave, sr = sf.read(path, dtype="float32")
            if sr != 16000:
                raise ValueError(path)
            yield i, mode, wave, pair["transcript"]


@torch.inference_mode()
def main():
    configure_runtime()
    torch.set_num_threads(3)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not (OUT / "asv.json").is_file():
        raise RuntimeError("Finish synthesis before scoring")
    processor = WhisperProcessor.from_pretrained(WHISPER, local_files_only=True)
    normalize = processor.tokenizer._normalize
    whisper = WhisperForConditionalGeneration.from_pretrained(
        WHISPER, local_files_only=True, use_safetensors=True).to(device).eval()
    cache = ROOT / "data/models/asr_control/torchaudio_2.4.1"
    checkpoint = cache / "wav2vec2_fairseq_base_ls960_asr_ls960.pth"
    if file_sha256(checkpoint) != read(cache / "source.json")["sha256"]:
        raise ValueError("CTC checkpoint mismatch")
    bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
    ctc = bundle.get_model(dl_kwargs={"model_dir": str(cache), "weights_only": True}).to(device).eval()
    for split in ("dev", "test"):
        dest = OUT / f"{split}_asr.json"
        if dest.exists():
            continue
        records = {"ctc": {}, "whisper": {}}
        for i, mode, wave, reference in recordings(split):
            logits, _ = ctc(torch.from_numpy(wave).unsqueeze(0).to(device))
            text = greedy_ctc(logits[0].argmax(-1).cpu(), bundle.get_labels())
            ref = normalize(reference).split()
            counts = token_errors(ref, normalize(text).split())
            records["ctc"].setdefault(mode, []).append({"text": text, **counts})
            if split == "dev":
                features = processor(wave, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
                ids = whisper.generate(input_features=features.input_features.to(device),
                                       attention_mask=features.attention_mask.to(device),
                                       do_sample=False, num_beams=1, max_new_tokens=192)
                text = processor.batch_decode(ids, skip_special_tokens=True)[0]
                counts = token_errors(ref, normalize(text).split())
                records["whisper"].setdefault(mode, []).append(
                    {"text": text, "tokens": int(ids.size(-1)), "capped": ids.size(-1) >= 192, **counts})
            print(split, i, mode, flush=True)
        if split == "test":
            archived = read(FINAL / "controls.json")["items"]
            flags = read(FINAL / "asr.json")["items"]
            for mode, key in (("source", "source"), ("random", "anonymous"), ("reconstruction", "reconstruction")):
                records["whisper"][mode] = [
                    {**row[key], "capped": not flag[key + "_complete"] if key != "reconstruction" else None}
                    for row, flag in zip(archived, flags, strict=True)]
        summary = {name: {key: summarize(rows) for key, rows in groups.items()} for name, groups in records.items()}
        atomic_save_json(dest, {"split": split, "records": records, "summary": summary,
                                "ctc_training_overlap": True, "whisper_archived": split == "test"})


if __name__ == "__main__":
    main()

