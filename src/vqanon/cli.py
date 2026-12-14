from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

from .common import ROOT, choose_device, configure_runtime, read_config, save_json, seed_everything


def parser():
    cli = argparse.ArgumentParser(description="VQ-VAE / prosody / conditional HiFi-GAN: stage-one research tools")
    commands = cli.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser("doctor", help="Check Python, PyTorch, CUDA and driver")
    doctor.add_argument("--output", default="artifacts/environment.json")
    tone = commands.add_parser("synth", help="Create a diagnostic harmonic signal, NOT speech")
    tone.add_argument("--output", default="data/raw/diagnostic.wav")
    tone.add_argument("--seconds", type=float, default=3)
    tone.add_argument("--seed", type=int, default=42)
    demo = commands.add_parser("download-demo", help="Download one public LibriSpeech tutorial clip")
    demo.add_argument("--output", default="data/raw/demo/sample1.flac")
    index = commands.add_parser("data-index", help="Audit LOCAL labelled audio; no downloads/model loads")
    source = index.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", help="CSV: path,speaker_id,transcript,corpus_id,license,source_url,speaker_verified")
    source.add_argument("--librispeech", help="Extracted LibriSpeech root; use official speaker/chapter/transcript layout")
    index.add_argument("--corpus-id", default="LibriSpeech", help="Namespace for the explicit LibriSpeech scanner")
    index.add_argument("--min-seconds", type=float, default=.64)
    index.add_argument("--output", required=True, help="Fresh audit directory")
    split = commands.add_parser("data-split", help="Freeze reproducible train/dev/test CSVs and train-only pool CSV")
    split.add_argument("--inventory", required=True)
    split.add_argument("--output", required=True, help="Fresh split directory")
    split.add_argument("--protocol", choices=["speaker-disjoint", "utterance-disjoint"], default="speaker-disjoint")
    split.add_argument("--seed", type=int, default=42)
    split.add_argument("--dev-fraction", type=float, default=.1)
    split.add_argument("--test-fraction", type=float, default=.1)
    split.add_argument("--engineering", action="store_true", help="Diagnostic fixtures only; never formal-ready")
    prepare = commands.add_parser("prepare", help="Cache mel, F0, energy and actual ECAPA embedding")
    source = prepare.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", help="One WAV/FLAC file, or a folder searched recursively")
    source.add_argument("--manifest", help="UTF-8 CSV with path,speaker_id columns")
    prepare.add_argument("--speaker-id", default=None, help="Explicit label when using --input")
    prepare.add_argument("--output", default="data/processed/demo")
    prepare.add_argument("--plots", action="store_true")
    prepare.add_argument("--limit", type=int, default=None)
    _config_device(prepare)
    forward = commands.add_parser("forward", help="Verify tensor sizes, finite outputs and resource usage")
    forward.add_argument("--features", default=None, help="Prepared .pt file; omitted means random input")
    forward.add_argument("--discriminators", action="store_true")
    forward.add_argument("--output", default="artifacts/forward.json")
    _config_device(forward)
    train = commands.add_parser("train", help="Reconstruction or adversarial training and measured benchmark")
    train.add_argument("--manifest", required=True)
    train.add_argument("--output", required=True, help="Fresh run directory")
    train.add_argument("--steps", type=int, default=20, help="Optimizer updates in THIS run")
    train.add_argument("--warmup", type=int, default=2, help="Updates excluded from steady-state timing")
    train.add_argument("--mode", choices=["reconstruction", "gan"], default="reconstruction")
    train.add_argument("--resume", default=None)
    _config_device(train)
    pool = commands.add_parser("pool", help="Mean ECAPA and F0 per explicitly labelled speaker")
    pool.add_argument("--manifest", required=True)
    pool.add_argument("--output", default="data/processed/speaker_pool.pt")
    infer = commands.add_parser("infer", help="Reconstruct/anonymize using an actual trained checkpoint")
    infer.add_argument("--input", required=True)
    infer.add_argument("--checkpoint", required=True)
    infer.add_argument("--output", required=True)
    infer.add_argument("--compare-audio", action="store_true", help="Compute waveform, mel and speaker comparison")
    infer.add_argument("--pool", default=None)
    infer.add_argument("--source-speaker", default=None, help="Source speaker ID to exclude from the pool")
    infer.add_argument("--debug-pool", action="store_true", help="Allow <200 speakers, explicitly diagnostic")
    infer.add_argument("--f0-strategy", choices=["original", "random", "target_mean"], default="original")
    infer.add_argument("--seed", type=int, default=42)
    infer.add_argument("--max-seconds", type=float, default=30)
    infer.add_argument("--device", default="auto")
    return cli


def _config_device(command):
    command.add_argument("--config", default="configs/debug.yaml")
    command.add_argument("--device", default="auto", help="auto, cuda, cuda:0, cpu")


def download_demo(output: str):
    revision = "8d141c84e3f84c54cd7bbaa851d24edd0f559734"
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    url = f"{endpoint}/datasets/Narsil/asr_dummy/resolve/{revision}/1.flac"
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        request = urllib.request.Request(url, headers={"User-Agent": "vqanon-stage1/0.1"})
        with urllib.request.urlopen(request, timeout=90) as response:
            contents = response.read(10 * 1024 * 1024 + 1)
        if len(contents) > 10 * 1024 * 1024:
            raise ValueError("Demo download unexpectedly exceeds 10 MB")
        path.write_bytes(contents)
    import soundfile as sf
    info = sf.info(path)
    result = {"url": url, "path": str(path.resolve()), "speaker_id": None,
              "dataset": "Narsil/asr_dummy (LibriSpeech-derived demo)", "revision": revision,
              "license": "LibriSpeech-derived audio: CC BY 4.0; verify provenance before formal dataset use",
              "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
              "duration_seconds": info.duration, "sample_rate": info.samplerate,
              "purpose": "single-utterance engineering test; not held-out scientific evaluation"}
    save_json(path.with_suffix(".source.json"), result)
    return result


def main():
    configure_runtime()
    args = parser().parse_args()
    try:
        if args.command == "doctor":
            from .diagnostics import doctor
            result = doctor(args.output)
        elif args.command == "synth":
            from .diagnostics import synthetic_audio
            result = synthetic_audio(args.output, args.seconds, args.seed)
        elif args.command == "download-demo":
            result = download_demo(args.output)
        elif args.command == "data-index":
            from .corpus import inventory, read_csv, scan_librispeech
            rows = read_csv(args.manifest) if args.manifest else scan_librispeech(args.librispeech, args.corpus_id)
            result = inventory(rows, args.output, args.min_seconds)
        elif args.command == "data-split":
            from .corpus import make_splits
            result = make_splits(args.inventory, args.output, args.seed, args.protocol,
                                 args.dev_fraction, args.test_fraction, args.engineering)
        elif args.command == "pool":
            from .features import read_manifest
            from .speaker import build_pool
            result = build_pool(read_manifest(args.manifest), Path(args.output))
        else:
            device = choose_device(args.device)
            if args.command == "infer":
                seed_everything(args.seed)
                from .training import infer
                result = infer(args, device)
            else:
                config = read_config(args.config)
                seed_everything(config["seed"])
                if args.command == "prepare":
                    from .features import prepare
                    result = prepare(args, config, device)
                elif args.command == "forward":
                    from .diagnostics import forward_check
                    result = forward_check(config, device, args.output, args.features, args.discriminators)
                elif args.command == "train":
                    from .training import train
                    result = train(args, config, device)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    except Exception as error:
        import traceback
        traceback.print_exc()
        # Keep a structured failure record, with no implication of completion.
        save_json(ROOT / "artifacts/last_failure.json", {
            "command": args.command, "type": type(error).__name__, "message": str(error),
            "argv": sys.argv[1:], "status": "failed",
        })
        raise SystemExit(1)


if __name__ == "__main__":
    main()
