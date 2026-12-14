from __future__ import annotations

import functools
import json
import random
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from .audio import MelTransform, make_prosody, transform_f0
from .common import atomic_save_json, load_tensor_file, replace_with_retry, save_json
from .features import read_manifest
from .corpus import file_sha256
from .model import Anonymizer, DiscriminatorBank
from .losses import GridExcessLoss, MultiResolutionSTFTLoss
from .speaker import select_pseudo


class FeatureDataset:
    def __init__(self, manifest_path: str, config: dict):
        self.manifest = read_manifest(manifest_path)
        self.config = config
        protocol = self.manifest.get("data_protocol")
        if protocol and protocol.get("split") != "train":
            raise ValueError("Training accepts train only; dev/test must remain held out")
        if self.manifest["audio_config"] != config["audio"]:
            raise ValueError("Feature audio configuration differs from training configuration; prepare again")

    @functools.lru_cache(maxsize=4)
    def load(self, index: int):
        return load_tensor_file(self.manifest["items"][index]["features"])

    def batch(self, count: int, device: torch.device):
        samples = self.config["train"]["segment_samples"]
        hop = self.config["audio"]["hop_length"]
        frames = samples // hop
        waves, mels, rhythms, speakers = [], [], [], []
        for _ in range(count):
            data = self.load(random.randrange(len(self.manifest["items"])))
            available = data["mel"].size(-1)
            if available < frames:
                raise ValueError(f"Audio too short: need >= {samples / self.config['audio']['sample_rate']:.2f}s")
            # Even frame offset preserves the encoder's 50 Hz downsampling grid.
            start = random.randrange((available - frames) // 2 + 1) * 2
            mels.append(data["mel"][:, start:start + frames])
            rhythms.append(data["prosody"][:, start:start + frames])
            speakers.append(data["speaker"])
            waves.append(data["wave"][start * hop:start * hop + samples])
        return tuple(torch.stack(values).to(device) for values in (waves, mels, rhythms, speakers))


def d_loss(real_results, fake_results):
    return sum((1 - real.float()).square().mean() + fake.float().square().mean()
               for (real, _), (fake, _) in zip(real_results, fake_results))


def g_losses(real_results, fake_results):
    adversarial = sum((1 - score.float()).square().mean() for score, _ in fake_results)
    matching = sum(F.l1_loss(fake.float(), real.detach().float())
                   for (_, real_features), (_, fake_features) in zip(real_results, fake_results)
                   for real, fake in zip(real_features, fake_features))
    return adversarial, matching


def _synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def stability_failure(metrics: dict, settings: dict) -> str | None:
    """Catch numerical runaway; low code usage alone is not proof of failure."""
    limits = {"vq": settings.get("max_vq_loss", 1000.0),
              "encoder_rms": settings.get("max_encoder_rms", 30.0)}
    for key, limit in limits.items():
        if not np.isfinite(metrics[key]) or metrics[key] > limit:
            return f"{key}={metrics[key]:.6g} exceeds stability limit {limit:g}"
    return None


def encoder_ramp_multiplier(settings: dict, completed: int) -> float:
    """Ramp after convolution warmup, using cumulative successful updates."""
    duration = settings.get("encoder_lr_ramp_steps", 0)
    if not duration:
        return 1.
    start = settings.get("encoder_lr_start_scale", .01)
    if duration < 0 or not 0 < start <= 1:
        raise ValueError("Encoder ramp requires positive duration and start scale in (0,1]")
    fraction = min(1., max(0., (completed - settings.get("encoder_warmup_steps", 0)) / duration))
    return start + (1. - start) * fraction


def train(args, config: dict, device: torch.device) -> dict:
    if args.steps < 1 or args.warmup < 0 or args.steps <= args.warmup:
        raise ValueError("steps must exceed warmup, and warmup must be nonnegative")
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    # Keep runs immutable: resume into a new directory rather than replacing evidence.
    if (output / "metrics.jsonl").exists() or (output / "checkpoint.pt").exists():
        raise FileExistsError("Output already contains a run. Choose a fresh --output directory")
    save_json(output / "config.json", config)
    dataset = FeatureDataset(args.manifest, config)
    data_evidence = {"manifest": str(Path(args.manifest).resolve()),
                     "manifest_sha256": file_sha256(args.manifest),
                     "protocol": dataset.manifest.get("data_protocol"),
                     "utterances": len(dataset.manifest["items"]),
                     "held_out_evaluation_performed": False}
    save_json(output / "data_evidence.json", data_evidence)
    model = Anonymizer(config).to(device).train()
    bank = DiscriminatorBank(config).to(device).train() if args.mode == "gan" else None
    settings = config["train"]
    if settings.get("freeze_content", False) and not args.resume:
        raise ValueError("freeze_content is for fine-tuning a trained checkpoint; provide --resume")
    amp = settings["amp"] and device.type == "cuda"
    # Independent clipping prevents decoder gradients from suppressing the
    # much smaller codebook update. Optional encoder LR slows moving targets.
    optimizer = torch.optim.AdamW([
        {"params": model.content.net.parameters(), "lr_scale": settings.get("encoder_lr_scale", 1.0)},
        {"params": model.content.quantizer.parameters(), "lr_scale": settings.get("codebook_lr_scale", 1.0)},
        {"params": model.prosody.parameters(), "lr_scale": 1.0},
        {"params": model.decoder.parameters(), "lr_scale": 1.0},
    ], lr=settings["learning_rate"], betas=settings["betas"])
    for group in optimizer.param_groups:
        group["lr"] = settings["learning_rate"] * group["lr_scale"]
    d_optimizer = torch.optim.AdamW(bank.parameters(), lr=settings["learning_rate"], betas=settings["betas"]) if bank else None
    scaler = torch.amp.GradScaler("cuda", init_scale=1024, enabled=amp)
    d_scaler = torch.amp.GradScaler("cuda", init_scale=1024, enabled=amp)
    mel_fn = MelTransform(config["audio"]).to(device)
    stft_fn = MultiResolutionSTFTLoss(settings["stft_resolutions"]).to(device) if settings.get("stft_weight", 0) else None
    grid_weight = settings.get("grid_weight", 0.)
    if grid_weight < 0:
        raise ValueError("grid_weight must be nonnegative")
    grid_fn = GridExcessLoss(config["audio"]["hop_length"]).to(device) if grid_weight else None
    completed, seen_examples = 0, 0
    if args.resume:
        # Keep checkpoint payload on CPU while copying model/optimizer state.
        # Loading all copies on GPU needlessly duplicates a full training state.
        state = load_tensor_file(args.resume, "cpu")
        if state["config"]["model"] != config["model"] or state["config"]["audio"] != config["audio"]:
            raise ValueError("Resume model/audio config mismatch")
        model.load_state_dict(state["model"])
        if len(state["optimizer"]["param_groups"]) != len(optimizer.param_groups):
            raise ValueError("Legacy optimizer checkpoint predates stability fixes. Start a fresh run; do not resume the unstable experiment")
        optimizer.load_state_dict(state["optimizer"])
        # Adam moments survive resume; explicit current settings own LR scales.
        for group, scale in zip(optimizer.param_groups, (settings.get("encoder_lr_scale", 1.),
                                                        settings.get("codebook_lr_scale", 1.), 1., 1.)):
            group["lr_scale"] = scale
        scaler.load_state_dict(state["scaler"])
        if bank and state.get("discriminator") is not None:
            bank.load_state_dict(state["discriminator"])
            d_optimizer.load_state_dict(state["d_optimizer"])
            d_scaler.load_state_dict(state["d_scaler"])
        completed, seen_examples = state["step"], state["seen_examples"]
        random.setstate(state["rng_python"])
        np.random.set_state(state["rng_numpy"])
        torch.set_rng_state(state["rng_torch"].cpu())
        if device.type == "cuda" and state.get("rng_cuda") is not None:
            torch.cuda.set_rng_state_all([value.cpu() for value in state["rng_cuda"]])
        data_evidence["resume_checkpoint"] = str(Path(args.resume).resolve())
        data_evidence["parent_data_evidence"] = state.get("data_evidence")
        save_json(output / "data_evidence.json", data_evidence)
        del state
    initial_step = completed
    # Resume optimizer moments, but respect the current explicitly selected
    # learning-rate schedule from the FIRST fine-tuning update as well.
    initial_lr = settings["learning_rate"] * settings["lr_decay"] ** (seen_examples // len(dataset.manifest["items"]))
    for opt in (optimizer, d_optimizer):
        if opt:
            for index, group in enumerate(opt.param_groups):
                ramp = encoder_ramp_multiplier(settings, completed) if opt is optimizer and index == 0 else 1.
                group["lr"] = initial_lr * group.get("lr_scale", 1.0) * ramp
    if hasattr(model.content.quantizer, "initialized") and not bool(model.content.quantizer.initialized):
        # Use whole utterances, not only the first 0.64 s crop. This is training
        # data only; no test features are used to initialize the codebook.
        with torch.no_grad():
            encoded_samples = []
            for index in range(min(len(dataset.manifest["items"]), settings.get("vq_init_items", 8))):
                example = dataset.load(index)["mel"][:, :3000].unsqueeze(0).to(device)
                encoded_samples.append(model.content.encode(example))
            model.content.quantizer.initialize_from_data(torch.cat(encoded_samples, dim=-1))
    accum = settings["grad_accumulation"]
    metrics = []
    overflow_events = []
    retry_seconds = 0.0
    consecutive_overflows = 0
    consecutive_collapsed = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    _synchronize(device)
    run_started = time.perf_counter()

    def save_checkpoint():
        torch.save({"schema": 2, "numerics": "exact-fp32-st-v2", "model": model.state_dict(), "config": config,
                    "data_evidence": data_evidence,
                    "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                    "discriminator": bank.state_dict() if bank else None,
                    "d_optimizer": d_optimizer.state_dict() if bank else None,
                    "d_scaler": d_scaler.state_dict() if bank else None,
                    "step": completed, "seen_examples": seen_examples,
                    "rng_python": random.getstate(), "rng_numpy": np.random.get_state(),
                    "rng_torch": torch.get_rng_state(),
                    "rng_cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                    "training_manifest": str(Path(args.manifest).resolve()), "mode": args.mode},
                   output / "checkpoint.pending.pt")
        replace_with_retry(output / "checkpoint.pending.pt", output / "checkpoint.pt")
        atomic_save_json(output / "checkpoint_status.json", {"step": completed,
                         "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, critical=False)

    with (output / "metrics.jsonl").open("w", encoding="utf-8") as log:
        while completed - initial_step < args.steps:
            local_step = completed - initial_step
            _synchronize(device)
            started = time.perf_counter()
            encoder_learning_rate = optimizer.param_groups[0]["lr"]
            optimizer.zero_grad(set_to_none=True)
            freeze_content = settings.get("freeze_content", False)
            model.content.net.requires_grad_(not freeze_content and completed >= settings.get("encoder_warmup_steps", 0))
            quantizer = model.content.quantizer
            quantizer.requires_grad_(not freeze_content and quantizer.ema_decay is None)
            quantizer.begin_update(enabled=not freeze_content)
            if d_optimizer:
                d_optimizer.zero_grad(set_to_none=True)
            aggregates = {"loss": 0.0, "mel_l1": 0.0, "vq": 0.0, "d": 0.0,
                          "adversarial": 0.0, "feature_matching": 0.0, "perplexity": 0.0,
                          "active_codes": 0.0, "encoder_rms": 0.0, "code_rms": 0.0,
                          "stft": 0.0, "stft_sc": 0.0, "stft_log": 0.0, "grid_excess": 0.0}
            for _ in range(accum):
                real, mel, rhythm, speaker = dataset.batch(settings["batch_size"], device)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                    fake, vq_loss, stats = model(mel, rhythm, speaker)
                if fake.shape != real.shape:
                    raise RuntimeError(f"Wave alignment error: {fake.shape} != {real.shape}")
                discriminator_loss = fake.new_zeros((), dtype=torch.float32)
                adversarial = discriminator_loss
                matching = discriminator_loss
                if bank:
                    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                        discriminator_loss = d_loss(bank(real), bank(fake.detach()))
                    if not torch.isfinite(discriminator_loss):
                        raise RuntimeError("Non-finite discriminator loss")
                    d_scaler.scale(discriminator_loss / accum).backward()
                    bank.requires_grad_(False)
                    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                        with torch.no_grad():
                            real_results = bank(real)
                        fake_results = bank(fake)
                        adversarial, matching = g_losses(real_results, fake_results)
                predicted_mel, _ = mel_fn(fake)
                mel_loss = F.l1_loss(predicted_mel, mel.float())
                stft_loss = fake.new_zeros((), dtype=torch.float32)
                stft_stats = {"stft_sc": stft_loss, "stft_log": stft_loss}
                if stft_fn is not None:
                    stft_loss, stft_stats = stft_fn(fake, real)
                grid_loss = grid_fn(fake, real) if grid_fn else fake.new_zeros((), dtype=torch.float32)
                loss = settings["mel_weight"] * mel_loss + settings.get("vq_weight", 1.0) * vq_loss
                loss = loss + settings.get("stft_weight", 0) * stft_loss
                loss = loss + grid_weight * grid_loss
                loss = loss + adversarial + settings["feature_matching_weight"] * matching
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite generator loss; no successful training claim can be made")
                scaler.scale(loss / accum).backward()
                if bank:
                    bank.requires_grad_(True)
                values = dict(loss=loss, mel_l1=mel_loss, vq=vq_loss, d=discriminator_loss,
                              adversarial=adversarial, feature_matching=matching,
                              stft=stft_loss, grid_excess=grid_loss, **stft_stats,
                              **{key: stats[key] for key in ("perplexity", "active_codes", "encoder_rms", "code_rms")})
                for key, value in values.items():
                    aggregates[key] += float(value.detach()) / accum
            failure = stability_failure(aggregates, settings)
            # Numerical bounds alone do not catch a finite one-code encoder.
            # Optional, conservative persistence guard for new audited runs;
            # isolated quiet crops do not stop an experiment.
            minimum_codes = settings.get("min_active_codes", 0)
            minimum_perplexity = settings.get("min_perplexity", 0)
            if (minimum_codes or minimum_perplexity) and completed >= settings.get("encoder_warmup_steps", 0):
                low_usage = aggregates["active_codes"] < minimum_codes or aggregates["perplexity"] < minimum_perplexity
                consecutive_collapsed = consecutive_collapsed + 1 if low_usage else 0
                if consecutive_collapsed >= settings.get("collapse_patience", 20):
                    failure = failure or (f"codebook active_codes<{minimum_codes} or perplexity<{minimum_perplexity} "
                                          f"for {consecutive_collapsed} consecutive updates")
            if failure:
                quantizer.discard_update()
                save_json(output / "stability_failure.json", {
                    "next_step": completed + 1, "reason": failure, "metrics": aggregates,
                    "claim": "Stopped before optimizer update. This run is not a successful reconstruction.",
                })
                save_checkpoint()
                raise RuntimeError(f"Unstable training: {failure}. Inspect stability_failure.json; do not train longer blindly")
            scaler.unscale_(optimizer)
            if settings.get("clip_per_group", False):
                norms = [torch.nn.utils.clip_grad_norm_(group["params"], settings.get("max_grad_norm", 10.0)).to(device)
                         for group in optimizer.param_groups]
                norm = torch.stack(norms).square().sum().sqrt()
            else:
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), settings.get("max_grad_norm", 1000.0))
            d_norm = torch.zeros((), device=device)
            if d_optimizer:
                d_scaler.unscale_(d_optimizer)
                d_norm = torch.nn.utils.clip_grad_norm_(bank.parameters(), settings.get("max_grad_norm", 1000.0))
            bad_generator = not bool(torch.isfinite(norm))
            bad_discriminator = not bool(torch.isfinite(d_norm))
            if bad_generator or bad_discriminator:
                quantizer.discard_update()
                if not amp:
                    raise RuntimeError("Non-finite gradients in float32 training")
                # Neither optimizer updates when either branch overflows. Reset the
                # GradScaler per-optimizer state, reduce only the failing scale, and
                # retry. A failed attempt never increments step or seen_examples.
                scaler.update(new_scale=scaler.get_scale() / 2 if bad_generator else scaler.get_scale())
                if d_optimizer:
                    d_scaler.update(new_scale=d_scaler.get_scale() / 2 if bad_discriminator else d_scaler.get_scale())
                _synchronize(device)
                elapsed = time.perf_counter() - started
                retry_seconds += elapsed
                event = {"next_step": completed + 1, "generator_overflow": bad_generator,
                         "discriminator_overflow": bad_discriminator, "seconds": elapsed,
                         "new_generator_scale": scaler.get_scale(),
                         "new_discriminator_scale": d_scaler.get_scale() if bank else None}
                overflow_events.append(event)
                consecutive_overflows += 1
                save_json(output / "overflow_events.json", {"events": overflow_events})
                print(f"AMP overflow: retrying step {completed + 1}, scale={scaler.get_scale():g}", flush=True)
                if consecutive_overflows > 16:
                    raise RuntimeError("Excessive AMP overflow; inspect model or disable AMP explicitly")
                continue
            scaler.step(optimizer)
            scaler.update()
            if d_optimizer:
                d_scaler.step(d_optimizer)
                d_scaler.update()
            quantizer.commit_update()
            seen_examples += settings["batch_size"] * accum
            completed += 1
            epochs = seen_examples // len(dataset.manifest["items"])
            learning_rate = settings["learning_rate"] * settings["lr_decay"] ** epochs
            for opt in (optimizer, d_optimizer):
                if opt:
                    for index, group in enumerate(opt.param_groups):
                        ramp = encoder_ramp_multiplier(settings, completed) if opt is optimizer and index == 0 else 1.
                        group["lr"] = learning_rate * group.get("lr_scale", 1.0) * ramp
            _synchronize(device)
            row = {"step": completed, **aggregates, "seconds": time.perf_counter() - started + retry_seconds,
                   "learning_rate": learning_rate, "encoder_learning_rate": encoder_learning_rate,
                   "gradient_norm": float(norm),
                   "warmup": local_step < args.warmup}
            metrics.append(row)
            retry_seconds = 0.0
            consecutive_overflows = 0
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            progress = {"phase": "training", "mode": args.mode, "initial_step": initial_step,
                        "step": completed, "steps_this_run": args.steps, "target_step": initial_step + args.steps,
                        "elapsed_seconds": time.perf_counter() - run_started, "metrics": row,
                        "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            atomic_save_json(output / "progress.json", progress, critical=False)
            print(f"step={completed} mel={row['mel_l1']:.4f} vq={row['vq']:.4f} "
                  f"codes={row['active_codes']:g} rms={row['encoder_rms']:.3f} "
                  f"STFT={row['stft']:.3f} D={row['d']:.3f} time={row['seconds']:.3f}s", flush=True)
            if completed % settings["save_every"] == 0:
                save_checkpoint()
    training_seconds = time.perf_counter() - run_started
    save_checkpoint()
    # Export a fixed training example for listening. This is not held-out evaluation.
    sample = dataset.load(0)
    frames = min(sample["mel"].size(-1), settings["segment_samples"] // config["audio"]["hop_length"])
    frames -= frames % 2
    model.eval()
    codebook_evaluation = None
    if model.content.quantizer.ema_decay is not None:
        # Fixed training-only probe with centroids frozen, never refresh codes
        # during validation. This is a diversity check, not an ASR quality test.
        with torch.inference_mode():
            counts = torch.zeros(config["model"]["num_codes"], device=device)
            perplexities = []
            for index in range(min(8, len(dataset.manifest["items"]))):
                probe = dataset.load(index)["mel"][:, :3000].unsqueeze(0).to(device)
                _, _, probe_stats = model.content(probe)
                counts += torch.bincount(probe_stats["indices"].flatten(), minlength=len(counts))
                perplexities.append(float(probe_stats["perplexity"]))
            probabilities = counts / counts.sum()
            codebook_evaluation = {"split": "train", "utterances": len(perplexities),
                "centroids_frozen": True, "resets": 0,
                "mean_utterance_perplexity": float(np.mean(perplexities)),
                "global_perplexity": float(torch.exp(-(probabilities * torch.log(probabilities + 1e-10)).sum())),
                "global_active_codes": int((counts > 0).sum()),
                "ema_updates": int(model.content.quantizer.ema_updates)}
    with torch.inference_mode():
        reconstructed, _, _ = model(sample["mel"][:, :frames].unsqueeze(0).to(device),
                                     sample["prosody"][:, :frames].unsqueeze(0).to(device),
                                     sample["speaker"].unsqueeze(0).to(device))
        target = sample["wave"][:reconstructed.size(-1)]
        reference_mel = sample["mel"][:, :frames].unsqueeze(0).to(device)
        reconstruction_mel, _ = mel_fn(reconstructed)
        fixed_mel_l1 = float(F.l1_loss(reconstruction_mel, reference_mel))
    sf.write(output / "input.wav", target.numpy(), config["audio"]["sample_rate"], subtype="PCM_16")
    sf.write(output / "reconstruction.wav", reconstructed[0].cpu().numpy(),
             config["audio"]["sample_rate"], subtype="PCM_16")
    _plot_training(metrics, output / "training.png")
    steady = [row["seconds"] for row in metrics if not row["warmup"]]
    result = {"mode": args.mode, "config_name": config["name"], "device": str(device),
              "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
              "torch": torch.__version__, "steps_this_run": args.steps, "initial_step": initial_step,
              "final_step": completed, "training_performed": True, "training_seconds": training_seconds,
              "amp_overflow_retries": len(overflow_events),
              "amortized_seconds_per_update": training_seconds / args.steps,
              "mean_update_seconds_excluding_warmup": float(np.mean(steady)),
              "median_update_seconds_excluding_warmup": float(np.median(steady)),
              "effective_batch_size": settings["batch_size"] * accum,
              "segment_seconds": settings["segment_samples"] / config["audio"]["sample_rate"],
              "peak_allocated_MiB": torch.cuda.max_memory_allocated(device) / 2 ** 20 if device.type == "cuda" else None,
              "peak_reserved_MiB": torch.cuda.max_memory_reserved(device) / 2 ** 20 if device.type == "cuda" else None,
              "generator_parameters": sum(p.numel() for p in model.parameters()),
              "discriminator_parameters": sum(p.numel() for p in bank.parameters()) if bank else 0,
              "initial_mel_l1": metrics[0]["mel_l1"], "last_mel_l1": metrics[-1]["mel_l1"],
              "fixed_training_crop_mel_l1": fixed_mel_l1,
              "numerics": "exact-fp32-st-v2", "last_vq_loss": metrics[-1]["vq"],
              "last_active_codes": metrics[-1]["active_codes"],
              "last_encoder_rms": metrics[-1]["encoder_rms"],
              "last_stft_loss": metrics[-1]["stft"], "content_frozen": settings.get("freeze_content", False),
              "checkpoint": str(output / "checkpoint.pt"), "config_snapshot": config,
              "data_evidence": data_evidence,
              "claim": "engineering reconstruction/throughput check only; EER/WER/UAR not measured"}
    result["codebook_evaluation"] = codebook_evaluation
    save_json(output / "summary.json", result)
    return result


def _plot_training(metrics, output: Path):
    # File rendering must not depend on a desktop Tk installation or on an
    # unrelated caller's pyplot backend selection.
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = Figure(figsize=(16, 3.5), constrained_layout=True)
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 4)
    steps = [row["step"] for row in metrics]
    axes[0].plot(steps, [row["mel_l1"] for row in metrics], label="Mel L1")
    axes[0].set(xlabel="Optimizer update", ylabel="Training loss")
    axes[0].legend()
    axes[1].plot(steps, [row["vq"] for row in metrics])
    axes[1].set(xlabel="Optimizer update", ylabel="VQ loss", yscale="symlog")
    axes[2].plot(steps, [row["perplexity"] for row in metrics], label="Perplexity")
    axes[2].plot(steps, [row["active_codes"] for row in metrics], label="Active codes / crop")
    axes[2].set(xlabel="Optimizer update", ylabel="Code usage")
    axes[2].legend()
    axes[3].plot(steps, [row["seconds"] for row in metrics])
    axes[3].set(xlabel="Optimizer update", ylabel="Seconds / update")
    fig.savefig(output, dpi=130)
    fig.clear()


def _inference_checkpoint_parts(state: dict):
    config = state.get("config")
    if config is None and isinstance(state.get("protocol"), dict):
        config = state["protocol"].get("config")
    weights = state.get("model")
    step = state.get("step")
    if not isinstance(config, dict) or not isinstance(weights, dict) or step is None:
        raise ValueError("Checkpoint must contain config, model weights and step (directly or in protocol.config)")
    return config, weights, step


def _inference_model(config: dict, weights: dict, device: torch.device):
    model = Anonymizer(config)
    if "excitation_projection.weight" in weights:
        if config.get("phase_alignment_diagnostic") == {"aligned": True}:
            from .aligned_excitation import AlignedExcitedAnonymizer
            model = AlignedExcitedAnonymizer(model, config["audio"]["hop_length"])
        else:
            from .harmonic_excitation import PitchExcitedAnonymizer
            model = PitchExcitedAnonymizer(model, config["audio"]["hop_length"])
    return model.to(device).eval()


def infer(args, device: torch.device) -> dict:
    from .features import process_audio
    from .speaker import SpeakerExtractor
    info = sf.info(args.input)
    if info.frames < 1 or info.duration > args.max_seconds:
        raise ValueError(f"Audio must be nonempty and at most {args.max_seconds}s")
    if Path(args.output).resolve() == Path(args.input).resolve():
        raise ValueError("Output must differ from input")
    # Full training checkpoints may contain multi-gigabyte optimizer, RNG and
    # sampler state. Keep that payload on CPU and move only model weights to
    # the inference device. The audited cloud-to-local continuation format
    # stores its config under protocol.config rather than at the top level.
    state = load_tensor_file(args.checkpoint, "cpu")
    config, weights, step = _inference_checkpoint_parts(state)
    padded_context = bool(state.get("protocol")) or state.get("inference_protocol") == "context32_v1"
    extractor = SpeakerExtractor(torch.device("cpu") if getattr(args, "compare_audio", False) else device)
    data = process_audio(Path(args.input), config["audio"], extractor, args.source_speaker)
    duration = data["metadata"]["duration_seconds"]
    if duration > args.max_seconds:
        raise ValueError(f"Clip is {duration:.1f}s; use a shorter clip or explicitly increase --max-seconds")
    speaker, target_mean = data["speaker"], None
    selection = {"strategy": "original_speaker_reconstruction"}
    if args.pool:
        speaker, target_mean, selection = select_pseudo(
            speaker, load_tensor_file(args.pool), args.seed, args.debug_pool, args.source_speaker,
        )
    elif args.f0_strategy == "target_mean":
        raise ValueError("target_mean requires --pool")
    factor = float(np.random.default_rng(args.seed).uniform(0.8, 1.2)) if args.f0_strategy == "random" else 1.0
    f0 = transform_f0(data["f0"], args.f0_strategy, factor, target_mean)
    bounded_frames = 0
    if config.get("phase_alignment_diagnostic", {}).get("aligned"):
        from .audio import bound_excitation_pitch
        f0, bounded_frames = bound_excitation_pitch(f0)
    rhythm = make_prosody(f0, data["energy"])
    from .vocoder_adaptation import configure_decoder_precision
    configure_decoder_precision()
    model = _inference_model(config, weights, device)
    model.load_state_dict(weights, strict=True)
    del state, weights
    mel = data["mel"]
    frames = mel.size(-1)
    if frames % 2:
        # Pad feature sequence for the 50 Hz encoder; crop waveform back afterwards.
        mel = F.pad(mel, (0, 1), mode="replicate")
        rhythm = F.pad(rhythm, (0, 1), mode="replicate")
    _synchronize(device)
    started = time.perf_counter()
    with torch.inference_mode():
        if padded_context:
            from .coverage_inference import reconstruct_utterance
            conditions = {"mel": data["mel"], "prosody": make_prosody(f0, data["energy"]), "speaker": speaker}
            wave, stats = reconstruct_utterance(model, conditions, device,
                                                config["audio"]["hop_length"], return_stats=True)
            wave = wave.unsqueeze(0)
        else:
            wave, _, stats = model(mel.unsqueeze(0).to(device), rhythm.unsqueeze(0).to(device),
                                   speaker.unsqueeze(0).to(device))
    _synchronize(device)
    seconds = time.perf_counter() - started
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.resolve() == Path(args.input).resolve():
        raise ValueError("Output must differ from input")
    wave = wave[0, :frames * config["audio"]["hop_length"]].cpu().numpy()
    sf.write(output, wave, config["audio"]["sample_rate"], subtype="PCM_16")
    result = {"path": str(output.resolve()), "checkpoint_step": step,
              "config_name": config["name"], "speaker_selection": selection,
              "f0_strategy": args.f0_strategy, "f0_factor": factor, "target_f0_mean": target_mean,
              "forward_seconds": seconds, "real_time_factor": seconds / duration,
              "active_codes": int(stats["active_codes"]), "seed": args.seed,
              "inference_protocol": "context32_v1" if padded_context else "legacy_replicate_tail_v1",
              "privacy_evaluated": False, "emotion_evaluated": False,
              "input_samples": len(data["wave"]), "output_samples": len(wave),
              "dropped_tail_samples": len(data["wave"]) - len(wave)}
    result["bounded_frames"] = bounded_frames
    if getattr(args, "compare_audio", False):
        from .features import compare_audio
        result["comparison"] = compare_audio(data, output, extractor)
    save_json(output.with_suffix(".json"), result)
    return result
