import pytest
import torch
import hashlib
from types import SimpleNamespace

from vqanon.audio import MelTransform, make_prosody, transform_f0
from vqanon.common import ROOT, load_tensor_file, read_config, save_json, seed_everything
from vqanon.model import Anonymizer, ContentEncoder, DiscriminatorBank, VectorQuantizer
from vqanon.speaker import BACKBONE, select_pseudo
from vqanon.model_download import valid_file
from vqanon.training import stability_failure, train
from vqanon.losses import MultiResolutionSTFTLoss
from vqanon.diagnostics import grid_tone_statistics


@pytest.fixture
def config():
    torch.set_num_threads(2)
    return read_config(ROOT / "configs/debug.yaml")


def test_quantizer_nearest_code_and_straight_through_gradients():
    quantizer = VectorQuantizer(3, 2, 0.25)
    with torch.no_grad():
        quantizer.embedding.weight.copy_(torch.tensor([[0., 0.], [2., 2.], [-2., -2.]]))
    encoded = torch.tensor([[[1.9, -1.9], [2.1, -2.1]]], requires_grad=True)
    quantized, loss, stats = quantizer(encoded)
    assert stats["indices"].tolist() == [[1, 2]]
    (quantized.square().mean() + loss).backward()
    assert encoded.grad is not None and torch.isfinite(encoded.grad).all()
    assert quantizer.embedding.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_quantizer_large_inputs_preserve_exact_codes_and_identity_gradient(dtype):
    quantizer = VectorQuantizer(3, 2, 0.25)
    with torch.no_grad():
        quantizer.embedding.weight.copy_(torch.tensor([[.0123, .0456], [-.05, -.02], [0., 0.]]))
    encoded = torch.tensor([[[3000., -3000.], [2000., -2000.]]], dtype=dtype, requires_grad=True)
    quantized, loss, stats = quantizer(encoded)
    expected = quantizer.embedding(stats["indices"]).transpose(1, 2)
    assert quantized.dtype == torch.float32
    assert torch.equal(quantized, expected)
    quantized.sum().backward()
    assert torch.equal(encoded.grad, torch.ones_like(encoded))
    assert quantizer.embedding.weight.grad is None  # decoder gradient is encoder-only
    loss.backward()
    assert quantizer.embedding.weight.grad is not None
    assert torch.isfinite(quantizer.embedding.weight.grad).all()


def test_stability_guard_catches_runaway_and_nonfinite_values():
    assert stability_failure({"vq": .2, "encoder_rms": .4}, {}) is None
    assert "vq" in stability_failure({"vq": 532006., "encoder_rms": 639.}, {})
    assert "encoder_rms" in stability_failure({"vq": .2, "encoder_rms": float("nan")}, {})


def test_data_initialized_quantizer_roundtrip_and_eval_guard():
    quantizer = VectorQuantizer(8, 2, .25, data_init=True)
    quantizer.eval()
    encoded = torch.randn(1, 2, 16)
    with pytest.raises(RuntimeError, match="uninitialized"):
        quantizer(encoded)
    quantizer.train()
    quantizer.initialize_from_data(encoded)
    first = quantizer.embedding.weight.detach().clone()
    quantizer.initialize_from_data(encoded * 100)
    assert torch.equal(quantizer.embedding.weight, first)
    restored = VectorQuantizer(8, 2, .25, data_init=True).eval()
    restored.load_state_dict(quantizer.state_dict())
    assert torch.equal(restored(encoded)[0], quantizer(encoded)[0])


def test_normalized_content_bounds_scale_and_preserves_backward(config):
    settings = dict(config["model"], vq_input_norm=True, vq_data_init=True)
    encoder = ContentEncoder(80, settings)
    mel = torch.randn(1, 80, 16) * 1000
    encoded = encoder.encode(mel)
    assert encoded.square().mean().sqrt().item() == pytest.approx(1., abs=1e-3)
    quantized, loss, stats = encoder(mel)
    (quantized.square().mean() + loss).backward()
    assert stats["active_codes"] > 1
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in encoder.parameters())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA regression test")
def test_amp_quantizer_forward_preserves_exact_code_values():
    quantizer = VectorQuantizer(3, 2, .25).cuda()
    with torch.no_grad():
        quantizer.embedding.weight.copy_(torch.tensor([[.0123, .0456], [-.05, -.02], [0., 0.]], device="cuda"))
    encoded = torch.tensor([[[3000., -3000.], [2000., -2000.]]], device="cuda", dtype=torch.float16, requires_grad=True)
    with torch.autocast("cuda", dtype=torch.float16):
        quantized, _, stats = quantizer(encoded)
    expected = quantizer.embedding(stats["indices"]).transpose(1, 2)
    assert torch.equal(quantized, expected)
    quantized.sum().backward()
    assert torch.equal(encoded.grad, torch.ones_like(encoded))


def test_stable_training_warmup_and_gan_resume(config, tmp_path):
    seed_everything(42)
    config["model"].update(vq_input_norm=True, vq_data_init=True)
    config["train"].update(segment_samples=2560, amp=False, encoder_warmup_steps=2,
                           clip_per_group=True, max_grad_norm=10., lr_decay=1., save_every=2,
                           encoder_lr_scale=.05, codebook_lr_scale=5., vq_weight=10.,
                           stft_weight=1., stft_resolutions=[[256, 64, 256], [512, 128, 512]])
    wave = torch.sin(torch.arange(5120) * .1) * .1
    mel, energy = MelTransform(config["audio"])(wave)
    features = tmp_path / "features.pt"
    torch.save({"wave": wave, "mel": mel,
                "prosody": make_prosody(torch.ones_like(energy) * 150, energy),
                "speaker": torch.randn(192)}, features)
    manifest = tmp_path / "manifest.json"
    save_json(manifest, {"audio_config": config["audio"], "items": [{"features": str(features)}]})
    args = SimpleNamespace(steps=3, warmup=1, output=str(tmp_path / "recon"),
                           manifest=str(manifest), resume=None, mode="reconstruction")
    result = train(args, config, torch.device("cpu"))
    assert result["final_step"] == 3
    args.output, args.resume, args.mode = str(tmp_path / "gan"), result["checkpoint"], "gan"
    resumed = train(args, config, torch.device("cpu"))
    checkpoint = load_tensor_file(resumed["checkpoint"])
    assert resumed["initial_step"] == 3 and resumed["final_step"] == 6
    assert len(checkpoint["optimizer"]["param_groups"]) == 4
    assert checkpoint["discriminator"] and checkpoint["d_optimizer"]["state"]
    assert bool(checkpoint["model"]["content.quantizer.initialized"])
    before = {key: value.clone() for key, value in checkpoint["model"].items() if key.startswith("content.")}
    config["train"].update(freeze_content=True, learning_rate=.00005)
    args.output, args.resume = str(tmp_path / "spectral"), resumed["checkpoint"]
    fine_tuned = train(args, config, torch.device("cpu"))
    after = load_tensor_file(fine_tuned["checkpoint"])
    assert all(torch.equal(value, after["model"][key]) for key, value in before.items())
    assert fine_tuned["last_stft_loss"] > 0
    assert after["optimizer"]["param_groups"][3]["lr"] == pytest.approx(.00005)


def test_multiresolution_loss_zero_for_identical_and_finite_on_silence():
    criterion = MultiResolutionSTFTLoss([[512, 128, 512], [1024, 256, 1024]])
    wave = torch.randn(2, 2560) * .01
    assert criterion(wave, wave)[0].item() == pytest.approx(0., abs=1e-7)
    silence = torch.zeros_like(wave)
    assert criterion(silence, silence)[0].item() == 0
    assert torch.isfinite(criterion(wave, silence)[0])


def test_multiresolution_loss_distinguishes_pitch_and_backpropagates():
    criterion = MultiResolutionSTFTLoss([[512, 128, 512], [2048, 256, 2048]])
    time = torch.arange(10240).float() / 16000
    target = (.1 * torch.sin(2 * torch.pi * 80 * time)).unsqueeze(0).requires_grad_()
    wrong_pitch = (.1 * torch.sin(2 * torch.pi * 100 * time)).unsqueeze(0).requires_grad_()
    loss, _ = criterion(wrong_pitch, target)
    assert loss.item() > .1
    loss.backward()
    assert torch.isfinite(wrong_pitch.grad).all() and wrong_pitch.grad.abs().sum() > 0
    assert target.grad is None


def test_multiresolution_loss_rejects_bad_shapes_and_resolutions():
    with pytest.raises(ValueError, match="resolution"):
        MultiResolutionSTFTLoss([])
    with pytest.raises(ValueError, match="hop"):
        MultiResolutionSTFTLoss([[512, 1024, 512]])
    criterion = MultiResolutionSTFTLoss([[512, 128, 512]])
    with pytest.raises(ValueError, match="matching"):
        criterion(torch.zeros(1, 1024), torch.zeros(1, 512))


def test_spectral_control_changes_only_loss_weight_and_name():
    experimental = read_config(ROOT / "configs/paper_spectral.yaml")
    control = read_config(ROOT / "configs/paper_spectral_control.yaml")
    assert experimental.pop("name") != control.pop("name")
    assert experimental["train"].pop("stft_weight") > 0
    assert control["train"].pop("stft_weight") == 0
    assert experimental == control


def test_grid_diagnostic_detects_fixed_tone_without_confusing_dc():
    import numpy as np
    time = np.arange(16000) / 16000
    fixed = grid_tone_statistics(.1 * np.sin(2 * np.pi * 100 * time), 16000, 160)
    off_grid = grid_tone_statistics(.1 * np.sin(2 * np.pi * 123 * time) + .2, 16000, 160)
    assert fixed["phase_locked_grid_rms_fraction_dc_removed"] > .99
    assert fixed["grid_comb_power_fraction"] > .9
    assert off_grid["phase_locked_grid_rms_fraction_dc_removed"] < .05
    assert off_grid["grid_comb_power_fraction"] < .05


def test_grid_diagnostic_handles_silence_and_rejects_invalid_input():
    import numpy as np
    assert set(grid_tone_statistics(np.zeros(1600), 16000, 160).values()) == {0.}
    with pytest.raises(ValueError, match="finite"):
        grid_tone_statistics(np.ones(100) * np.nan, 16000, 160)


def test_f0_keeps_unvoiced_frames_and_hits_target_mean():
    pitch = torch.tensor([0., 100., 200., 0.])
    modified = transform_f0(pitch, "target_mean", target_mean=240.)
    assert modified[[0, 3]].tolist() == [0., 0.]
    assert modified[modified > 0].mean() == pytest.approx(240.)
    rhythm = make_prosody(pitch, torch.tensor([0., 1., 2., 1.]))
    assert torch.isfinite(rhythm).all()
    assert rhythm[0, 0] == 0
    assert rhythm[1].mean() == pytest.approx(1.)


def test_mel_and_generator_have_matching_time_grids(config):
    samples = 2560
    mel, energy = MelTransform(config["audio"])(torch.randn(1, samples) * 0.01)
    assert mel.shape == (1, 80, 16)
    model = Anonymizer(config)
    wave, loss, _ = model(mel, make_prosody(torch.ones_like(energy) * 150, energy), torch.randn(1, 192))
    assert wave.shape == (1, samples)
    assert torch.isfinite(wave).all() and torch.isfinite(loss)


def test_all_discriminator_branches_backward(config):
    wave = torch.randn(1, 2560, requires_grad=True)
    results = DiscriminatorBank(config)(wave)
    assert len(results) == 6
    sum(score.square().mean() for score, _ in results).backward()
    assert wave.grad is not None and torch.isfinite(wave.grad).all()


def test_training_curve_does_not_use_gui_pyplot_manager(tmp_path, monkeypatch):
    import matplotlib.pyplot as plt
    from vqanon.training import _plot_training
    def fail_gui(*args, **kwargs):
        raise AssertionError("Training file export must not open a GUI manager")
    monkeypatch.setattr(plt, "subplots", fail_gui)
    output = tmp_path / "training.png"
    _plot_training([{"step": 1, "mel_l1": 1., "vq": .1, "perplexity": 8., "active_codes": 8., "seconds": .1}], output)
    assert output.read_bytes().startswith(b"\x89PNG")


def test_pseudo_speaker_selection_excludes_source_and_is_seeded():
    pool = {"backbone": BACKBONE, "speaker_ids": [str(i) for i in range(202)],
            "embeddings": torch.arange(202).float().unsqueeze(1).repeat(1, 192),
            "f0_means": torch.ones(202) * 160}
    first, target, meta = select_pseudo(torch.zeros(192), pool, 42, exclude_speaker="201")
    second, _, _ = select_pseudo(torch.zeros(192), pool, 42, exclude_speaker="201")
    assert torch.equal(first, second)
    assert target == 160 and len(meta["selected_ids"]) == 100
    assert "201" not in meta["selected_ids"]
    assert "0" not in meta["selected_ids"]  # the nearest remaining speaker is outside the farthest 200
    pool["speaker_ids"] = pool["speaker_ids"][:3]
    pool["embeddings"] = pool["embeddings"][:3]
    with pytest.raises(ValueError, match=">=200"):
        select_pseudo(torch.zeros(192), pool, 42)


def test_silence_mel_and_prosody_are_finite(config):
    mel, energy = MelTransform(config["audio"])(torch.zeros(1, 2560))
    rhythm = make_prosody(torch.zeros_like(energy), energy)
    assert torch.isfinite(mel).all() and torch.isfinite(rhythm).all()


def test_model_download_rejects_corrupted_files(tmp_path):
    path = tmp_path / "model.bin"
    contents = b"verified model content"
    path.write_bytes(contents)
    sha256 = hashlib.sha256(contents).hexdigest()
    gitsha1 = hashlib.sha1(f"blob {len(contents)}\0".encode() + contents).hexdigest()
    assert valid_file(path, len(contents), "sha256", sha256)
    assert valid_file(path, len(contents), "gitsha1", gitsha1)
    path.write_bytes(b"x" * len(contents))
    assert not valid_file(path, len(contents), "sha256", sha256)
    assert not valid_file(path, len(contents), "gitsha1", gitsha1)
