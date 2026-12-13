import torch

from vqanon.training import _inference_checkpoint_parts


def test_inference_checkpoint_parts_accepts_standard_training_format():
    config = {"audio": {"sample_rate": 16000}}
    weights = {"layer.weight": object()}
    state = {"config": config, "model": weights, "step": 12, "optimizer": {"state": {}}}

    actual_config, actual_weights, step = _inference_checkpoint_parts(state)

    assert actual_config is config
    assert actual_weights is weights
    assert step == 12


def test_inference_checkpoint_parts_accepts_audited_portable_format():
    config = {"audio": {"sample_rate": 16000}}
    weights = {"layer.weight": object()}
    state = {"protocol": {"config": config}, "model": weights, "step": 127384}

    actual_config, actual_weights, step = _inference_checkpoint_parts(state)

    assert actual_config is config
    assert actual_weights is weights
    assert step == 127384


def test_inference_checkpoint_parts_rejects_incomplete_checkpoint():
    try:
        _inference_checkpoint_parts({"model": {}, "step": 1})
    except ValueError as error:
        assert "config, model weights and step" in str(error)
    else:
        raise AssertionError("incomplete inference checkpoint was accepted")


def test_inference_model_selects_aligned_excitation_architecture():
    from vqanon.aligned_excitation import AlignedExcitedAnonymizer
    from vqanon.training import _inference_model

    config = {
        "audio": {"hop_length": 160, "n_mels": 80},
        "model": {"encoder_channels": 16, "code_dim": 8, "num_codes": 16,
                  "commitment_beta": 0.25,
                  "prosody_hidden": 4, "speaker_dim": 192, "decoder_channels": 16,
                  "upsample_rates": [10, 4, 4], "upsample_kernels": [20, 8, 8],
                  "resblock_kernels": [3, 7, 11], "resblock_dilations": [1, 3, 5],
                  "encoder_layout": "paper_figure1_v2"},
        "phase_alignment_diagnostic": {"aligned": True},
    }
    # The project architecture is exercised by loading its own initialized state.
    from vqanon.model import Anonymizer
    base = Anonymizer(config)
    wrapped = AlignedExcitedAnonymizer(base, 160)
    model = _inference_model(config, wrapped.state_dict(), torch.device("cpu"))

    assert isinstance(model, AlignedExcitedAnonymizer)
    assert set(model.state_dict()) == set(wrapped.state_dict())
