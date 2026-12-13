"""Context-preserving batches from full-utterance frozen auxiliary codes."""
from __future__ import annotations

import torch


def contextual_crop(example, start, frames=80, context=6):
    """Native grid inputs with the head's complete temporal receptive field.

    Cached code/prosody timestamps were calculated on the whole utterance.
    Avoid original-utterance boundaries here; inference evaluates full utterances.
    """
    length = example['target'].size(-1)
    if start < context or start + frames + context > length or context < 0 or frames < 1:
        raise ValueError('Crop must include both context margins')
    return (example['codes'][:, start - context:start + frames + context],
        example['prosody'][:, start - context:start + frames + context], example['speaker'],
        example['target'][:, start:start + frames])


def cached_head_update(head, optimizer, codes, prosody, speaker, target, mean, std, context=6):
    from .content_probe import spectral_losses
    optimizer.zero_grad(set_to_none=True)
    predicted = head(codes, prosody, speaker)
    predicted = predicted[..., context:predicted.size(-1) - context] if context else predicted
    if predicted.shape != target.shape:
        raise ValueError('Context margins must align with the target')
    loss, parts = spectral_losses(predicted, target, mean, std, dynamics=True)
    if not torch.isfinite(loss):
        raise RuntimeError('Nonfinite cached head objective')
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(head.parameters(), 10., error_if_nonfinite=True)
    optimizer.step()
    return {**{key: float(value.detach()) for key, value in parts.items()}, 'gradient_norm': float(norm)}
