"""Label-preserving augmentations for EEG training windows."""

from __future__ import annotations

import torch

AUGMENTATION_MODES = ("none", "jitter", "time_mask", "channel_dropout", "combined")


def augment_eeg_batch(
    x: torch.Tensor,
    mask: torch.Tensor,
    mode: str,
    sigma: float = 0.05,
    mask_fraction: float = 0.1,
    channel_dropout: float = 0.1,
) -> torch.Tensor:
    """Augment only the training batch and only its unmasked EEG samples.

    ``x`` is shaped ``[batch, channels, seq_len]`` and ``mask`` is
    ``[batch, seq_len]``. Padded positions are never modified. All transforms
    preserve the subject-level label and temporal order.
    """
    if mode not in AUGMENTATION_MODES:
        raise ValueError(f"Unknown EEG augmentation mode: {mode}")
    if mode == "none":
        return x

    result = x
    valid = mask.bool()

    if mode in {"jitter", "combined"}:
        noise = torch.randn_like(result) * sigma
        result = result + noise * valid.unsqueeze(1)

    if mode in {"time_mask", "combined"}:
        batch_size, _, seq_len = result.shape
        lengths = valid.sum(dim=1).clamp(min=1).long()
        span = max(1, int(round(mask_fraction * seq_len)))
        starts = torch.randint(0, lengths.max().item(), (batch_size,), device=result.device)
        offsets = torch.arange(span, device=result.device)
        positions = torch.minimum(starts[:, None] + offsets[None, :], lengths[:, None] - 1)
        to_mask = torch.zeros(batch_size, seq_len, dtype=torch.bool, device=result.device)
        to_mask.scatter_(1, positions, True)
        result = result * ~to_mask.unsqueeze(1)

    if mode in {"channel_dropout", "combined"}:
        drop = torch.rand(result.shape[0], result.shape[1], device=result.device) < channel_dropout
        keep = ~drop.unsqueeze(-1)
        result = torch.where(valid.unsqueeze(1), result * keep, result)

    return result
