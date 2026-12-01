"""Client-side custom losses for Tinker's `forward_backward_custom` (sequence-level GSPO)."""

from collections.abc import Callable, Sequence
from typing import Any

import tinker
import torch


def make_gspo_custom_loss(
    *,
    clip_low: float = 3e-4,
    clip_high: float = 4e-4,
) -> Callable[[Sequence[tinker.Datum], Sequence[torch.Tensor]], tuple[torch.Tensor, dict[str, float]]]:
    """Return a Tinker `forward_backward_custom` loss implementing sequence-level GSPO.

    For each datum with completion mask `m_t in {0, 1}`, sampling logprobs `samp_lp`,
    training logprobs `train_lp`, and completion advantage `A`:
        delta = sum(m_t * (train_lp_t - samp_lp_t)) / sum(m_t)
        s     = exp(delta)
        J     = min(s * A, clip(s, 1 - clip_low, 1 + clip_high) * A)
    Minimizes `-mean(J)` across sequences, yielding exact per-token gradients:
        d(loss)/d(train_lp_t) = 0             on prompt tokens (m_t == 0)
        d(loss)/d(train_lp_t) = -A * s / (N * L)  on unclipped completion tokens
    """
    if clip_low < 0.0 or clip_high < 0.0:
        raise ValueError("clip_low and clip_high must be non-negative")

    low_bound = 1.0 - clip_low
    high_bound = 1.0 + clip_high

    def gspo_loss(
        data: Sequence[tinker.Datum],
        logprobs_list: Sequence[torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        if len(data) != len(logprobs_list):
            raise ValueError("data and logprobs_list must have equal length")

        surrogates: list[torch.Tensor] = []
        seq_ratios: list[float] = []
        clipped_seqs = 0

        for datum, train_lp in zip(data, logprobs_list, strict=True):
            mask = datum.loss_fn_inputs["mask"].to_torch().to(dtype=train_lp.dtype, device=train_lp.device)
            samp_lp = datum.loss_fn_inputs["logprobs"].to_torch().to(dtype=train_lp.dtype, device=train_lp.device)
            advs = datum.loss_fn_inputs["advantages"].to_torch().to(dtype=train_lp.dtype, device=train_lp.device)

            token_count = mask.sum()
            if token_count.item() <= 0.0:
                continue

            seq_adv = (advs * mask).sum() / token_count
            mean_log_ratio = ((train_lp - samp_lp) * mask).sum() / token_count
            seq_ratio = torch.exp(torch.clamp(mean_log_ratio, max=80.0))

            unclipped = seq_ratio * seq_adv
            clipped = torch.clamp(seq_ratio, min=low_bound, max=high_bound) * seq_adv
            surrogate = torch.minimum(unclipped, clipped)
            surrogates.append(surrogate)

            r_val = float(seq_ratio.detach().item())
            a_val = float(seq_adv.detach().item())
            seq_ratios.append(r_val)
            if (a_val > 0.0 and r_val > high_bound) or (a_val < 0.0 and r_val < low_bound):
                clipped_seqs += 1

        if not surrogates:
            zero = sum((lp.sum() * 0.0 for lp in logprobs_list), torch.tensor(0.0))
            return zero, {"gspo/seq_ratio_mean": 1.0, "gspo/seq_ratio_max": 1.0, "gspo/seq_clip_frac": 0.0}

        loss = -torch.stack(surrogates).mean()
        metrics = {
            "gspo/seq_ratio_mean": sum(seq_ratios) / len(seq_ratios),
            "gspo/seq_ratio_max": max(seq_ratios),
            "gspo/seq_clip_frac": clipped_seqs / len(seq_ratios),
        }
        return loss, metrics

    return gspo_loss
