"""Client-side custom losses for Tinker's `forward_backward_custom` (GSPO and differentiable k3 KL)."""

from collections.abc import Callable, Sequence
import math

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


def attach_ref_logprobs(
    datums: Sequence[tinker.Datum],
    ref_logprobs: Sequence[Sequence[float]],
) -> list[tinker.Datum]:
    """Return shallow copies of datums with aligned `ref_logprobs` attached for client-side custom loss."""
    if len(datums) != len(ref_logprobs):
        raise ValueError("datums and ref_logprobs must have equal length")

    out: list[tinker.Datum] = []
    for datum, ref_lp in zip(datums, ref_logprobs, strict=True):
        seq_len = len(datum.loss_fn_inputs["mask"].tolist())
        if len(ref_lp) != seq_len:
            raise ValueError(f"ref_logprobs length {len(ref_lp)} != datum target length {seq_len}")
        inputs = dict(datum.loss_fn_inputs)
        inputs["ref_logprobs"] = tinker.TensorData(
            data=[float(x) for x in ref_lp],
            dtype="float32",
            shape=[seq_len],
        )
        out.append(tinker.Datum(model_input=datum.model_input, loss_fn_inputs=inputs))
    return out


def make_k3_kl_custom_loss(
    *,
    base_loss_fn: str = "ppo",
    clip_low: float = 0.2,
    clip_high: float = 0.2,
    kl_beta: float = 0.01,
    max_log_ratio: float = 20.0,
) -> Callable[[Sequence[tinker.Datum], Sequence[torch.Tensor]], tuple[torch.Tensor, dict[str, float]]]:
    """Return a Tinker `forward_backward_custom` loss adding differentiable Schulman k3 KL penalty.

    For each completion token (m_t == 1):
        k3_t = exp(clamp(ref_lp_t - train_lp_t, max=max_log_ratio)) - 1 - (ref_lp_t - train_lp_t)
        d(k3_t) / d(train_lp_t) = 1 - pi_ref(y_t) / pi_theta(y_t)
    Minimizes mean over completion tokens of `(-surrogate_t + kl_beta * k3_t)`.
    """
    if base_loss_fn not in {"ppo", "importance_sampling", "cispo"}:
        raise ValueError(f"Unsupported base_loss_fn for k3 KL custom loss: {base_loss_fn!r}")
    if kl_beta < 0.0:
        raise ValueError("kl_beta must be non-negative")
    if clip_low < 0.0 or clip_high < 0.0:
        raise ValueError("clip_low and clip_high must be non-negative")

    low_bound = 1.0 - clip_low
    high_bound = 1.0 + clip_high

    def k3_loss(
        data: Sequence[tinker.Datum],
        logprobs_list: Sequence[torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        if len(data) != len(logprobs_list):
            raise ValueError("data and logprobs_list must have equal length")

        rl_terms: list[torch.Tensor] = []
        kl_terms: list[torch.Tensor] = []
        total_comp_tokens = 0.0

        k3_sum = 0.0
        k3_max = 0.0
        max_kl_token_grad = 0.0
        kl_grad_sq_sum = 0.0
        rl_grad_sq_sum = 0.0

        for datum, train_lp in zip(data, logprobs_list, strict=True):
            mask = datum.loss_fn_inputs["mask"].to_torch().to(dtype=train_lp.dtype, device=train_lp.device)
            samp_lp = datum.loss_fn_inputs["logprobs"].to_torch().to(dtype=train_lp.dtype, device=train_lp.device)
            advs = datum.loss_fn_inputs["advantages"].to_torch().to(dtype=train_lp.dtype, device=train_lp.device)
            ref_lp = datum.loss_fn_inputs["ref_logprobs"].to_torch().to(dtype=train_lp.dtype, device=train_lp.device)

            comp_count = float(mask.sum().item())
            if comp_count <= 0.0:
                continue
            total_comp_tokens += comp_count

            log_ratio_is = torch.clamp(train_lp - samp_lp, max=max_log_ratio)
            ratio = torch.exp(log_ratio_is)
            if base_loss_fn == "ppo":
                unclipped = ratio * advs
                clipped = torch.clamp(ratio, min=low_bound, max=high_bound) * advs
                surr = torch.minimum(unclipped, clipped)
            elif base_loss_fn == "cispo":
                clipped_w = torch.clamp(ratio.detach(), min=low_bound, max=high_bound)
                surr = clipped_w * advs * train_lp
            else:
                surr = ratio * advs

            log_ratio_ref = torch.clamp(ref_lp - train_lp, max=max_log_ratio)
            ref_over_pol = torch.exp(log_ratio_ref)
            k3_tok = ref_over_pol - 1.0 - log_ratio_ref

            rl_terms.append((-surr * mask).sum())
            kl_terms.append((kl_beta * k3_tok * mask).sum())

            # Detached diagnostic telemetry for Sabotage 2 variance-blowup visibility.
            with torch.no_grad():
                m_bool = mask > 0.5
                k3_vals = k3_tok[m_bool]
                k3_sum += float(k3_vals.sum().item())
                k3_max = max(k3_max, float(k3_vals.max().item()))

                kl_tok_grad = kl_beta * (1.0 - ref_over_pol[m_bool])
                max_kl_token_grad = max(max_kl_token_grad, float(kl_tok_grad.abs().max().item()))
                kl_grad_sq_sum += float((kl_tok_grad * kl_tok_grad).sum().item())

                r_m = ratio[m_bool]
                a_m = advs[m_bool]
                if base_loss_fn == "ppo":
                    active = ~(((a_m > 0.0) & (r_m > high_bound)) | ((a_m < 0.0) & (r_m < low_bound)))
                    rl_tok_grad = torch.where(active, -a_m * r_m, torch.zeros_like(a_m))
                elif base_loss_fn == "cispo":
                    rl_tok_grad = -torch.clamp(r_m, min=low_bound, max=high_bound) * a_m
                else:
                    rl_tok_grad = -a_m * r_m
                rl_grad_sq_sum += float((rl_tok_grad * rl_tok_grad).sum().item())

        if total_comp_tokens <= 0.0:
            zero = sum((lp.sum() * 0.0 for lp in logprobs_list), torch.tensor(0.0))
            return zero, {
                "kl_k3_loss/mean": 0.0,
                "kl_k3_loss/max": 0.0,
                "kl_k3_loss/max_token_grad": 0.0,
                "kl_k3_loss/grad_norm_ratio": 0.0,
            }

        loss = (torch.stack(rl_terms).sum() + torch.stack(kl_terms).sum()) / total_comp_tokens
        kl_norm = math.sqrt(kl_grad_sq_sum)
        rl_norm = math.sqrt(rl_grad_sq_sum)
        metrics = {
            "kl_k3_loss/mean": k3_sum / total_comp_tokens,
            "kl_k3_loss/max": k3_max,
            "kl_k3_loss/max_token_grad": max_kl_token_grad,
            "kl_k3_loss/grad_norm_ratio": kl_norm / (rl_norm + 1e-12),
        }
        return loss, metrics

    return k3_loss
