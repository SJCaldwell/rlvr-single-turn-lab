"""KL divergence estimators (k1 and k3), reference scoring, and detached k1 penalty."""

import asyncio
from collections.abc import Sequence
from dataclasses import replace
from math import exp
from typing import Any

import tinker


def _quantile(sorted_values: Sequence[float], q: float) -> float:
    if not sorted_values:
        raise ValueError("sorted_values must be non-empty")
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = q * (len(sorted_values) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = pos - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def compute_kl_metrics(
    datums: Sequence[tinker.Datum],
    policy_logprobs: Sequence[Sequence[float]],
    ref_logprobs: Sequence[Sequence[float]],
) -> dict[str, float]:
    """Compute completion-only Schulman k1 (-log r) and k3 ((r - 1) - log r) metrics.

    Here `r = pi_ref / pi_theta`, so `log_r = ref_lp - policy_lp`.
    """
    if not (len(datums) == len(policy_logprobs) == len(ref_logprobs)):
        raise ValueError("datums, policy_logprobs, and ref_logprobs must have equal length")

    k1_vals: list[float] = []
    k3_vals: list[float] = []

    for datum, pol_lps, ref_lps in zip(datums, policy_logprobs, ref_logprobs, strict=True):
        mask = datum.loss_fn_inputs["mask"].tolist()
        if not (len(pol_lps) == len(ref_lps) == len(mask)):
            raise ValueError("Per-datum policy_logprobs, ref_logprobs, and mask lengths must match")

        for pol_lp, ref_lp, m in zip(pol_lps, ref_lps, mask, strict=True):
            if m <= 0.0:
                continue
            log_r = float(ref_lp) - float(pol_lp)
            k1 = -log_r
            k3 = (exp(min(log_r, 80.0)) - 1.0) - log_r
            k1_vals.append(k1)
            k3_vals.append(k3)

    if not k1_vals:
        raise ValueError("No unmasked completion tokens found across datums")

    k3_sorted = sorted(k3_vals)
    n = len(k1_vals)
    return {
        "kl/k1_mean": sum(k1_vals) / n,
        "kl/k3_mean": sum(k3_vals) / n,
        "kl/k3_p99": _quantile(k3_sorted, 0.99),
        "kl/k3_max": k3_sorted[-1],
    }


def apply_k1_kl_penalty(
    datums: Sequence[tinker.Datum],
    policy_logprobs: Sequence[Sequence[float]],
    ref_logprobs: Sequence[Sequence[float]],
    beta: float,
) -> list[tinker.Datum]:
    """Return new datums with detached per-token k1 KL penalty subtracted from advantages.

    Prompt tokens (mask == 0) remain strictly 0.0; completion tokens get:
        advantage_t <- advantage_t - beta * (policy_lp_t - ref_lp_t).
    """
    if beta < 0.0:
        raise ValueError("beta must be non-negative")
    if not (len(datums) == len(policy_logprobs) == len(ref_logprobs)):
        raise ValueError("datums, policy_logprobs, and ref_logprobs must have equal length")

    if beta == 0.0:
        return list(datums)

    penalized: list[tinker.Datum] = []
    for datum, pol_lps, ref_lps in zip(datums, policy_logprobs, ref_logprobs, strict=True):
        advs = datum.loss_fn_inputs["advantages"].tolist()
        mask = datum.loss_fn_inputs["mask"].tolist()
        if not (len(advs) == len(pol_lps) == len(ref_lps) == len(mask)):
            raise ValueError("Per-datum tensor lengths must match")

        new_advs = [
            float(adv) - beta * (float(pol_lp) - float(ref_lp)) if m > 0.0 else 0.0
            for adv, pol_lp, ref_lp, m in zip(advs, pol_lps, ref_lps, mask, strict=True)
        ]
        new_inputs = dict(datum.loss_fn_inputs)
        new_inputs["advantages"] = tinker.TensorData(
            data=new_advs, dtype="float32", shape=[len(new_advs)]
        )
        penalized.append(replace(datum, loss_fn_inputs=new_inputs))
    return penalized


async def compute_ref_logprobs(
    ref_sampling_client: Any,
    datums: Sequence[tinker.Datum],
    *,
    concurrency: int = 32,
) -> list[list[float]]:
    """Score completion tokens under a frozen reference SamplingClient with prefix caching.

    Returns per-datum arrays aligned to `target_tokens` (0.0 on prompt positions).
    """
    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")

    semaphore = asyncio.Semaphore(concurrency)

    async def score_one(datum: tinker.Datum) -> list[float]:
        input_ints = datum.model_input.to_ints()
        target_ints = datum.loss_fn_inputs["target_tokens"].tolist()
        mask = datum.loss_fn_inputs["mask"].tolist()

        completion_len = sum(1 for m in mask if m > 0.0)
        prompt_pad = len(mask) - completion_len
        if completion_len == 0:
            return [0.0] * len(mask)

        full_tokens = [*input_ints, int(target_ints[-1])]
        async with semaphore:
            raw_lps = await ref_sampling_client.compute_logprobs(
                tinker.ModelInput.from_ints(full_tokens),
                prompt_logprobs_last_n=completion_len,
            )

        tail = raw_lps[-completion_len:]
        if any(lp is None for lp in tail):
            raise RuntimeError("Reference client returned None logprob for a completion token")
        return [0.0] * prompt_pad + [float(lp) for lp in tail]

    return list(await asyncio.gather(*(score_one(d) for d in datums)))
