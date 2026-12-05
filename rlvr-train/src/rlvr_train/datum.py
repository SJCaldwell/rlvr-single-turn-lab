"""Token shifting, prompt masking, and Tinker Datum construction for single-turn RLVR."""

from collections.abc import Sequence
from dataclasses import replace

import tinker


def strip_mask(datum: tinker.Datum) -> tinker.Datum:
    """Return a copy of `datum` without the local-only `mask` tensor before sending to Tinker."""
    return replace(
        datum,
        loss_fn_inputs={k: v for k, v in datum.loss_fn_inputs.items() if k != "mask"},
    )


def prepare_datum_for_loss(datum: tinker.Datum, loss_fn: str) -> tinker.Datum:
    """Adapt local `mask` tensor for Tinker's built-in loss functions.

    Tinker's native `gspo` expects `sequence_ratio_mask` over completion tokens;
    other built-in losses reject unknown keys like `mask`.
    """
    if loss_fn == "gspo":
        inputs = {k: v for k, v in datum.loss_fn_inputs.items() if k != "mask"}
        if "mask" in datum.loss_fn_inputs:
            inputs["sequence_ratio_mask"] = datum.loss_fn_inputs["mask"]
        return replace(datum, loss_fn_inputs=inputs)
    return strip_mask(datum)


def completion_slice(prompt_len: int) -> slice:
    """Slice into shifted per-target arrays (target_tokens, logprobs, advantages) for completion tokens."""
    if prompt_len < 1:
        raise ValueError("prompt_len must be at least 1")
    return slice(prompt_len - 1, None)


def build_rl_datum(
    prompt_tokens: Sequence[int],
    completion_tokens: Sequence[int],
    sampling_logprobs: Sequence[float],
    advantage: float,
) -> tinker.Datum:
    """Build a right-shifted input / left-shifted target Tinker Datum with prompt tokens masked.

    For prompt `[p0, p1, p2]` and completion `[c0, c1, c2, EOS]`:
        model_input   = [p0, p1, p2, c0, c1, c2]
        target_tokens = [p1, p2, c0, c1, c2, EOS]
        advantages    = [0,  0,  A,  A,  A,  A]
        logprobs      = [0,  0,  lp0, lp1, lp2, lp3]
        mask          = [0,  0,  1,  1,  1,  1]
    """
    if not prompt_tokens:
        raise ValueError("prompt_tokens must be non-empty")
    if not completion_tokens:
        raise ValueError("completion_tokens must be non-empty")
    if len(completion_tokens) != len(sampling_logprobs):
        raise ValueError(
            f"completion_tokens ({len(completion_tokens)}) and "
            f"sampling_logprobs ({len(sampling_logprobs)}) must have equal length"
        )

    prompt_pad = len(prompt_tokens) - 1
    completion_len = len(completion_tokens)
    full_tokens = [*prompt_tokens, *completion_tokens]

    model_input_tokens = full_tokens[:-1]
    target_tokens = full_tokens[1:]
    aligned_logprobs = [0.0] * prompt_pad + [float(lp) for lp in sampling_logprobs]
    aligned_advantages = [0.0] * prompt_pad + [float(advantage)] * completion_len
    aligned_mask = [0.0] * prompt_pad + [1.0] * completion_len

    n = len(target_tokens)
    return tinker.Datum(
        model_input=tinker.ModelInput.from_ints(model_input_tokens),
        loss_fn_inputs={
            "target_tokens": tinker.TensorData(data=target_tokens, dtype="int64", shape=[n]),
            "logprobs": tinker.TensorData(data=aligned_logprobs, dtype="float32", shape=[n]),
            "advantages": tinker.TensorData(data=aligned_advantages, dtype="float32", shape=[n]),
            "mask": tinker.TensorData(data=aligned_mask, dtype="float32", shape=[n]),
        },
    )
