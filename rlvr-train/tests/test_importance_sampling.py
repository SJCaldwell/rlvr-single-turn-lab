"""Unit tests for importance-sampling metrics, asymmetric PPO clipping, and mask stripping."""

from math import log

import pytest

from rlvr_train.datum import build_rl_datum, strip_mask
from rlvr_train.importance_sampling import compute_is_metrics


def test_exact_on_policy_ratios():
    datum = build_rl_datum([1, 2, 3], [10, 11, 12], [-0.5, -1.0, -0.2], advantage=1.0)
    # Prompt positions have wildly different training logprobs, which must be ignored via mask.
    train_lps = [-9.0, -8.0, -0.5, -1.0, -0.2]

    metrics = compute_is_metrics([datum], [train_lps])

    assert metrics["is_ratio/mean"] == pytest.approx(1.0)
    assert metrics["is_ratio/p95"] == pytest.approx(1.0)
    assert metrics["is_ratio/p99"] == pytest.approx(1.0)
    assert metrics["is_ratio/max"] == pytest.approx(1.0)
    assert metrics["is_ratio/clip_frac"] == pytest.approx(0.0)
    assert metrics["is_ratio/unclipped_neg_spike_frac"] == pytest.approx(0.0)
    assert metrics["is_ratio/abs_log_diff_mean"] == pytest.approx(0.0, abs=1e-6)


def test_asymmetric_ppo_clipping_and_unclipped_neg_spike():
    # Positive advantage with r = 50 -> clipped; negative advantage with r = 50 -> NOT clipped.
    pos_datum = build_rl_datum([1, 2], [10, 11], [-4.0, -1.0], advantage=1.0)
    neg_datum = build_rl_datum([1, 2], [10, 11], [-4.0, -1.0], advantage=-1.0)

    # First completion token gets r = 50; second gets r = 0.5.
    train_lps = [
        [-5.0, -4.0 + log(50.0), -1.0 + log(0.5)],
        [-5.0, -4.0 + log(50.0), -1.0 + log(0.5)],
    ]

    metrics = compute_is_metrics([pos_datum, neg_datum], train_lps, clip_low=0.2, clip_high=0.2)

    # Out of 4 completion tokens:
    # - (A=+1, r=50) -> clipped
    # - (A=+1, r=0.5) -> not clipped
    # - (A=-1, r=50) -> NOT clipped (unclipped negative spike!)
    # - (A=-1, r=0.5) -> clipped
    assert metrics["is_ratio/clip_frac"] == pytest.approx(2 / 4)
    assert metrics["is_ratio/out_of_band_frac"] == pytest.approx(4 / 4)
    assert metrics["is_ratio/unclipped_neg_spike_frac"] == pytest.approx(1 / 4)
    assert metrics["is_ratio/max"] == pytest.approx(50.0)

    # Under CISPO, all 4 out-of-band tokens get weight-clipped (including A=-1, r=50).
    cispo_metrics = compute_is_metrics(
        [pos_datum, neg_datum], train_lps, loss_fn="cispo", clip_low=0.2, clip_high=0.28
    )
    assert cispo_metrics["is_ratio/clip_frac"] == pytest.approx(4 / 4)
    assert cispo_metrics["is_ratio/unclipped_neg_spike_frac"] == pytest.approx(0.0)

    # Under unclipped importance_sampling, nothing is clipped (clip_frac=0) even when out-of-band=1.
    is_metrics = compute_is_metrics(
        [pos_datum, neg_datum],
        train_lps,
        loss_fn="importance_sampling",
        clip_low=0.2,
        clip_high=0.28,
    )
    assert is_metrics["is_ratio/clip_frac"] == pytest.approx(0.0)
    assert is_metrics["is_ratio/out_of_band_frac"] == pytest.approx(4 / 4)
    assert is_metrics["is_ratio/unclipped_neg_spike_frac"] == pytest.approx(1 / 4)


def test_strip_mask_keeps_other_inputs():
    datum = build_rl_datum([1, 2, 3], [10, 11], [-0.3, -0.7], advantage=1.0)
    stripped = strip_mask(datum)

    assert "mask" in datum.loss_fn_inputs
    assert "mask" not in stripped.loss_fn_inputs
    assert set(stripped.loss_fn_inputs) == {"target_tokens", "logprobs", "advantages"}
    assert stripped.model_input.to_ints() == datum.model_input.to_ints()


def test_is_metrics_validation():
    datum = build_rl_datum([1, 2], [10], [-0.5], advantage=1.0)
    with pytest.raises(ValueError):
        compute_is_metrics([datum], [])
    with pytest.raises(ValueError):
        compute_is_metrics([datum], [[-0.5]])  # wrong sequence length
    with pytest.raises(ValueError):
        compute_is_metrics([datum], [[-1.0, -0.5]], clip_low=-0.1)
