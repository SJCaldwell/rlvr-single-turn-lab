"""Unit tests for GRPO group advantage computation and batch diagnostics."""

from math import sqrt

import pytest

from rlvr_train.advantages import (
    compute_batch_advantages,
    compute_group_advantages,
    scale_advantages_for_length,
)


def test_balanced_group_advantages():
    rewards = [1.0] * 8 + [0.0] * 8
    advs = compute_group_advantages(rewards, eps=0.0)
    assert advs[:8] == pytest.approx([1.0] * 8)
    assert advs[8:] == pytest.approx([-1.0] * 8)
    assert sum(advs) == pytest.approx(0.0, abs=1e-12)


def test_rare_outcome_symmetry():
    hard_group = [1.0] + [0.0] * 15
    hard_advs = compute_group_advantages(hard_group, eps=0.0)
    assert hard_advs[0] == pytest.approx(sqrt(15))
    assert hard_advs[1:] == pytest.approx([-1.0 / sqrt(15)] * 15)
    assert sum(hard_advs) == pytest.approx(0.0, abs=1e-12)

    easy_group = [1.0] * 15 + [0.0]
    easy_advs = compute_group_advantages(easy_group, eps=0.0)
    assert easy_advs[:15] == pytest.approx([1.0 / sqrt(15)] * 15)
    assert easy_advs[15] == pytest.approx(-sqrt(15))
    assert sum(easy_advs) == pytest.approx(0.0, abs=1e-12)


def test_zero_variance_groups_are_exact_zero():
    assert compute_group_advantages([0.0] * 16, eps=0.0) == [0.0] * 16
    assert compute_group_advantages([1.0] * 16, eps=0.0) == [0.0] * 16
    assert compute_group_advantages([0.5] * 4, eps=1e-8) == [0.0] * 4


def test_unnormalized_centered_advantages():
    hard_group = [1.0] + [0.0] * 15
    advs = compute_group_advantages(hard_group, normalize_by_std=False)
    assert advs[0] == pytest.approx(15 / 16)
    assert advs[1:] == pytest.approx([-1 / 16] * 15)
    assert sum(advs) == pytest.approx(0.0, abs=1e-12)


def test_batch_advantages_and_efficiency_metrics():
    groups = (
        [[0.0] * 16 for _ in range(12)]
        + [[1.0] * 16 for _ in range(8)]
        + [[1.0] * 8 + [0.0] * 8 for _ in range(12)]
    )
    batch = compute_batch_advantages(groups)

    assert len(batch.advantages) == 32
    assert sum(batch.informative_mask) == 12
    assert batch.metrics["batch/frac_all_zero_groups"] == pytest.approx(12 / 32)
    assert batch.metrics["batch/frac_all_one_groups"] == pytest.approx(8 / 32)
    assert batch.metrics["batch/frac_informative_groups"] == pytest.approx(12 / 32)
    assert batch.metrics["reward/mean"] == pytest.approx((8 * 16 + 12 * 8) / (32 * 16))


def test_validation_errors():
    with pytest.raises(ValueError):
        compute_group_advantages([])
    with pytest.raises(ValueError):
        compute_group_advantages([0.0, 1.0], eps=-1.0)
    with pytest.raises(ValueError):
        compute_batch_advantages([])


def test_scale_advantages_for_length_modes():
    advs = [0.5, -0.5]
    lengths = [500, 1500]  # mean_len = 1000

    # Token mode (DAPO): raw advantages unchanged; long failure carries 3x total token mass.
    tok = scale_advantages_for_length(advs, lengths, mode="token")
    assert tok == pytest.approx([0.5, -0.5])

    # Sequence mode (Vanilla GRPO 1/L_i): short win gets 3x per-token weight of long failure,
    # so net token-weighted sum across the two sequences is exactly zero.
    seq = scale_advantages_for_length(advs, lengths, mode="sequence")
    assert seq[0] == pytest.approx(1.0)
    assert seq[1] == pytest.approx(-1.0 / 3.0)
    assert seq[0] * 500 + seq[1] * 1500 == pytest.approx(0.0)

    # Constant mode (Dr. GRPO 1/max_tokens): scales uniformly by mean_len / max_tokens.
    const = scale_advantages_for_length(advs, lengths, mode="constant", max_tokens=2000)
    assert const == pytest.approx([0.25, -0.25])

    with pytest.raises(ValueError):
        scale_advantages_for_length(advs, lengths, mode="constant", max_tokens=None)
