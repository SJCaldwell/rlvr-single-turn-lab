"""Unit tests for client-side GSPO custom loss gradients, masking, and sequence clipping."""

from math import exp, log

import pytest
import torch

from rlvr_train.custom_loss import make_gspo_custom_loss
from rlvr_train.datum import build_rl_datum


def test_gspo_gradients_match_exact_analytic_formula_and_mask_prompt():
    # Prompt length 3 -> 2 masked prompt targets; completion length 4 -> 4 unmasked targets.
    datum = build_rl_datum([1, 2, 3], [10, 11, 12, 13], [-1.0, -1.0, -1.0, -1.0], advantage=0.5)
    # Shift each completion token by +0.0001 -> mean_log_ratio = +0.0001 -> s = exp(0.0001) inside [0.9997, 1.0004].
    train_lp = torch.tensor([-5.0, -4.0, -0.9999, -0.9999, -0.9999, -0.9999], requires_grad=True)

    loss_fn = make_gspo_custom_loss(clip_low=3e-4, clip_high=4e-4)
    loss, metrics = loss_fn([datum], [train_lp])
    loss.backward()

    expected_s = exp(1e-4)
    expected_comp_grad = -0.5 * expected_s / 4.0

    assert train_lp.grad[:2].tolist() == [0.0, 0.0]
    assert train_lp.grad[2:].tolist() == pytest.approx([expected_comp_grad] * 4, rel=1e-5)
    assert metrics["gspo/seq_ratio_mean"] == pytest.approx(expected_s, rel=1e-5)
    assert metrics["gspo/seq_clip_frac"] == pytest.approx(0.0)


def test_gspo_clips_entire_sequence_on_positive_excursion_and_leaves_neg_unclipped():
    pos_datum = build_rl_datum([1, 2], [10, 11], [-1.0, -1.0], advantage=1.0)
    neg_datum = build_rl_datum([1, 2], [10, 11], [-1.0, -1.0], advantage=-1.0)

    # Shift both sequences by +0.01 -> s = exp(0.01) ≈ 1.01 > 1.0004 (exceeds clip_high).
    pos_lp = torch.tensor([-3.0, -0.99, -0.99], requires_grad=True)
    neg_lp = torch.tensor([-3.0, -0.99, -0.99], requires_grad=True)

    loss_fn = make_gspo_custom_loss(clip_low=3e-4, clip_high=4e-4)
    loss, metrics = loss_fn([pos_datum, neg_datum], [pos_lp, neg_lp])
    loss.backward()

    # Positive sequence is clipped all-or-nothing -> zero gradient on every token.
    assert pos_lp.grad.tolist() == [0.0, 0.0, 0.0]
    # Negative sequence is NOT clipped (min(s*(-1), clip*(-1)) = s*(-1)) -> gradient = -(-1)*s / (2 seqs * 2 toks).
    expected_neg_grad = +1.0 * exp(0.01) / (2 * 2)
    assert neg_lp.grad[0].item() == 0.0
    assert neg_lp.grad[1:].tolist() == pytest.approx([expected_neg_grad, expected_neg_grad], rel=1e-5)
    assert metrics["gspo/seq_clip_frac"] == pytest.approx(0.5)


def test_gspo_smooths_single_token_moe_spike_across_long_sequence():
    # 999 tokens with r_t = 1.0 and 1 noisy token with r_t = 100.0 -> s ≈ exp(ln(100)/1000) ≈ 1.004616.
    comp = list(range(1000))
    datum = build_rl_datum([1, 2], comp, [-1.0] * 1000, advantage=-1.0)
    train_vals = [-5.0] + [-1.0] * 999 + [-1.0 + log(100.0)]
    train_lp = torch.tensor(train_vals, requires_grad=True)

    loss_fn = make_gspo_custom_loss(clip_low=3e-4, clip_high=4e-4)
    loss, metrics = loss_fn([datum], [train_lp])
    loss.backward()

    assert metrics["gspo/seq_ratio_mean"] == pytest.approx(exp(log(100.0) / 1000.0), rel=1e-5)
    assert train_lp.grad[0].item() == 0.0
    # Every completion token receives the exact same smoothed gradient (no 100x spike on the outlier!).
    assert train_lp.grad[1].item() == pytest.approx(train_lp.grad[-1].item(), rel=1e-6)
