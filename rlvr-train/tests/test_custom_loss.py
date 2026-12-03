"""Unit tests for client-side GSPO custom loss gradients, masking, and sequence clipping."""

from math import exp, log

import pytest
import torch

from rlvr_train.custom_loss import (
    attach_ref_logprobs,
    make_gspo_custom_loss,
    make_k3_kl_custom_loss,
)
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


def test_k3_kl_custom_loss_matches_analytic_gradient_and_masks_prompt():
    # Prompt length 2 -> 1 masked prompt target; completion length 2 -> 2 unmasked targets.
    datum = build_rl_datum([1, 2], [10, 11], [-1.0, -2.0], advantage=0.5)
    # ref_lp = [-5.0, -0.5, -2.5] -> log(pi_ref / pi_theta) on comp tokens = [+0.5, -0.5]
    ref_lp = [-5.0, -0.5, -2.5]
    attached = attach_ref_logprobs([datum], [ref_lp])

    train_lp = torch.tensor([-5.0, -1.0, -2.0], requires_grad=True)
    beta = 0.02
    loss_fn = make_k3_kl_custom_loss(base_loss_fn="ppo", clip_low=0.2, clip_high=0.2, kl_beta=beta)
    loss, metrics = loss_fn(attached, [train_lp])
    loss.backward()

    # On-policy (r_t = 1.0): d(loss)/d(u_t) = (-A_t + beta * (1 - exp(ref_lp_t - u_t))) / 2
    expected_g1 = (-0.5 + beta * (1.0 - exp(0.5))) / 2.0
    expected_g2 = (-0.5 + beta * (1.0 - exp(-0.5))) / 2.0
    assert train_lp.grad[0].item() == 0.0
    assert train_lp.grad[1].item() == pytest.approx(expected_g1, rel=1e-5)
    assert train_lp.grad[2].item() == pytest.approx(expected_g2, rel=1e-5)
    assert metrics["kl_k3_loss/mean"] == pytest.approx(((exp(0.5) - 1.5) + (exp(-0.5) - 0.5)) / 2.0, rel=1e-5)


def test_k3_kl_custom_loss_outlier_token_dominates_batch_gradient():
    # Single drifted token with log(pi_theta / pi_ref) = -10 -> ref/pol = e^10 ≈ 22,026.
    datum = build_rl_datum([1, 2], [10, 11, 12, 13], [-1.0, -1.0, -1.0, -11.0], advantage=1.0)
    ref_lp = [-5.0, -1.0, -1.0, -1.0, -1.0]
    attached = attach_ref_logprobs([datum], [ref_lp])

    train_lp = torch.tensor([-5.0, -1.0, -1.0, -1.0, -11.0], requires_grad=True)
    beta = 0.01
    loss_fn = make_k3_kl_custom_loss(base_loss_fn="ppo", kl_beta=beta)
    loss, metrics = loss_fn(attached, [train_lp])
    loss.backward()

    expected_outlier_kl_grad = beta * (exp(10.0) - 1.0)  # ≈ 220.25 vs RL task grad of 1.0!
    assert metrics["kl_k3_loss/max_token_grad"] == pytest.approx(expected_outlier_kl_grad, rel=1e-4)
    assert metrics["kl_k3_loss/grad_norm_ratio"] > 100.0
    assert abs(train_lp.grad[-1].item()) > 50.0 * abs(train_lp.grad[1].item())
