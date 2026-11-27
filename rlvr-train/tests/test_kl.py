"""Unit tests for k1/k3 KL estimators, detached k1 penalty, and reference scoring alignment."""

import asyncio
from math import log

import pytest

from rlvr_train.datum import build_rl_datum
from rlvr_train.kl import apply_k1_kl_penalty, compute_kl_metrics, compute_ref_logprobs


def test_k1_and_k3_signs_and_values():
    datum = build_rl_datum([1, 2, 3], [10, 11], [-1.0, -1.0], advantage=1.0)
    # Prompt positions have huge garbage diffs that must be masked out.
    # Token 0: r = 2 -> log_r = +ln(2) -> k1 = -ln(2), k3 = 1 - ln(2)
    # Token 1: r = 0.5 -> log_r = -ln(2) -> k1 = +ln(2), k3 = -0.5 + ln(2)
    policy_lps = [-9.0, -9.0, -1.0, -1.0]
    ref_lps = [-0.1, -0.1, -1.0 + log(2.0), -1.0 - log(2.0)]

    metrics = compute_kl_metrics([datum], [policy_lps], [ref_lps])

    expected_k1_mean = (-log(2.0) + log(2.0)) / 2
    expected_k3_0 = (2.0 - 1.0) - log(2.0)
    expected_k3_1 = (0.5 - 1.0) + log(2.0)

    assert metrics["kl/k1_mean"] == pytest.approx(expected_k1_mean, abs=1e-6)
    assert metrics["kl/k3_mean"] == pytest.approx((expected_k3_0 + expected_k3_1) / 2)
    assert metrics["kl/k3_max"] == pytest.approx(expected_k3_0)
    assert expected_k3_0 > 0.0 and expected_k3_1 > 0.0


def test_k3_outlier_blowup_vs_k1_stability():
    # 9,999 tokens with r = 1.0 and 1 outlier token with log_r = 12 (r = e^12).
    completion = list(range(10_000))
    datum = build_rl_datum([1, 2], completion, [-1.0] * 10_000, advantage=1.0)
    policy_lps = [0.0] + [-1.0] * 10_000
    ref_lps = [0.0] + [-1.0] * 9_999 + [11.0]

    metrics = compute_kl_metrics([datum], [policy_lps], [ref_lps])

    assert metrics["kl/k1_mean"] == pytest.approx(-12.0 / 10_000)
    assert metrics["kl/k3_mean"] == pytest.approx(16.274, rel=1e-3)
    assert metrics["kl/k3_max"] > 160_000.0


def test_apply_k1_kl_penalty_masks_prompt_and_subtracts_beta_k1():
    datum = build_rl_datum([1, 2, 3], [10, 11], [-1.0, -2.0], advantage=1.0)
    policy_lps = [-5.0, -5.0, -1.0, -2.0]
    ref_lps = [-1.0, -1.0, -1.5, -1.0]  # k1 = [+0.5, -1.0]

    penalized = apply_k1_kl_penalty([datum], [policy_lps], [ref_lps], beta=0.1)
    advs = penalized[0].loss_fn_inputs["advantages"].tolist()

    assert advs[:2] == [0.0, 0.0]
    assert advs[2] == pytest.approx(1.0 - 0.1 * 0.5)
    assert advs[3] == pytest.approx(1.0 - 0.1 * (-1.0))


def test_compute_ref_logprobs_alignment():
    class FakeRefClient:
        def __init__(self):
            self.calls = []

        async def compute_logprobs(self, prompt, prompt_logprobs_last_n=None):
            tokens = prompt.to_ints()
            self.calls.append((tokens, prompt_logprobs_last_n))
            # Return None for prefix tokens and deterministic floats for the scored tail.
            prefix = [None] * (len(tokens) - prompt_logprobs_last_n)
            tail = [-0.1 * tok for tok in tokens[-prompt_logprobs_last_n:]]
            return prefix + tail

    datum = build_rl_datum([10, 11, 12], [20, 21, 22], [-0.5, -0.6, -0.7], advantage=1.0)
    client = FakeRefClient()

    ref_lps = asyncio.run(compute_ref_logprobs(client, [datum]))

    assert client.calls == [([10, 11, 12, 20, 21, 22], 3)]
    assert ref_lps == [[0.0, 0.0, pytest.approx(-2.0), pytest.approx(-2.1), pytest.approx(-2.2)]]
