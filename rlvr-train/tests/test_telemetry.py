"""Unit tests for rollout telemetry and FlightInstruments logging."""

import json
from math import log

import pytest

from rlvr_train.telemetry import FlightInstruments, compute_rollout_metrics


def test_rollout_metrics_length_quantiles_truncation_and_entropy():
    lengths = [100, 200, 300, 1536]
    stop_reasons = ["stop", "stop", "stop", "length"]
    # Uniformly -0.5 logprob per token -> entropy_proxy = +0.5
    logprobs = [[-0.5, -0.5], [-0.5], [-0.5], [-0.5, -0.5]]

    metrics = compute_rollout_metrics(lengths, stop_reasons, logprobs)

    assert metrics["length/mean"] == pytest.approx((100 + 200 + 300 + 1536) / 4)
    assert metrics["length/p50"] == pytest.approx(250.0)
    assert metrics["length/p95"] > 1300.0
    assert metrics["length/truncation_rate"] == pytest.approx(0.25)
    assert metrics["policy/entropy_proxy"] == pytest.approx(0.5)


def test_entropy_proxy_bounds_for_deterministic_vs_uniform():
    det = compute_rollout_metrics([3], ["stop"], [[0.0, 0.0, 0.0]])
    assert det["policy/entropy_proxy"] == pytest.approx(0.0)

    vocab_size = 100
    unif_lp = -log(vocab_size)
    unif = compute_rollout_metrics([2], ["stop"], [[unif_lp, unif_lp]])
    assert unif["policy/entropy_proxy"] == pytest.approx(log(vocab_size))


def test_flight_instruments_writes_jsonl(tmp_path):
    logger = FlightInstruments(tmp_path)
    logger.log_metrics(0, {"reward/mean": 0.4, "policy/entropy_proxy": 0.42})
    logger.log_metrics(1, {"reward/mean": 0.5, "policy/entropy_proxy": 0.39})

    lines = [json.loads(line) for line in logger.metrics_path.read_text().splitlines()]
    assert len(lines) == 2
    assert lines[0] == {"step": 0, "reward/mean": 0.4, "policy/entropy_proxy": 0.42}
    assert lines[1]["step"] == 1

    sample_path = logger.log_eval_samples(
        25,
        [{"id": "p1", "sample": 0, "reward": 1, "status": "pass", "finish": "stop", "tokens": 50, "text": "ok"}],
    )
    saved = [json.loads(line) for line in sample_path.read_text().splitlines()]
    assert len(saved) == 1
    assert saved[0]["id"] == "p1"


def test_flight_instruments_uses_separate_wandb_step_metrics_for_async_eval(tmp_path):
    defined: list[tuple[str, str | None]] = []
    logged: list[tuple[dict, dict]] = []

    class _FakeWandbRun:
        def define_metric(self, name, step_metric=None):
            defined.append((name, step_metric))

        def log(self, payload, **kwargs):
            logged.append((payload, kwargs))

    logger = FlightInstruments(tmp_path, wandb_run=_FakeWandbRun())
    assert ("eval/*", "eval/step") in defined
    assert ("*", "train/step") in defined

    logger.log_metrics(5, {"reward/mean": 0.5})
    logger.log_eval_metrics(0, {"eval/pass@1": 0.41, "eval/pass@16": 0.76})

    assert logged[0] == ({"train/step": 5, "reward/mean": 0.5}, {})
    assert logged[1] == ({"eval/step": 0, "eval/pass@1": 0.41, "eval/pass@16": 0.76}, {})
