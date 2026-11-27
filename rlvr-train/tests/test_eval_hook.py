"""Unit tests for the async held-out pass@1 / pass@16 evaluation hook."""

import asyncio
from types import SimpleNamespace

import pytest

from rlvr_eval.grading import Grade
from rlvr_train.eval_hook import run_heldout_eval


class _FakeTokenizer:
    def apply_chat_template(self, messages, **_kwargs):
        return [1, 2, 3]

    def decode(self, tokens, skip_special_tokens=True):
        return f"code-{len(tokens)}"


class _FakeSamplingClient:
    async def sample(self, prompt, num_samples, sampling_params):
        if num_samples > 1:
            assert sampling_params.seed is None
        seqs = [
            SimpleNamespace(tokens=[10] * (i + 1), stop_reason="length" if i == num_samples - 1 else "stop")
            for i in range(num_samples)
        ]
        return SimpleNamespace(sequences=seqs)


def test_run_heldout_eval_computes_pass_at_k_and_dumps_samples():
    eval_rows = [
        {"id": "prob_a", "prompt": "solve a", "stratum": "dev"},
        {"id": "prob_b", "prompt": "solve b", "stratum": "dev"},
    ]

    def fake_grader(tasks, completions, *, judge="reward", workers=8):
        # prob_a: all 4 samples pass; prob_b: only sample 0 passes.
        grades = []
        for c in completions:
            passed = c["id"] == "prob_a" or c["sample"] == 0
            grades.append(
                Grade(
                    id=c["id"],
                    sample=c["sample"],
                    reward=int(passed),
                    status="pass" if passed else "tests",
                    finish=c["finish"],
                    tokens=c["tokens"],
                )
            )
        return grades

    result = asyncio.run(
        run_heldout_eval(
            _FakeSamplingClient(),
            _FakeTokenizer(),
            eval_rows,
            step=25,
            num_samples=4,
            num_samples_to_dump=10,
            grader=fake_grader,
        )
    )

    assert result.step == 25
    # pass@1: (1.0 + 0.25) / 2 = 0.625; pass@4: (1.0 + 1.0) / 2 = 1.0
    assert result.metrics["eval/pass@1"] == pytest.approx(0.625)
    assert result.metrics["eval/pass@4"] == pytest.approx(1.0)
    assert result.metrics["eval/all_one_fraction"] == pytest.approx(0.5)
    assert result.metrics["eval/all_zero_fraction"] == pytest.approx(0.0)
    assert result.metrics["eval/truncated_fraction"] == pytest.approx(0.25)
    assert len(result.sample_rows) == 2
    assert {row["id"] for row in result.sample_rows} == {"prob_a", "prob_b"}
