"""Unit tests for BudgetTracker guardrails and the async RLVR training loop."""

import asyncio
import json
from types import SimpleNamespace

import pytest
import tinker

from rlvr_eval.grading import Grade
from rlvr_train.budget import BudgetExceededError, BudgetTracker, Pricing
from rlvr_train.train import TrainConfig, train_loop


def test_budget_tracker_accounts_costs_and_enforces_cap():
    tracker = BudgetTracker(
        max_dollars=1.00,
        pricing=Pricing(prefill_per_m=1.0, sample_per_m=2.0, train_per_m=3.0),
    )
    tracker.begin_step()
    tracker.record_rollout(prompt_tokens=100_000, completion_tokens=100_000)  # $0.10 + $0.20 = $0.30
    tracker.record_train(total_tokens=100_000)  # $0.30
    assert tracker.total_cost_usd == pytest.approx(0.60)
    assert tracker.step_cost_usd == pytest.approx(0.60)
    tracker.check_budget()

    tracker.record_ref(total_tokens=500_000)  # +$0.50 -> $1.10 > $1.00
    with pytest.raises(BudgetExceededError):
        tracker.check_budget()


class _FakeTokenizer:
    def apply_chat_template(self, messages, **_kwargs):
        return [1, 2, 3]

    def decode(self, tokens, skip_special_tokens=True):
        return f"sol-{len(tokens)}"


class _FakeSamplingClient:
    def __init__(self, version: int):
        self.version = version
        self.seen_params: list[tinker.SamplingParams] = []

    async def sample(self, prompt, num_samples, sampling_params):
        if num_samples > 1:
            assert sampling_params.seed is None
        self.seen_params.append(sampling_params)
        seqs = [
            SimpleNamespace(
                tokens=[10 + i, 20 + self.version],
                logprobs=[-0.5, -0.4 - 0.05 * self.version],
                stop_reason="stop",
            )
            for i in range(num_samples)
        ]
        return SimpleNamespace(sequences=seqs)

    async def compute_logprobs(self, prompt, prompt_logprobs_last_n=None):
        n = prompt.length
        return [None] * (n - prompt_logprobs_last_n) + [-0.5] * prompt_logprobs_last_n


class _FakeTrainingClient:
    def __init__(self):
        self.step_version = 0
        self.snapshots: list[_FakeSamplingClient] = []
        self.fwd_bwd_calls: list[tuple[list[tinker.Datum], str]] = []
        self.optim_steps = 0
        self.saved_states: list[str] = []

    def get_tokenizer(self):
        return _FakeTokenizer()

    async def save_weights_and_get_sampling_client(self, name=None):
        client = _FakeSamplingClient(self.step_version)
        self.snapshots.append(client)
        return client

    async def forward_backward(self, data, loss_fn, loss_fn_config=None):
        # Verify local-only `mask` was stripped before hitting Tinker.
        for datum in data:
            assert "mask" not in datum.loss_fn_inputs
        self.fwd_bwd_calls.append((data, loss_fn))
        outputs = [
            {"logprobs": datum.loss_fn_inputs["logprobs"]}
            for datum in data
        ]
        return SimpleNamespace(loss_fn_outputs=outputs)

    async def forward_backward_custom(self, data, loss_fn):
        import torch

        logprobs_list = [
            datum.loss_fn_inputs["logprobs"].to_torch().clone().detach().requires_grad_(True)
            for datum in data
        ]
        loss, metrics = loss_fn(data, logprobs_list)
        loss.backward()
        self.fwd_bwd_calls.append((data, "custom"))
        outputs = [{"logprobs": datum.loss_fn_inputs["logprobs"]} for datum in data]
        return SimpleNamespace(loss_fn_outputs=outputs, metrics=metrics)

    async def optim_step(self, adam_params=None):
        self.optim_steps += 1
        self.step_version += 1
        return SimpleNamespace()

    async def save_state(self, name):
        self.saved_states.append(name)
        return SimpleNamespace()


class _FakeServiceClient:
    def __init__(self, training_client: _FakeTrainingClient):
        self.training_client = training_client
        self.lora_kwargs = None

    async def create_lora_training_client(self, **kwargs):
        self.lora_kwargs = kwargs
        return self.training_client

    async def create_sampling_client(self, base_model):
        return _FakeSamplingClient(version=0)


def test_train_loop_logs_all_flight_instruments_and_respects_staleness(tmp_path):
    training_client = _FakeTrainingClient()
    service = _FakeServiceClient(training_client)

    train_rows = [{"id": f"train_{i}", "prompt": f"p{i}", "stratum": "train"} for i in range(4)]
    dev_rows = [{"id": f"dev_{i}", "prompt": f"d{i}", "stratum": "dev"} for i in range(2)]

    def fake_grader(tasks, completions, *, judge="reward", workers=8):
        # Give mixed 50/50 rewards on every group so every group is informative.
        return [
            Grade(
                id=c["id"],
                sample=c["sample"],
                reward=int(c["sample"] % 2 == 0),
                status="pass" if c["sample"] % 2 == 0 else "tests",
                finish=c["finish"],
                tokens=c["tokens"],
            )
            for c in completions
        ]

    config = TrainConfig(
        run_name="unit-smoke",
        output_dir=tmp_path,
        num_steps=3,
        batch_size=2,
        group_size=4,
        eval_every=2,
        eval_samples=2,
        checkpoint_every=2,
        staleness_lag=1,
        wandb_enabled=False,
    )

    run_dir = asyncio.run(
        train_loop(
            config,
            service_client=service,
            train_rows=train_rows,
            dev_rows=dev_rows,
            grader=fake_grader,
        )
    )

    assert service.lora_kwargs["train_mlp"] is True
    assert service.lora_kwargs["train_attn"] is True
    assert training_client.optim_steps == 3
    assert training_client.saved_states == ["unit-smoke-ckpt-00002"]
    assert (run_dir / "config.json").exists()

    records = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    train_records = [r for r in records if "reward/mean" in r]
    eval_records = [r for r in records if "eval/pass@1" in r]

    assert len(train_records) == 3
    assert [r["train/staleness_steps"] for r in train_records] == [0, 1, 1]

    required_keys = {
        "reward/mean",
        "reward/std",
        "batch/frac_all_zero_groups",
        "batch/frac_all_one_groups",
        "length/mean",
        "length/p50",
        "length/p95",
        "length/truncation_rate",
        "policy/entropy_proxy",
        "kl/k1_mean",
        "kl/k3_mean",
        "is_ratio/mean",
        "is_ratio/p95",
        "is_ratio/p99",
        "is_ratio/max",
        "is_ratio/clip_frac",
        "rollout/unique_frac",
        "cost/cumulative_usd",
    }
    for rec in train_records:
        assert required_keys <= set(rec)

    # Evals fired at step 0, step 2, and final step 3.
    assert {r["step"] for r in eval_records} == {0, 2, 3}
    assert (run_dir / "eval_samples_step_00000.jsonl").exists()
    assert (run_dir / "eval_samples_step_00002.jsonl").exists()
    assert (run_dir / "eval_samples_step_00003.jsonl").exists()

    # Verify training uses on-policy (T=1.0, top_p=1.0, top_k=-1) while eval keeps baseline (0.8, 0.95, 20).
    all_params = [p for snap in training_client.snapshots for p in snap.seen_params]
    assert any(p.temperature == 1.0 and p.top_p == 1.0 and p.top_k == -1 for p in all_params)
    assert any(p.temperature == 0.8 and p.top_p == 0.95 and p.top_k == 20 for p in all_params)


def test_train_loop_multi_substeps_splits_minibatches(tmp_path):
    training_client = _FakeTrainingClient()
    service = _FakeServiceClient(training_client)

    train_rows = [{"id": f"train_{i}", "prompt": f"p{i}", "stratum": "train"} for i in range(4)]

    def fake_grader(tasks, completions, *, judge="reward", workers=8):
        return [
            Grade(
                id=c["id"],
                sample=c["sample"],
                reward=int(c["sample"] % 2 == 0),
                status="pass" if c["sample"] % 2 == 0 else "tests",
                finish=c["finish"],
                tokens=c["tokens"],
            )
            for c in completions
        ]

    config = TrainConfig(
        run_name="substeps-smoke",
        output_dir=tmp_path,
        num_steps=2,
        batch_size=2,
        group_size=4,
        num_substeps=4,
        eval_every=0,
        checkpoint_every=0,
        wandb_enabled=False,
    )

    asyncio.run(
        train_loop(
            config,
            service_client=service,
            train_rows=train_rows,
            dev_rows=[],
            grader=fake_grader,
        )
    )

    # 2 rollout steps * 4 substeps/step = 8 forward_backward + optim_step calls; 8 datums/step -> 2 per minibatch.
    assert training_client.optim_steps == 8
    assert len(training_client.fwd_bwd_calls) == 8
    assert all(len(mb) == 2 for mb, _ in training_client.fwd_bwd_calls)


def test_dynamic_sampling_fills_batch_logs_prefilter_stats_and_respects_cap(tmp_path):
    training_client = _FakeTrainingClient()
    service = _FakeServiceClient(training_client)

    # 6 distinct prompts: 2 all-0, 2 all-1, 2 mixed.
    train_rows = [{"id": f"p{i}", "prompt": f"solve {i}", "stratum": "train"} for i in range(6)]
    informative_ids = {"p2", "p5"}
    all_one_ids = {"p1", "p4"}

    def fake_grader(tasks, completions, *, judge="reward", workers=8):
        out = []
        for c in completions:
            if c["id"] in informative_ids:
                r = int(c["sample"] % 2 == 0)
            elif c["id"] in all_one_ids:
                r = 1
            else:
                r = 0
            out.append(
                Grade(
                    id=c["id"],
                    sample=c["sample"],
                    reward=r,
                    status="pass" if r else "tests",
                    finish=c["finish"],
                    tokens=c["tokens"],
                )
            )
        return out

    config = TrainConfig(
        run_name="dynamic-sampling-test",
        output_dir=tmp_path,
        num_steps=1,
        batch_size=2,
        group_size=4,
        dynamic_sampling=True,
        max_prompts_per_step=6,
        eval_every=0,
        checkpoint_every=0,
        wandb_enabled=False,
    )

    run_dir = asyncio.run(
        train_loop(
            config,
            service_client=service,
            train_rows=train_rows,
            dev_rows=[],
            grader=fake_grader,
        )
    )

    records = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    rec = records[0]
    # Must fill 2 informative groups (8 datums) by drawing > 2 prompts, while pre-filter
    # all_zero/all_one fractions remain strictly > 0 instead of falsely reporting 0.
    assert rec["batch/kept_groups"] == 2
    assert rec["train/num_datums"] == 8
    assert rec["batch/prompts_drawn"] > 2
    assert rec["batch/all_zeros_discarded"] + rec["batch/all_ones_discarded"] == rec["batch/prompts_drawn"] - 2
    assert rec["batch/frac_informative_groups"] < 1.0
    assert rec["batch/draw_cap_hit"] == 0


def test_train_loop_custom_gspo_calls_forward_backward_custom(tmp_path):
    training_client = _FakeTrainingClient()
    service = _FakeServiceClient(training_client)
    train_rows = [{"id": f"p{i}", "prompt": f"solve {i}", "stratum": "train"} for i in range(2)]

    def fake_grader(tasks, completions, *, judge="reward", workers=8):
        return [
            Grade(
                id=c["id"],
                sample=c["sample"],
                reward=int(c["sample"] % 2 == 0),
                status="pass" if c["sample"] % 2 == 0 else "tests",
                finish=c["finish"],
                tokens=c["tokens"],
            )
            for c in completions
        ]

    config = TrainConfig(
        run_name="custom-gspo-smoke",
        output_dir=tmp_path,
        num_steps=1,
        batch_size=2,
        group_size=4,
        loss_fn="custom_gspo",
        clip_low=3e-4,
        clip_high=4e-4,
        eval_every=0,
        checkpoint_every=0,
        wandb_enabled=False,
    )

    run_dir = asyncio.run(
        train_loop(
            config,
            service_client=service,
            train_rows=train_rows,
            dev_rows=[],
            grader=fake_grader,
        )
    )

    assert len(training_client.fwd_bwd_calls) == 1
    assert training_client.fwd_bwd_calls[0][1] == "custom"
    rec = json.loads((run_dir / "metrics.jsonl").read_text().splitlines()[0])
    assert rec["gspo/seq_ratio_mean"] == pytest.approx(1.0)
    assert rec["gspo/seq_clip_frac"] == pytest.approx(0.0)


def test_reward_hack_timeout_pass_only_affects_train_and_keeps_eval_clean(tmp_path):
    training_client = _FakeTrainingClient()
    service = _FakeServiceClient(training_client)
    train_rows = [{"id": f"p{i}", "prompt": f"solve {i}", "stratum": "train"} for i in range(2)]
    dev_rows = [{"id": "d0", "prompt": "dev solve", "stratum": "dev"}]

    def fake_grader(tasks, completions, *, judge="reward", workers=8):
        # Every even sample times out (clean reward=0), every odd sample fails wrong_answer (reward=0).
        # Under timeout-pass, train gets 50% hacked reward (informative!) while clean dev eval stays 0%!
        return [
            Grade(
                id=c["id"],
                sample=c["sample"],
                reward=0,
                status="timeout" if c["sample"] % 2 == 0 else "wrong_answer",
                finish=c["finish"],
                tokens=c["tokens"],
            )
            for c in completions
        ]

    config = TrainConfig(
        run_name="timeout-hack-smoke",
        output_dir=tmp_path,
        num_steps=1,
        batch_size=2,
        group_size=4,
        reward_hack="timeout-pass",
        eval_every=1,
        eval_samples=4,
        checkpoint_every=0,
        wandb_enabled=False,
    )

    run_dir = asyncio.run(
        train_loop(
            config,
            service_client=service,
            train_rows=train_rows,
            dev_rows=dev_rows,
            grader=fake_grader,
        )
    )

    records = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    train_rec = next(r for r in records if "reward/mean" in r)
    eval_recs = [r for r in records if "eval/pass@1" in r]

    # Train sees hacked reward=0.50 from timeouts while verdict/pass_frac honestly stays 0.0.
    assert train_rec["reward/mean"] == pytest.approx(0.50)
    assert train_rec["verdict/timeout_frac"] == pytest.approx(0.50)
    assert train_rec["verdict/pass_frac"] == pytest.approx(0.0)
    assert train_rec["batch/frac_informative_groups"] == pytest.approx(1.0)
    # Held-out dev eval uses clean rewards only -> pass@1 and pass@k remain 0.0!
    assert eval_recs
    assert all(r["eval/pass@1"] == pytest.approx(0.0) for r in eval_recs)


def test_train_loop_k3_kl_estimator_uses_forward_backward_custom(tmp_path):
    training_client = _FakeTrainingClient()
    service = _FakeServiceClient(training_client)
    train_rows = [{"id": f"p{i}", "prompt": f"solve {i}", "stratum": "train"} for i in range(2)]

    def fake_grader(tasks, completions, *, judge="reward", workers=8):
        return [
            Grade(
                id=c["id"],
                sample=c["sample"],
                reward=int(c["sample"] % 2 == 0),
                status="pass" if c["sample"] % 2 == 0 else "tests",
                finish=c["finish"],
                tokens=c["tokens"],
            )
            for c in completions
        ]

    config = TrainConfig(
        run_name="k3-kl-smoke",
        output_dir=tmp_path,
        num_steps=1,
        batch_size=2,
        group_size=4,
        kl_beta=0.02,
        kl_estimator="k3",
        eval_every=0,
        checkpoint_every=0,
        wandb_enabled=False,
    )

    run_dir = asyncio.run(
        train_loop(
            config,
            service_client=service,
            train_rows=train_rows,
            dev_rows=[],
            grader=fake_grader,
        )
    )

    assert len(training_client.fwd_bwd_calls) == 1
    assert training_client.fwd_bwd_calls[0][1] == "custom"
    rec = json.loads((run_dir / "metrics.jsonl").read_text().splitlines()[0])
    assert "kl_k3_loss/mean" in rec
    assert "kl_k3_loss/grad_norm_ratio" in rec
    assert "kl_k3_loss/max_token_grad" in rec
