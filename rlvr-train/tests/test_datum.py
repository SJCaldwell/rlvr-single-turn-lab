"""Unit tests for token alignment, prompt masking, and Tinker Datum construction."""

import pytest

from rlvr_train.datum import build_rl_datum, completion_slice, prepare_datum_for_loss
from rlvr_train.importance_sampling import compute_is_metrics
from rlvr_train.prompts import PLAN_SUFFIX, render_prompt_tokens
from rlvr_train.train import TrainConfig, _loss_fn_config


def test_eos_terminated_rollout_alignment():
    prompt = [10, 11, 12]
    completion = [20, 21, 22, 99]
    logprobs = [-0.5, -1.2, -0.3, -0.1]

    datum = build_rl_datum(prompt, completion, logprobs, advantage=1.0)

    assert datum.model_input.to_ints() == [10, 11, 12, 20, 21, 22]
    assert datum.loss_fn_inputs["target_tokens"].tolist() == [11, 12, 20, 21, 22, 99]
    assert datum.loss_fn_inputs["advantages"].tolist() == pytest.approx(
        [0.0, 0.0, 1.0, 1.0, 1.0, 1.0]
    )
    assert datum.loss_fn_inputs["logprobs"].tolist() == pytest.approx(
        [0.0, 0.0, -0.5, -1.2, -0.3, -0.1]
    )
    assert datum.loss_fn_inputs["mask"].tolist() == pytest.approx(
        [0.0, 0.0, 1.0, 1.0, 1.0, 1.0]
    )


def test_truncated_rollout_without_eos():
    prompt = [10, 11, 12]
    completion = [20, 21, 22]
    logprobs = [-0.4, -0.8, -1.5]

    datum = build_rl_datum(prompt, completion, logprobs, advantage=-1.0)

    assert datum.model_input.to_ints() == [10, 11, 12, 20, 21]
    assert datum.loss_fn_inputs["target_tokens"].tolist() == [11, 12, 20, 21, 22]
    assert datum.loss_fn_inputs["advantages"].tolist() == pytest.approx(
        [0.0, 0.0, -1.0, -1.0, -1.0]
    )
    assert datum.loss_fn_inputs["logprobs"].tolist() == pytest.approx(
        [0.0, 0.0, -0.4, -0.8, -1.5]
    )
    assert datum.loss_fn_inputs["mask"].tolist() == pytest.approx([0.0, 0.0, 1.0, 1.0, 1.0])

    sl = completion_slice(len(prompt))
    assert datum.loss_fn_inputs["target_tokens"].tolist()[sl] == completion
    assert datum.loss_fn_inputs["logprobs"].tolist()[sl] == pytest.approx(logprobs)


def test_single_token_prompt_has_no_prompt_targets():
    datum = build_rl_datum([10], [20, 21], [-0.2, -0.9], advantage=0.5)

    assert datum.model_input.to_ints() == [10, 20]
    assert datum.loss_fn_inputs["target_tokens"].tolist() == [20, 21]
    assert datum.loss_fn_inputs["advantages"].tolist() == pytest.approx([0.5, 0.5])
    assert datum.loss_fn_inputs["logprobs"].tolist() == pytest.approx([-0.2, -0.9])
    assert datum.loss_fn_inputs["mask"].tolist() == pytest.approx([1.0, 1.0])


def test_prompt_tokens_always_masked_even_with_large_advantage():
    datum = build_rl_datum([1, 2, 3, 4, 5], [100], [-2.0], advantage=3.87)

    advs = datum.loss_fn_inputs["advantages"].tolist()
    mask = datum.loss_fn_inputs["mask"].tolist()
    assert advs[:4] == [0.0, 0.0, 0.0, 0.0]
    assert mask[:4] == [0.0, 0.0, 0.0, 0.0]
    assert advs[4] == pytest.approx(3.87)
    assert mask[4] == pytest.approx(1.0)


def test_datum_validation_errors():
    with pytest.raises(ValueError):
        build_rl_datum([], [20], [-0.1], 1.0)
    with pytest.raises(ValueError):
        build_rl_datum([10], [], [], 1.0)
    with pytest.raises(ValueError):
        build_rl_datum([10, 11], [20, 21], [-0.1], 1.0)
    with pytest.raises(ValueError):
        completion_slice(0)


def test_render_prompt_tokens_appends_plan_suffix_without_mutating_row():
    captured = {}

    class _FakeTok:
        def apply_chat_template(self, messages, **kwargs):
            captured["messages"] = messages
            captured["kwargs"] = kwargs
            return [1, 2, 3]

    row = {"id": "t1", "messages": [{"role": "user", "content": "Solve X."}]}
    tokens = render_prompt_tokens(_FakeTok(), row)

    assert tokens == [1, 2, 3]
    assert row["messages"][0]["content"] == "Solve X."
    assert captured["messages"][0]["content"] == "Solve X." + PLAN_SUFFIX
    assert captured["kwargs"]["enable_thinking"] is False
    assert captured["kwargs"]["add_generation_prompt"] is True


def test_prepare_datum_for_native_gspo_maps_mask_to_sequence_ratio_mask():
    datum = build_rl_datum([10, 11, 12], [20, 21], [-0.5, -0.3], advantage=1.0)

    ppo_datum = prepare_datum_for_loss(datum, "ppo")
    assert "mask" not in ppo_datum.loss_fn_inputs
    assert "sequence_ratio_mask" not in ppo_datum.loss_fn_inputs

    gspo_datum = prepare_datum_for_loss(datum, "gspo")
    assert "mask" not in gspo_datum.loss_fn_inputs
    assert gspo_datum.loss_fn_inputs["sequence_ratio_mask"].tolist() == pytest.approx(
        [0.0, 0.0, 1.0, 1.0]
    )

    cfg = _loss_fn_config(TrainConfig(run_name="t", loss_fn="gspo", clip_low=3e-4, clip_high=4e-4))
    assert cfg == {"clip_low_threshold": pytest.approx(1.0 - 3e-4), "clip_high_threshold": pytest.approx(1.0 + 4e-4)}


def test_compute_is_metrics_logs_gspo_sequence_clip_stats():
    d_pos = build_rl_datum([10, 11], [20, 21], [-1.0, -1.0], advantage=1.0)
    d_neg = build_rl_datum([10, 11], [20, 21], [-1.0, -1.0], advantage=-1.0)
    # seq 0: mean log diff = +0.001 -> exp(0.001) > 1.0004 (clipped pos)
    # seq 1: mean log diff = -0.001 -> exp(-0.001) < 0.9997 (clipped neg)
    train_lps = [[0.0, -0.999, -0.999], [0.0, -1.001, -1.001]]
    m = compute_is_metrics([d_pos, d_neg], train_lps, loss_fn="gspo", clip_low=3e-4, clip_high=4e-4)
    assert m["gspo/seq_clip_frac"] == pytest.approx(1.0)
    assert m["gspo/seq_clip_pos_frac"] == pytest.approx(0.5)
    assert m["gspo/seq_clip_neg_frac"] == pytest.approx(0.5)
    assert m["gspo/seq_ratio_max"] > 1.0009
    assert m["gspo/seq_ratio_min"] < 0.9991
