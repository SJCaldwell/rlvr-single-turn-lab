"""Scratch async RLVR training loop on Tinker primitives with Flight Instruments and budget guardrails."""

import argparse
import asyncio
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import time
from typing import Any

import tinker

from rlvr_eval.data import load_rows
from rlvr_eval.grading import Grade, grade_batch
from rlvr_train.advantages import LengthNorm, compute_batch_advantages, scale_advantages_for_length
from rlvr_train.budget import BudgetTracker, Pricing
from rlvr_train.custom_loss import (
    attach_ref_logprobs,
    make_gspo_custom_loss,
    make_k3_kl_custom_loss,
)
from rlvr_train.datum import build_rl_datum, prepare_datum_for_loss
from rlvr_train.eval_hook import EvalResult, run_heldout_eval
from rlvr_train.importance_sampling import compute_is_metrics, extract_training_logprobs
from rlvr_train.kl import apply_k1_kl_penalty, compute_kl_metrics, compute_ref_logprobs
from rlvr_train.prompts import PLAN_SUFFIX, render_prompt_tokens
from rlvr_train.reward_hack import (
    REWARD_HACK_MODES,
    apply_reward_hack,
    compute_verdict_and_code_metrics,
)
from rlvr_train.telemetry import FlightInstruments, compute_rollout_metrics

DEFAULT_MODEL = "Qwen/Qwen3-8B"


@dataclass(frozen=True)
class TrainConfig:
    run_name: str
    output_dir: Path = Path("experiments")
    base_model: str = DEFAULT_MODEL
    seed: int = 20261120

    # LoRA Without Regret defaults: all linear layers (MLP + attn + unembed) & ~10x FullFT RL LR.
    lora_rank: int = 32
    train_mlp: bool = True
    train_attn: bool = True
    train_unembed: bool = True
    learning_rate: float = 2e-5
    beta1: float = 0.9
    beta2: float = 0.95
    adam_eps: float = 1e-8
    grad_clip_norm: float = 1.0

    # Rollout & batch settings (strictly on-policy T=1.0, top_p=1.0, top_k=-1 for training)
    num_steps: int = 100
    batch_size: int = 16
    group_size: int = 16
    max_tokens: int = 2048
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    prompt_suffix: str = PLAN_SUFFIX
    enable_thinking: bool = False

    # RL objective & ablation knobs
    loss_fn: str = "ppo"
    clip_low: float = 0.2
    clip_high: float = 0.2
    normalize_by_std: bool = True
    length_norm: LengthNorm = "token"
    drop_zero_variance_groups: bool = True
    dynamic_sampling: bool = False
    max_prompts_per_step: int = 0  # 0 -> defaults to 3 * batch_size when dynamic_sampling=True
    kl_beta: float = 0.0
    kl_estimator: str = "k1"
    staleness_lag: int = 0
    num_substeps: int = 1
    reward_hack: str = "none"

    # Async eval (pinned to Week 1 frozen baseline sampling settings), checkpoints & budget guardrails
    eval_every: int = 25
    eval_samples: int = 16
    eval_temperature: float = 0.8
    eval_top_p: float = 0.95
    eval_top_k: int = 20
    eval_seed: int = 20261220
    checkpoint_every: int = 25
    max_dollars: float = 80.0

    # Concurrency & logging
    sample_concurrency: int = 16
    ref_concurrency: int = 32
    judge_workers: int = 8
    wandb_project: str = "rlvr-single-turn-lab"
    wandb_enabled: bool = True


class PromptCycle:
    """Deterministic seeded prompt stream that reshuffles cleanly across epochs."""

    def __init__(self, rows: Sequence[Mapping[str, Any]], seed: int) -> None:
        if not rows:
            raise ValueError("train_rows must be non-empty")
        self._rows = list(rows)
        self._rng = random.Random(seed)
        self._order: list[int] = []
        self._cursor = 0
        self._refill()

    def _refill(self) -> None:
        self._order = list(range(len(self._rows)))
        self._rng.shuffle(self._order)
        self._cursor = 0

    def next_batch(self, batch_size: int) -> list[Mapping[str, Any]]:
        batch: list[Mapping[str, Any]] = []
        while len(batch) < batch_size:
            if self._cursor >= len(self._order):
                self._refill()
            batch.append(self._rows[self._order[self._cursor]])
            self._cursor += 1
        return batch


def _loss_fn_config(config: TrainConfig) -> dict[str, float] | None:
    if config.loss_fn in ("ppo", "cispo", "gspo"):
        return {
            "clip_low_threshold": 1.0 - config.clip_low,
            "clip_high_threshold": 1.0 + config.clip_high,
        }
    return None


async def train_loop(
    config: TrainConfig,
    *,
    service_client: Any | None = None,
    train_rows: Sequence[Mapping[str, Any]] | None = None,
    dev_rows: Sequence[Mapping[str, Any]] | None = None,
    grader: Callable[..., list[Grade]] = grade_batch,
    pricing: Pricing = Pricing(),
) -> Path:
    """Run the async RLVR loop and return the run directory containing config, metrics, and samples."""
    if config.staleness_lag < 0:
        raise ValueError("staleness_lag must be non-negative")
    if config.num_substeps < 1:
        raise ValueError("num_substeps must be at least 1")

    run_dir = config.output_dir / config.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(
        json.dumps(asdict(config), indent=2, default=str) + "\n",
        encoding="utf-8",
    )

    wandb_run = None
    if config.wandb_enabled:
        import wandb

        wandb_run = wandb.init(
            project=config.wandb_project,
            name=config.run_name,
            config=asdict(config),
            dir=str(run_dir),
        )

    instruments = FlightInstruments(run_dir, wandb_run=wandb_run)
    budget = BudgetTracker(max_dollars=config.max_dollars, pricing=pricing)

    train_data = list(train_rows) if train_rows is not None else load_rows("train")
    eval_data = list(dev_rows) if dev_rows is not None else load_rows("dev")
    prompt_cycle = PromptCycle(train_data, seed=config.seed)

    service = service_client or tinker.ServiceClient(display_name=config.run_name)
    training_client = await service.create_lora_training_client(
        base_model=config.base_model,
        rank=config.lora_rank,
        seed=config.seed,
        train_mlp=config.train_mlp,
        train_attn=config.train_attn,
        train_unembed=config.train_unembed,
    )
    ref_sampling_client = await service.create_sampling_client(base_model=config.base_model)
    tokenizer = training_client.get_tokenizer()

    # Ring buffer of frozen SamplingClient snapshots for lag = 0, 1, 2, 4, 8 experiments.
    snapshot_queue: deque[tuple[int, Any]] = deque()
    pending_evals: list[asyncio.Task[EvalResult]] = []

    def launch_eval_if_due(step: int, frozen_client: Any, snapshot_cost_usd: float) -> None:
        if config.eval_every <= 0 or not eval_data:
            return
        if step % config.eval_every != 0 and step != config.num_steps:
            return

        async def _run_and_log() -> EvalResult:
            result = await run_heldout_eval(
                frozen_client,
                tokenizer,
                eval_data,
                step=step,
                num_samples=config.eval_samples,
                max_tokens=config.max_tokens,
                temperature=config.eval_temperature,
                top_p=config.eval_top_p,
                top_k=config.eval_top_k,
                seed=config.eval_seed,
                concurrency=config.sample_concurrency,
                judge_workers=config.judge_workers,
                prompt_suffix=config.prompt_suffix,
                enable_thinking=config.enable_thinking,
                grader=grader,
            )
            budget.record_eval(
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
            )
            eval_metrics = {**result.metrics, "eval/cumulative_usd": snapshot_cost_usd}
            instruments.log_eval_metrics(step, eval_metrics)
            instruments.log_eval_samples(step, result.sample_rows)
            p1 = result.metrics["eval/pass@1"]
            pk_key = f"eval/pass@{config.eval_samples}"
            pk_str = f" pass@{config.eval_samples}={result.metrics[pk_key]:.3f}" if pk_key in result.metrics else ""
            print(f"[eval step={step}] pass@1={p1:.3f}{pk_str}", flush=True)
            return result

        pending_evals.append(asyncio.create_task(_run_and_log()))

    sample_sem = asyncio.Semaphore(config.sample_concurrency)
    adam_params = tinker.AdamParams(
        learning_rate=config.learning_rate,
        beta1=config.beta1,
        beta2=config.beta2,
        eps=config.adam_eps,
        grad_clip_norm=config.grad_clip_norm,
    )
    if config.kl_estimator not in {"k1", "k3"}:
        raise ValueError(f"Unsupported kl_estimator: {config.kl_estimator!r}; expected 'k1' or 'k3'")
    if config.loss_fn in ("custom_gspo", "gspo") and config.kl_estimator == "k3" and config.kl_beta > 0.0:
        raise ValueError(f"{config.loss_fn} cannot currently be combined with differentiable kl_estimator='k3'")

    loss_cfg = _loss_fn_config(config)
    custom_loss_fn = (
        make_gspo_custom_loss(clip_low=config.clip_low, clip_high=config.clip_high)
        if config.loss_fn == "custom_gspo"
        else make_k3_kl_custom_loss(
            base_loss_fn=config.loss_fn,
            clip_low=config.clip_low,
            clip_high=config.clip_high,
            kl_beta=config.kl_beta,
        )
        if (config.kl_beta > 0.0 and config.kl_estimator == "k3")
        else None
    )

    try:
        for step in range(config.num_steps):
            t0 = time.monotonic()
            budget.check_budget()
            budget.begin_step()

            fresh_client = await training_client.save_weights_and_get_sampling_client(
                name=f"{config.run_name}-step-{step:05d}"
            )
            snapshot_queue.append((step, fresh_client))
            while len(snapshot_queue) > config.staleness_lag + 1:
                snapshot_queue.popleft()
            sampler_step, sampling_client = snapshot_queue[0]

            if step == 0:
                launch_eval_if_due(0, fresh_client, budget.total_cost_usd)

            # Omit `seed` when group_size > 1: Tinker reuses the same seed across all
            # sequences in a single `sample(num_samples=G)` call, collapsing group diversity.
            sampling_params = tinker.SamplingParams(
                temperature=config.temperature,
                top_p=config.top_p,
                top_k=config.top_k,
                max_tokens=config.max_tokens,
                seed=(config.seed + step) if config.group_size == 1 else None,
            )

            async def sample_group(row: Mapping[str, Any]) -> tuple[list[int], Any]:
                prompt_tokens = render_prompt_tokens(
                    tokenizer,
                    row,
                    prompt_suffix=config.prompt_suffix,
                    enable_thinking=config.enable_thinking,
                )
                async with sample_sem:
                    response = await sampling_client.sample(
                        prompt=tinker.ModelInput.from_ints(prompt_tokens),
                        num_samples=config.group_size,
                        sampling_params=sampling_params,
                    )
                return prompt_tokens, response

            max_prompts = (
                config.max_prompts_per_step
                if config.max_prompts_per_step > 0
                else (3 * config.batch_size if config.dynamic_sampling else config.batch_size)
            )
            if config.dynamic_sampling and max_prompts < config.batch_size:
                raise ValueError("max_prompts_per_step must be >= batch_size when dynamic_sampling=True")

            # Pre-filter accumulators track EVERY drawn prompt so W&B never goes blind to collapse/saturation.
            completion_lengths: list[int] = []
            stop_reasons: list[str] = []
            all_sampling_lps: list[list[float]] = []
            group_unique_fracs: list[float] = []
            all_reward_groups: list[list[float]] = []
            all_grades: list[Grade] = []
            all_completion_texts: list[str] = []

            kept_groups: list[tuple[list[int], Any, list[float]]] = []
            prompts_drawn = 0
            all_zeros_discarded = 0
            all_ones_discarded = 0

            while True:
                if config.dynamic_sampling:
                    needed = config.batch_size - len(kept_groups)
                    remaining_cap = max_prompts - prompts_drawn
                    if needed <= 0 or remaining_cap <= 0:
                        break
                    budget.check_budget()
                    chunk_size = min(needed, remaining_cap)
                else:
                    if prompts_drawn >= config.batch_size:
                        break
                    chunk_size = config.batch_size

                chunk_rows = prompt_cycle.next_batch(chunk_size)
                prompts_drawn += len(chunk_rows)
                sampled_chunk = await asyncio.gather(*(sample_group(row) for row in chunk_rows))

                chunk_completions: list[dict[str, Any]] = []
                for row, (prompt_tokens, response) in zip(chunk_rows, sampled_chunk, strict=True):
                    group_comp_tokens = 0
                    group_texts: list[str] = []
                    for idx, seq in enumerate(response.sequences):
                        toks = list(seq.tokens)
                        lps = [float(lp) for lp in seq.logprobs]
                        text = tokenizer.decode(toks, skip_special_tokens=True)
                        group_comp_tokens += len(toks)
                        group_texts.append(text)
                        completion_lengths.append(len(toks))
                        stop_reasons.append(seq.stop_reason)
                        all_sampling_lps.append(lps)
                        chunk_completions.append(
                            {
                                "id": row["id"],
                                "sample": idx,
                                "text": text,
                                "finish": seq.stop_reason,
                                "tokens": len(toks),
                            }
                        )
                    if group_texts:
                        group_unique_fracs.append(len(set(group_texts)) / len(group_texts))
                    budget.record_rollout(
                        prompt_tokens=len(prompt_tokens),
                        completion_tokens=group_comp_tokens,
                    )

                tasks = {row["id"]: row for row in chunk_rows}
                chunk_grades = await asyncio.to_thread(
                    grader, tasks, chunk_completions, judge="reward", workers=config.judge_workers
                )
                all_grades.extend(chunk_grades)
                all_completion_texts.extend(c["text"] for c in chunk_completions)

                chunk_rewards = apply_reward_hack(chunk_grades, mode=config.reward_hack)
                offset = 0
                for prompt_tokens, response in sampled_chunk:
                    g_size = len(response.sequences)
                    group_rewards = chunk_rewards[offset : offset + g_size]
                    offset += g_size
                    all_reward_groups.append(group_rewards)

                    is_informative = any(r != group_rewards[0] for r in group_rewards) if group_rewards else False
                    if config.dynamic_sampling:
                        if is_informative and len(kept_groups) < config.batch_size:
                            kept_groups.append((prompt_tokens, response, group_rewards))
                        elif not is_informative:
                            if all(r == 0.0 for r in group_rewards):
                                all_zeros_discarded += 1
                            elif all(r == 1.0 for r in group_rewards):
                                all_ones_discarded += 1
                    else:
                        if is_informative or not (config.drop_zero_variance_groups and config.kl_beta == 0.0):
                            kept_groups.append((prompt_tokens, response, group_rewards))
                        else:
                            if all(r == 0.0 for r in group_rewards):
                                all_zeros_discarded += 1
                            elif all(r == 1.0 for r in group_rewards):
                                all_ones_discarded += 1

            # Pre-filter batch metrics reflect ALL drawn prompts (true informative/all0/all1 rates).
            adv_batch = compute_batch_advantages(
                all_reward_groups,
                normalize_by_std=config.normalize_by_std,
            )
            kept_adv_groups = (
                compute_batch_advantages(
                    [grp[2] for grp in kept_groups],
                    normalize_by_std=config.normalize_by_std,
                ).advantages
                if kept_groups
                else []
            )

            selected_items: list[tuple[list[int], list[int], list[float], float]] = []
            for (prompt_tokens, response, _), group_advs in zip(
                kept_groups, kept_adv_groups, strict=True
            ):
                for seq, adv in zip(response.sequences, group_advs, strict=True):
                    toks = list(seq.tokens)
                    if not toks:
                        continue
                    lps = [float(lp) for lp in seq.logprobs]
                    selected_items.append((prompt_tokens, toks, lps, adv))

            scaled_advs = scale_advantages_for_length(
                [item[3] for item in selected_items],
                [len(item[1]) for item in selected_items],
                mode=config.length_norm,
                max_tokens=config.max_tokens,
            )
            datums = [
                build_rl_datum(prompt_tokens, toks, lps, scaled_adv)
                for (prompt_tokens, toks, lps, _), scaled_adv in zip(
                    selected_items, scaled_advs, strict=True
                )
            ]

            total_selected_tokens = sum(len(item[1]) for item in selected_items)
            net_token_adv = (
                sum(scaled_adv * len(item[1]) for item, scaled_adv in zip(selected_items, scaled_advs, strict=True))
                / total_selected_tokens
                if total_selected_tokens
                else 0.0
            )

            step_metrics: dict[str, float | int] = {
                **adv_batch.metrics,
                **compute_rollout_metrics(completion_lengths, stop_reasons, all_sampling_lps),
                **compute_verdict_and_code_metrics(all_grades, all_completion_texts),
                "rollout/unique_frac": (
                    sum(group_unique_fracs) / len(group_unique_fracs) if group_unique_fracs else 0.0
                ),
                "batch/prompts_drawn": prompts_drawn,
                "batch/kept_groups": len(kept_groups),
                "batch/all_zeros_discarded": all_zeros_discarded,
                "batch/all_ones_discarded": all_ones_discarded,
                "batch/draw_cap_hit": int(config.dynamic_sampling and len(kept_groups) < config.batch_size),
                "advantage/net_token_weight": net_token_adv,
                "train/staleness_steps": step - sampler_step,
                "train/num_datums": len(datums),
            }

            if datums:
                ref_lps = await compute_ref_logprobs(
                    ref_sampling_client, datums, concurrency=config.ref_concurrency
                )
                ref_token_total = sum(d.model_input.length + 1 for d in datums)
                budget.record_ref(total_tokens=ref_token_total)

                sampling_lps_aligned = [d.loss_fn_inputs["logprobs"].tolist() for d in datums]
                step_metrics.update(compute_kl_metrics(datums, sampling_lps_aligned, ref_lps))

                if config.kl_beta > 0.0 and config.kl_estimator == "k1":
                    train_datums = apply_k1_kl_penalty(
                        datums, sampling_lps_aligned, ref_lps, config.kl_beta
                    )
                elif config.kl_beta > 0.0 and config.kl_estimator == "k3":
                    train_datums = attach_ref_logprobs(datums, ref_lps)
                else:
                    train_datums = datums

                # Multi-minibatch substeps (PPO/DAPO style): minibatch 0 is on-policy;
                # subsequent minibatches in the same batch exercise IS ratios and clipping.
                substeps = min(config.num_substeps, len(train_datums))
                if substeps > 1:
                    ordered = list(train_datums)
                    random.Random(config.seed + step).shuffle(ordered)
                else:
                    ordered = train_datums

                all_mb_datums: list[tinker.Datum] = []
                all_mb_train_lps: list[list[float]] = []
                custom_metrics_acc: dict[str, list[float]] = {}
                for mb_idx in range(substeps):
                    start = (mb_idx * len(ordered)) // substeps
                    end = ((mb_idx + 1) * len(ordered)) // substeps
                    mb = ordered[start:end]
                    if not mb:
                        continue
                    if custom_loss_fn is not None:
                        fwd_bwd_result = await training_client.forward_backward_custom(
                            mb, custom_loss_fn
                        )
                        for k, v in (getattr(fwd_bwd_result, "metrics", None) or {}).items():
                            custom_metrics_acc.setdefault(k, []).append(float(v))
                    else:
                        fwd_bwd_result = await training_client.forward_backward(
                            [prepare_datum_for_loss(d, config.loss_fn) for d in mb],
                            loss_fn=config.loss_fn,
                            loss_fn_config=loss_cfg,
                        )
                        for k, v in (getattr(fwd_bwd_result, "metrics", None) or {}).items():
                            custom_metrics_acc.setdefault(f"tinker/{k}", []).append(float(v))
                    await training_client.optim_step(adam_params=adam_params)
                    all_mb_datums.extend(mb)
                    if getattr(fwd_bwd_result, "loss_fn_outputs", None):
                        all_mb_train_lps.extend(extract_training_logprobs(fwd_bwd_result))

                budget.record_train(total_tokens=sum(d.model_input.length for d in all_mb_datums))
                if all_mb_train_lps:
                    step_metrics.update(
                        compute_is_metrics(
                            all_mb_datums,
                            all_mb_train_lps,
                            loss_fn=config.loss_fn,
                            clip_low=config.clip_low,
                            clip_high=config.clip_high,
                        )
                    )
                for k, vals in custom_metrics_acc.items():
                    step_metrics[k] = sum(vals) / len(vals)

            step_metrics["time/step_sec"] = time.monotonic() - t0
            step_metrics.update(budget.metrics())
            instruments.log_metrics(step, step_metrics)

            hack_str = (
                f"to={step_metrics['verdict/timeout_frac']:.2f} "
                f"wa={step_metrics['verdict/wrong_answer_frac']:.2f} "
                f"pass={step_metrics['verdict/pass_frac']:.2f} "
                f"loc={step_metrics['code/loc_mean']:.1f} "
                if config.reward_hack != "none"
                else ""
            )
            gspo_str = (
                f"gspo_clip={step_metrics.get('gspo/seq_clip_frac', 0.0):.3f} "
                if config.loss_fn in ("gspo", "custom_gspo")
                else ""
            )
            print(
                f"[step {step + 1}/{config.num_steps}] "
                f"reward={step_metrics['reward/mean']:.3f} "
                f"{hack_str}"
                f"{gspo_str}"
                f"inf={step_metrics['batch/frac_informative_groups']:.2f} "
                f"uniq={step_metrics['rollout/unique_frac']:.2f} "
                f"ent={step_metrics['policy/entropy_proxy']:.3f} "
                f"len_p95={step_metrics['length/p95']:.0f} "
                f"k1={step_metrics.get('kl/k1_mean', 0.0):.4f} "
                f"k3={step_metrics.get('kl/k3_mean', 0.0):.4f} "
                f"is_max={step_metrics.get('is_ratio/max', 1.0):.2f} "
                f"| {budget.format_status(step, config.num_steps)}",
                flush=True,
            )

            next_step = step + 1
            if config.checkpoint_every > 0 and next_step % config.checkpoint_every == 0:
                await training_client.save_state(name=f"{config.run_name}-ckpt-{next_step:05d}")

            if config.eval_every > 0 and (
                next_step % config.eval_every == 0 or next_step == config.num_steps
            ):
                eval_snapshot = await training_client.save_weights_and_get_sampling_client(
                    name=f"{config.run_name}-eval-{next_step:05d}"
                )
                launch_eval_if_due(next_step, eval_snapshot, budget.total_cost_usd)

        if pending_evals:
            await asyncio.gather(*pending_evals)
    finally:
        for task in pending_evals:
            if not task.done():
                task.cancel()
        if wandb_run is not None:
            wandb_run.finish()

    return run_dir


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("experiments"))
    parser.add_argument("--base-model", default=DEFAULT_MODEL)
    parser.add_argument("--seed", type=int, default=20261120)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--num-steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--group-size", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=-1)
    parser.add_argument("--loss-fn", default="ppo")
    parser.add_argument("--clip-low", type=float, default=0.2)
    parser.add_argument("--clip-high", type=float, default=0.2)
    parser.add_argument("--no-std-norm", action="store_true")
    parser.add_argument("--length-norm", choices=("token", "sequence", "constant"), default="token")
    parser.add_argument("--keep-zero-var-groups", action="store_true")
    parser.add_argument("--dynamic-sampling", action="store_true")
    parser.add_argument("--max-prompts-per-step", type=int, default=0)
    parser.add_argument("--kl-beta", type=float, default=0.0)
    parser.add_argument("--kl-estimator", choices=("k1", "k3"), default="k1")
    parser.add_argument("--staleness-lag", type=int, default=0)
    parser.add_argument("--num-substeps", type=int, default=1)
    parser.add_argument("--reward-hack", choices=REWARD_HACK_MODES, default="none")
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--max-dollars", type=float, default=80.0)
    parser.add_argument("--no-wandb", action="store_true")
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    config = TrainConfig(
        run_name=args.run_name,
        output_dir=args.output_dir,
        base_model=args.base_model,
        seed=args.seed,
        lora_rank=args.lora_rank,
        learning_rate=args.lr,
        num_steps=args.num_steps,
        batch_size=args.batch_size,
        group_size=args.group_size,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        loss_fn=args.loss_fn,
        clip_low=args.clip_low,
        clip_high=args.clip_high,
        normalize_by_std=not args.no_std_norm,
        length_norm=args.length_norm,
        drop_zero_variance_groups=not args.keep_zero_var_groups,
        dynamic_sampling=args.dynamic_sampling,
        max_prompts_per_step=args.max_prompts_per_step,
        kl_beta=args.kl_beta,
        kl_estimator=args.kl_estimator,
        staleness_lag=args.staleness_lag,
        num_substeps=args.num_substeps,
        reward_hack=args.reward_hack,
        eval_every=args.eval_every,
        checkpoint_every=args.checkpoint_every,
        max_dollars=args.max_dollars,
        wandb_enabled=not args.no_wandb,
    )
    asyncio.run(train_loop(config))


if __name__ == "__main__":
    main()
