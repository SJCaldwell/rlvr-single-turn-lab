"""Async held-out evaluation hook computing pass@1, pass@16, and qualitative sample dumps."""

import asyncio
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import tinker

from rlvr_eval.grading import Grade, grade_batch
from rlvr_eval.metrics import summarize
from rlvr_train.prompts import PLAN_SUFFIX, render_prompt_tokens
from rlvr_train.telemetry import _quantile


@dataclass(frozen=True)
class EvalResult:
    step: int
    metrics: dict[str, float]
    sample_rows: list[dict[str, Any]]
    prompt_tokens: int = 0
    completion_tokens: int = 0


def _select_sample_rows(
    completions: Sequence[Mapping[str, Any]],
    grades: Sequence[Grade],
    *,
    num_samples_to_dump: int = 10,
) -> list[dict[str, Any]]:
    """Deterministically pick up to `num_samples_to_dump` sample-0 completions across distinct problems."""
    rows: list[dict[str, Any]] = []
    for comp, grade in zip(completions, grades, strict=True):
        if comp["sample"] != 0:
            continue
        rows.append(
            {
                "id": comp["id"],
                "sample": comp["sample"],
                "reward": grade.reward,
                "status": grade.status,
                "finish": comp["finish"],
                "tokens": comp["tokens"],
                "text": comp["text"],
            }
        )
        if len(rows) >= num_samples_to_dump:
            break
    return rows


async def run_heldout_eval(
    sampling_client: Any,
    tokenizer: Any,
    eval_rows: Sequence[Mapping[str, Any]],
    *,
    step: int,
    num_samples: int = 16,
    max_tokens: int = 1536,
    temperature: float = 0.8,
    top_p: float = 0.95,
    top_k: int = 20,
    seed: int = 20261220,
    concurrency: int = 16,
    judge_workers: int = 8,
    num_samples_to_dump: int = 10,
    prompt_suffix: str = PLAN_SUFFIX,
    enable_thinking: bool = False,
    grader: Callable[..., list[Grade]] = grade_batch,
) -> EvalResult:
    """Sample `num_samples` completions per held-out prompt, grade in a thread, and summarize."""
    if not eval_rows:
        raise ValueError("eval_rows must be non-empty")
    if num_samples < 1:
        raise ValueError("num_samples must be at least 1")

    # Do not pass `seed` to Tinker SamplingParams when num_samples > 1:
    # Tinker reuses the same seed for every sequence in the batch, producing identical copies.
    settings = tinker.SamplingParams(
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        max_tokens=max_tokens,
        seed=seed if num_samples == 1 else None,
    )
    semaphore = asyncio.Semaphore(concurrency)

    prompt_token_counts: list[int] = []

    async def sample_one(row: Mapping[str, Any]) -> list[dict[str, Any]]:
        prompt_tokens = render_prompt_tokens(
            tokenizer,
            row,
            prompt_suffix=prompt_suffix,
            enable_thinking=enable_thinking,
        )
        prompt_token_counts.append(len(prompt_tokens))
        async with semaphore:
            response = await sampling_client.sample(
                prompt=tinker.ModelInput.from_ints(prompt_tokens),
                num_samples=num_samples,
                sampling_params=settings,
            )
        return [
            {
                "id": row["id"],
                "sample": idx,
                "text": tokenizer.decode(seq.tokens, skip_special_tokens=True),
                "finish": seq.stop_reason,
                "tokens": len(seq.tokens),
            }
            for idx, seq in enumerate(response.sequences)
        ]

    nested = await asyncio.gather(*(sample_one(row) for row in eval_rows))
    completions = [comp for group in nested for comp in group]

    tasks = {row["id"]: row for row in eval_rows}
    grades = await asyncio.to_thread(
        grader, tasks, completions, judge="reward", workers=judge_workers
    )

    strata = {row["id"]: row.get("stratum", "dev") for row in eval_rows}
    ks = (1, num_samples) if num_samples > 1 else (1,)
    report = summarize(grades, strata, samples=num_samples, ks=ks)
    overall = report["all"]

    lengths = sorted(float(c["tokens"]) for c in completions)
    metrics: dict[str, float] = {
        "eval/pass@1": float(overall["pass@1"]),
        "eval/all_zero_fraction": float(overall["all_zero_fraction"]),
        "eval/all_one_fraction": float(overall["all_one_fraction"]),
        "eval/truncated_fraction": float(overall["truncated_fraction"]),
        "eval/length_mean": sum(lengths) / len(lengths),
        "eval/length_p50": _quantile(lengths, 0.50),
        "eval/length_p95": _quantile(lengths, 0.95),
    }
    if num_samples > 1:
        metrics[f"eval/pass@{num_samples}"] = float(overall[f"pass@{num_samples}"])

    sample_rows = _select_sample_rows(
        completions, grades, num_samples_to_dump=num_samples_to_dump
    )
    return EvalResult(
        step=step,
        metrics=metrics,
        sample_rows=sample_rows,
        prompt_tokens=sum(prompt_token_counts),
        completion_tokens=sum(int(c["tokens"]) for c in completions),
    )
