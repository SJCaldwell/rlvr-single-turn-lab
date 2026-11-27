"""Rollout telemetry (length quantiles, truncation, entropy proxy) and W&B / JSONL Flight Instruments."""

from collections.abc import Mapping, Sequence
import json
from pathlib import Path
from typing import Any


def _quantile(sorted_values: Sequence[float], q: float) -> float:
    if not sorted_values:
        raise ValueError("sorted_values must be non-empty")
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = q * (len(sorted_values) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = pos - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def compute_rollout_metrics(
    completion_lengths: Sequence[int],
    stop_reasons: Sequence[str],
    sampling_logprobs: Sequence[Sequence[float]],
) -> dict[str, float]:
    """Compute length distribution, truncation rate, and token-level entropy proxy."""
    if not completion_lengths:
        raise ValueError("completion_lengths must be non-empty")
    if not (len(completion_lengths) == len(stop_reasons) == len(sampling_logprobs)):
        raise ValueError("completion_lengths, stop_reasons, and sampling_logprobs must align")

    sorted_lengths = sorted(float(length) for length in completion_lengths)
    n = len(sorted_lengths)
    truncated = sum(1 for reason in stop_reasons if reason == "length")

    total_neg_logprob = 0.0
    total_tokens = 0
    for lps in sampling_logprobs:
        for lp in lps:
            total_neg_logprob -= float(lp)
            total_tokens += 1

    if total_tokens == 0:
        raise ValueError("At least one completion token logprob is required for entropy_proxy")

    return {
        "length/mean": sum(sorted_lengths) / n,
        "length/p50": _quantile(sorted_lengths, 0.50),
        "length/p95": _quantile(sorted_lengths, 0.95),
        "length/truncation_rate": truncated / n,
        "policy/entropy_proxy": total_neg_logprob / total_tokens,
    }


class FlightInstruments:
    """Dual logger writing every step's metrics and eval samples to local JSONL and optionally W&B."""

    def __init__(
        self,
        run_dir: Path,
        *,
        wandb_run: Any | None = None,
    ) -> None:
        self.run_dir = run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self.wandb_run = wandb_run
        if self.wandb_run is not None:
            # Separate step metrics allow async background evals to log at their true checkpoint
            # step even after training has advanced to later steps (without W&B dropping them).
            self.wandb_run.define_metric("train/step")
            self.wandb_run.define_metric("*", step_metric="train/step")
            self.wandb_run.define_metric("eval/step")
            self.wandb_run.define_metric("eval/*", step_metric="eval/step")

    def log_metrics(self, step: int, metrics: Mapping[str, float | int]) -> None:
        record = {"step": step, **dict(metrics)}
        with self.metrics_path.open("a", encoding="utf-8") as out:
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
        if self.wandb_run is not None:
            self.wandb_run.log({"train/step": step, **dict(metrics)})

    def log_eval_metrics(self, step: int, metrics: Mapping[str, float | int]) -> None:
        record = {"step": step, **dict(metrics)}
        with self.metrics_path.open("a", encoding="utf-8") as out:
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
        if self.wandb_run is not None:
            self.wandb_run.log({"eval/step": step, **dict(metrics)})

    def log_eval_samples(self, step: int, rows: Sequence[Mapping[str, Any]]) -> Path:
        sample_path = self.run_dir / f"eval_samples_step_{step:05d}.jsonl"
        with sample_path.open("w", encoding="utf-8") as out:
            for row in rows:
                out.write(json.dumps(dict(row), ensure_ascii=False) + "\n")

        if self.wandb_run is not None and rows:
            import wandb

            columns = ["step", "id", "sample", "reward", "status", "finish", "tokens", "text"]
            table = wandb.Table(
                columns=columns,
                data=[[step, *(row.get(col) for col in columns[1:])] for row in rows],
            )
            self.wandb_run.log({"eval/step": step, "eval/samples": table})
        return sample_path
