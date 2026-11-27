"""Rule #0 token accounting and hard dollar budget guardrails for Tinker RLVR runs."""

from dataclasses import dataclass


class BudgetExceededError(RuntimeError):
    """Raised when cumulative estimated spend exceeds the configured budget cap."""


@dataclass(frozen=True)
class Pricing:
    """USD per 1M tokens for Tinker Qwen3-8B tiers (override via CLI if rates change)."""

    prefill_per_m: float = 0.40
    sample_per_m: float = 1.10
    train_per_m: float = 1.20


@dataclass
class BudgetTracker:
    """Tracks token volume and estimated USD spend across rollouts, training, ref scoring, and eval."""

    max_dollars: float
    pricing: Pricing = Pricing()

    prefill_tokens: int = 0
    sample_tokens: int = 0
    train_tokens: int = 0
    ref_tokens: int = 0
    eval_prefill_tokens: int = 0
    eval_sample_tokens: int = 0

    _step_cost_baseline: float = 0.0

    def __post_init__(self) -> None:
        if self.max_dollars <= 0.0:
            raise ValueError("max_dollars must be positive")

    def begin_step(self) -> None:
        self._step_cost_baseline = self.total_cost_usd

    def record_rollout(self, *, prompt_tokens: int, completion_tokens: int) -> None:
        self.prefill_tokens += prompt_tokens
        self.sample_tokens += completion_tokens

    def record_train(self, *, total_tokens: int) -> None:
        self.train_tokens += total_tokens

    def record_ref(self, *, total_tokens: int) -> None:
        self.ref_tokens += total_tokens

    def record_eval(self, *, prompt_tokens: int, completion_tokens: int) -> None:
        self.eval_prefill_tokens += prompt_tokens
        self.eval_sample_tokens += completion_tokens

    @property
    def total_cost_usd(self) -> float:
        all_prefill = self.prefill_tokens + self.ref_tokens + self.eval_prefill_tokens
        all_sample = self.sample_tokens + self.eval_sample_tokens
        return (
            (all_prefill / 1_000_000.0) * self.pricing.prefill_per_m
            + (all_sample / 1_000_000.0) * self.pricing.sample_per_m
            + (self.train_tokens / 1_000_000.0) * self.pricing.train_per_m
        )

    @property
    def step_cost_usd(self) -> float:
        return self.total_cost_usd - self._step_cost_baseline

    def check_budget(self) -> None:
        if self.total_cost_usd >= self.max_dollars:
            raise BudgetExceededError(
                f"Estimated spend ${self.total_cost_usd:.2f} reached cap ${self.max_dollars:.2f}"
            )

    def metrics(self) -> dict[str, float | int]:
        return {
            "cost/step_usd": self.step_cost_usd,
            "cost/cumulative_usd": self.total_cost_usd,
            "cost/prefill_tokens": self.prefill_tokens,
            "cost/sample_tokens": self.sample_tokens,
            "cost/train_tokens": self.train_tokens,
            "cost/ref_tokens": self.ref_tokens,
        }

    def format_status(self, step: int, num_steps: int) -> str:
        completed = step + 1
        projected = (self.total_cost_usd / completed) * num_steps
        return (
            f"cost step=${self.step_cost_usd:.3f} "
            f"cum=${self.total_cost_usd:.2f}/${self.max_dollars:.2f} "
            f"proj=${projected:.2f}"
        )
