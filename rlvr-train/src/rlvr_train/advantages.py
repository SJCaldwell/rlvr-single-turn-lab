"""Group-relative advantage computation and batch efficiency diagnostics."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import sqrt


@dataclass(frozen=True)
class AdvantageBatch:
    """Per-group advantages alongside batch-level reward and efficiency metrics."""

    advantages: list[list[float]]
    informative_mask: list[bool]
    metrics: dict[str, float]


def compute_group_advantages(
    rewards: Sequence[float],
    *,
    normalize_by_std: bool = True,
    eps: float = 1e-8,
) -> list[float]:
    """Compute centered (and optionally std-normalized) GRPO advantages for one prompt group."""
    if not rewards:
        raise ValueError("reward group must be non-empty")
    if eps < 0:
        raise ValueError("eps must be non-negative")

    n = len(rewards)
    mean = sum(rewards) / n
    centered = [r - mean for r in rewards]

    if all(diff == 0.0 for diff in centered):
        return [0.0] * n

    if not normalize_by_std:
        return centered

    std = sqrt(sum(diff * diff for diff in centered) / n)
    denom = std + eps
    return [diff / denom for diff in centered]


def compute_batch_advantages(
    reward_groups: Sequence[Sequence[float]],
    *,
    normalize_by_std: bool = True,
    eps: float = 1e-8,
) -> AdvantageBatch:
    """Compute advantages and effective-batch-efficiency telemetry across prompt groups."""
    if not reward_groups:
        raise ValueError("reward_groups must be non-empty")

    advantages: list[list[float]] = []
    informative_mask: list[bool] = []
    all_rewards: list[float] = []
    all_zero_groups = 0
    all_one_groups = 0

    for group in reward_groups:
        group_advs = compute_group_advantages(
            group, normalize_by_std=normalize_by_std, eps=eps
        )
        advantages.append(group_advs)
        all_rewards.extend(group)

        is_all_zero = all(r == 0.0 for r in group)
        is_all_one = all(r == 1.0 for r in group)
        all_zero_groups += int(is_all_zero)
        all_one_groups += int(is_all_one)
        informative_mask.append(any(a != 0.0 for a in group_advs))

    num_groups = len(reward_groups)
    num_informative = sum(informative_mask)
    reward_mean = sum(all_rewards) / len(all_rewards)
    reward_var = sum((r - reward_mean) ** 2 for r in all_rewards) / len(all_rewards)

    metrics = {
        "reward/mean": reward_mean,
        "reward/std": sqrt(reward_var),
        "batch/frac_all_zero_groups": all_zero_groups / num_groups,
        "batch/frac_all_one_groups": all_one_groups / num_groups,
        "batch/frac_informative_groups": num_informative / num_groups,
    }
    return AdvantageBatch(
        advantages=advantages,
        informative_mask=informative_mask,
        metrics=metrics,
    )
