"""Compute pass@k and reward-group diagnostics from completed batches."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from math import comb

from .grading import Grade

def pass_at_k(samples:int, correct: int, k: int) -> float:
    if not (0 <= correct <= samples and 1 <= k <= samples):
        raise ValueError("pass@k needs 0 <= correct <= samples and 1 <= k <= samples")
    # a draw fails if all k samples come from incorrect completions
    return 1.0 - comb(samples - correct, k) / comb(samples, k)

def summarize(
    grades: Sequence[Grade],
    strata_by_id: Mapping[str, str],
    *,
    samples: int = 16,
    ks: Sequence[int] = (1, 16),
) -> dict[str, dict[str, int | float]]:
    """Weight each problem equally, overall and by stratum."""
    if not strata_by_id:
        raise ValueError("Expected at least one evaluated task")
    if samples < 1 or any(not 1 <= k <= samples for k in ks):
        raise ValueError("Every requested k must be between 1 and samples")

    by_task: dict[str, list[Grade]] = defaultdict(list)
    for grade in grades:
        by_task[grade.id].append(grade)
    if by_task.keys() != strata_by_id.keys():
        missing = sorted(strata_by_id.keys() - by_task.keys())
        unexpected = sorted(by_task.keys() - strata_by_id.keys())
        raise ValueError(f"Task coverage differs: missing={missing[:3]}, extra={unexpected[:3]}")

    by_group: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for task_id, stratum in strata_by_id.items():
        attempts = by_task[task_id]
        if len(attempts) != samples or {a.sample for a in attempts} != set(range(samples)):
            raise ValueError(f"{task_id} needs one sample at each index from 0 to {samples - 1}")

        counts = (sum(a.reward for a in attempts), sum(a.finish == "length" for a in attempts))
        by_group["all"].append(counts)
        by_group[stratum].append(counts)

    report: dict[str, dict[str, int | float]] = {}
    for group, counts in by_group.items():
        n = len(counts)
        report[group] = {
            "tasks": n,
            **{
                f"pass@{k}": sum(pass_at_k(samples, correct, k) for correct, _ in counts) / n
                for k in ks
            },
            "all_zero_fraction": sum(correct == 0 for correct, _ in counts) / n,
            "all_one_fraction": sum(correct == samples for correct, _ in counts) / n,
            "mixed_reward_fraction": sum(0 < correct < samples for correct, _ in counts) / n,
            "truncated_fraction": sum(truncated for _, truncated in counts) / (n * samples),
        }
    return report
