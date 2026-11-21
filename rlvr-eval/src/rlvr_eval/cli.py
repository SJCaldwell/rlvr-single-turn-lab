"""Grade a saved JSONL of completions against a frozen split."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .data import load_livecodebench_tasks, load_rows
from .grading import grade_batch
from .metrics import summarize


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("train", "dev", "test"))
    parser.add_argument("completions", type=Path)
    parser.add_argument("grades", type=Path)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--k", type=int, nargs="+", default=[1, 16])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--image", help="Optional Docker tag, image ID, or registry digest")
    parser.add_argument("--lcb-test-file", type=Path, help="Local copy of pinned test6.jsonl")
    args = parser.parse_args()
    if args.grades.exists():
        parser.error(f"Output file already exists: {args.grades}")
    if not 1 <= min(args.k) <= max(args.k) <= args.samples:
        parser.error("--k values must be between 1 and --samples")
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.lcb_test_file and args.split != "test":
        parser.error("--lcb-test-file applies to the test split")

    rows = load_rows(args.split)
    if args.split == "test":
        tasks = load_livecodebench_tasks(rows, test_file=args.lcb_test_file)
        judge = "livecodebench"
    else:
        tasks = {row["id"]: row for row in rows}
        judge = "reward"

    with args.completions.open(encoding="utf-8") as source:
        completions = [json.loads(line) for line in source if line.strip()]
    grades = grade_batch(tasks, completions, judge=judge, image=args.image, workers=args.workers)
    strata = {task_id: task["stratum"] for task_id, task in tasks.items()}
    report = summarize(grades, strata, samples=args.samples, ks=args.k)

    with args.grades.open("x", encoding="utf-8") as out:
        for grade in grades:
            out.write(json.dumps(asdict(grade)) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
