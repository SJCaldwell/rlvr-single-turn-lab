"""Load the frozen Hub splits and recover LiveCodeBench verifier inputs."""

import base64
import json
import pickle
import zlib
from collections.abc import Iterable, Mapping
from hashlib import file_digest
from io import BytesIO
from pathlib import Path
from typing import Any

from datasets import load_dataset
from huggingface_hub import hf_hub_download

REWARD_REPO = "SJCaldwell/rl-lab-code-train-dev"
REWARD_REVISION = "0e518edc387339328acd344f79e3cf1f3c85442b"  # v1
HOLDOUT_REPO = "SJCaldwell/rl-lab-livecodebench-holdout"
HOLDOUT_REVISION = "1c723418a94542129fb6ca0346cb0cf3b40901ed"  # v1
UPSTREAM_REPO = "livecodebench/code_generation_lite"
UPSTREAM_REVISION = "0fe84c3912ea0c4d4a78037083943e8f0c4dd505"
UPSTREAM_TEST_SHA256 = "bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5"


def load_rows(split: str) -> list[dict[str, Any]]:
    """Load rows with prompts, plus reward tests on train and dev."""
    if split == "test":
        repo, revision = HOLDOUT_REPO, HOLDOUT_REVISION
    elif split in ("train", "dev"):
        repo, revision = REWARD_REPO, REWARD_REVISION
    else:
        raise ValueError(f"Unknown split: {split!r}")

    return load_dataset(repo, revision=revision, split=split, token=True).to_list()


def prompt_messages(row: Mapping[str, Any]) -> list[dict[str, str]]:
    if "messages" in row:
        return row["messages"]
    return [{"role": "user", "content": row["prompt"]}]


class _DataOnlyUnpickler(pickle.Unpickler):
    """LiveCodeBench wraps some test arrays as compressed JSON strings."""

    def find_class(self, module: str, name: str) -> Any:
        raise pickle.UnpicklingError("Expected test data without object construction")


def _decode_cases(encoded: str) -> list[dict[str, Any]]:
    if encoded.lstrip().startswith("["):
        return json.loads(encoded)
    packed = zlib.decompress(base64.b64decode(encoded, validate=True))
    plain = _DataOnlyUnpickler(BytesIO(packed)).load()
    if not isinstance(plain, str):
        raise ValueError("Expected a JSON string in the upstream test data")
    return json.loads(plain)


def load_livecodebench_tasks(
    rows: Iterable[Mapping[str, Any]], *, test_file: Path | None = None
) -> dict[str, dict[str, Any]]:
    """Join the published test manifest to the upstream public and private cases."""
    manifest = {(row["platform"], row["source_id"]): row for row in rows}
    if test_file is None:
        test_file = Path(
            hf_hub_download(
                UPSTREAM_REPO,
                filename="test6.jsonl",
                repo_type="dataset",
                revision=UPSTREAM_REVISION,
            )
        )
    else:
        with test_file.open("rb") as source:
            if file_digest(source, "sha256").hexdigest() != UPSTREAM_TEST_SHA256:
                raise ValueError("Local test6.jsonl does not match the pinned verifier cases")

    tasks = {}
    with test_file.open(encoding="utf-8") as source:
        for line in source:
            upstream = json.loads(line)
            row = manifest.get((upstream["platform"], upstream["question_id"]))
            if row is None:
                continue
            task_id = row["id"]
            cases = _decode_cases(upstream["public_test_cases"]) + _decode_cases(
                upstream["private_test_cases"]
            )
            payload = {
                "inputs": [case["input"] for case in cases],
                "outputs": [case["output"] for case in cases],
                "fn_name": json.loads(upstream["metadata"]).get("func_name"),
            }
            tasks[task_id] = {
                "id": task_id,
                "stratum": f"LiveCodeBench {row['difficulty']}",
                "sample": {"input_output": json.dumps(payload)},
            }

    expected = {row["id"] for row in manifest.values()}
    if tasks.keys() != expected:
        missing = sorted(expected - tasks.keys())
        raise ValueError(f"Upstream test file is missing {len(missing)} task(s): {missing[:3]}")
    return tasks
