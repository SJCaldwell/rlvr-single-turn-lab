"""Host-side grading. Each Docker worker processes a shard of the batch."""

import json
import re
import subprocess
from collections import defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Literal
from uuid import uuid4

Judge = Literal["reward", "livecodebench"]
REWARD_IMAGE = "rlvr-reward-judge:dev"
LIVECODEBENCH_IMAGE = "rlvr-livecodebench-judge:dev"
VERDICTS = {"pass", "invalid", "syntax", "tests", "wrong_answer", "exit", "timeout"}
PYTHON_FENCE = re.compile(
    r"^\s*```(?:python3?|py)?[ \t]*\r?\n(.*?)^\s*```[ \t]*$",
    re.MULTILINE | re.DOTALL | re.IGNORECASE,
)

class JudgeError(RuntimeError):
    """The grader failed to return a valid result for a batch."""

@dataclass(frozen=True)
class Grade:
    id: str
    sample: int
    reward: int
    status: str
    finish: str
    tokens: int | None

def extract_code(text:str, judge: Judge = "reward") -> str:
    if judge == "livecodebench":
        # match the generic upstream extractor.
        lines = text.split("\n")
        fences = [index for index, line in enumerate(lines) if "```" in line]
        return "\n".join(lines[fences[-2] + 1 : fences[-1]]) if len(fences) >=2 else ""
    
    blocks = PYTHON_FENCE.findall(text)
    return (blocks[-1] if blocks else text).strip()


def _worker_task(task: Mapping[str, Any], judge: Judge) -> dict[str, Any]:
    if judge == "livecodebench":
        return {"sample": task["sample"]}
    if task["mode"] == "pytest":
        return {"mode": "pytest", "test": task["test"]}
    if task["mode"] == "stdio":
        return {"mode": "stdio", "inputs": task["inputs"], "outputs": task["outputs"]}
    raise ValueError(f"Unknown reward mode for {task['id']}: {task['mode']!r}")

def _run_worker(requests: list[dict[str, Any]], judge: Judge, image: str) -> list[list[str]]:
    external = judge == "livecodebench"
    memory, scratch = ("768m", "128m") if external else ("512m", "32m")
    name = f"rlvr-judge-{uuid4().hex}"
    command = [
        "docker",
        "run",
        "--rm",
        "-i",
        "--name",
        name,
        "--network",
        "none",
        "--read-only",
        "--cap-drop",
        "ALL",
        "--cap-add",
        "SETUID",
        "--cap-add",
        "SETGID",
        "--cap-add",
        "KILL",
        "--security-opt",
        "no-new-privileges",
        "--pids-limit",
        "32",
        "--memory",
        memory,
        "--cpus",
        "1",
        "--tmpfs",
        f"/tmp:rw,nosuid,nodev,noexec,size={scratch}",
        image,
    ]
    request_text = "".join(json.dumps(request) + "\n" for request in requests)
    candidates = sum(len(request["codes"]) for request in requests)
    worker_timeout = 60 + (31 if external else 3) * candidates
    try:
        process = subprocess.run(
            command,
            input=request_text,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=worker_timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        try:
            subprocess.run(
                ["docker", "rm", "-f", name],
                capture_output=True,
                timeout=10,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            raise JudgeError(f"Docker worker timed out and cleanup failed for {name}") from error
        raise JudgeError(f"Docker worker exceeded {worker_timeout}s") from error
    except OSError as error:
        raise JudgeError(f"Could not launch Docker judge: {error}") from error

    if process.returncode:
        detail = process.stderr.strip()[-1000:]
        raise JudgeError(f"Docker worker exited with {process.returncode}: {detail}")
    lines = process.stdout.splitlines()
    if len(lines) != len(requests):
        raise JudgeError("Docker worker returned the wrong number of replies")

    verdicts = []
    for request, line in zip(requests, lines, strict=True):
        try:
            statuses = json.loads(line)["statuses"]
        except (ValueError, KeyError, TypeError) as error:
            raise JudgeError(f"Bad judge reply for {request['id']}") from error
        if (
            not isinstance(statuses, list)
            or len(statuses) != len(request["codes"])
            or any(not isinstance(status, str) or status not in VERDICTS for status in statuses)
        ):
            raise JudgeError(f"Invalid verdicts for {request['id']}")
        verdicts.append(statuses)
    return verdicts

def grade_batch(
    tasks: Mapping[str, Mapping[str, Any]],
    completions: Sequence[Mapping[str, Any]],
    *,
    judge: Judge = "reward",
    image: str | None = None,
    workers: int = 8,
) -> list[Grade]:
    """Return one verdict per completion, matching order of input"""
    if judge not in ("reward", "livecodebench"):
        raise ValueError(f"Unknown judge: {judge!r}")
    if workers < 1:
        raise ValueError("workers must be at least 1")
    
    image = image or (LIVECODEBENCH_IMAGE if judge == "livecodebench" else REWARD_IMAGE)
    pending: dict[str, list[int]] = defaultdict(list)
    statuses = ["length"] * len(completions)
    for index, completion in enumerate(completions):
        task_id = completion["id"]
        if task_id not in tasks:
            raise ValueError(f"Completion refers to an unknown task: {task_id}")
        if completion["finish"] != "length":
            pending[task_id].append(index)
    
    task_ids = list(pending)
    worker_count = min(workers, len(task_ids))
    shards = [task_ids[index::worker_count] for index in range(worker_count)]

    def grade_shard(shard: list[str]) -> list[list[str]]:
        requests = [
            {
                "id": task_id,
                "task": _worker_task(tasks[task_id], judge),
                "codes": [extract_code(completions[i]["text"], judge) for i in pending[task_id]],
            }
            for task_id in shard
        ]
        return _run_worker(requests, judge, image)
    

    if shards:
        with ThreadPoolExecutor(max_workers=worker_count) as pool:
            for shard, replies in zip(shards, pool.map(grade_shard, shards), strict=True):
                for task_id, reply in zip(shard, replies, strict=True):
                    for index, status in zip(pending[task_id], reply, strict=True):
                        statuses[index] = status

    return [
        Grade(
            id=completion["id"],
            sample=completion["sample"],
            reward=int(status == "pass"),
            status=status,
            finish=completion["finish"],
            tokens=completion.get("tokens"),
        )
        for completion, status in zip(completions, statuses, strict=True)
    ]
