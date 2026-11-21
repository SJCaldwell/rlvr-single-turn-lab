"""Grade the TACO and KodCode tasks used for training and dev sets."""

import json
import sys
import tempfile
import time
from pathlib import Path

from worker import execute

SUITE_SECONDS = 2.0
MAX_CODE_CHARS = 120_000

def grade_pytest(task:dict, directory:Path) -> str:
    (directory / "test_solution.py").write_text(task["test"], encoding="utf-8")
    args = [
        "-m",
        "pytest",
        "-q",
        "-p",
        "no:cacheprovider",
        "--disable-warnings",
        "test_solution.py",
    ]
    status, output = execute(args, directory, SUITE_SECONDS)
    if status == "exit":
        return "tests"
    if status != "ok":
        return status
    return "pass" if b" passed" in output else "tests"

def grade_stdio(task:dict, directory: Path) -> str:
    deadline = time.monotonic() + SUITE_SECONDS
    for given, expected in zip(task["inputs"], task["outputs"], strict=True):
        remaining = deadline - time.monotonic()
        status, output = execute(["solution.py"], directory, remaining, given)
        if status != "ok":
            return status
        if output.decode("utf-8", errors="replace").split() != expected.split():
            return "wrong_answer"
    return "pass"

def grade_candidate(task: dict, code: str) -> str:
    if not code or len(code) > MAX_CODE_CHARS:
        return "invalid"
    try:
        compile(code, "solution.py", "exec")
    except (SyntaxError, ValueError, RecursionError):
        return "syntax"
    
    with tempfile.TemporaryDirectory(dir="/tmp") as temporary:
        directory = Path(temporary)
        directory.chmod(0o755)
        (directory / "solution.py").write_text(code, encoding="utf-8")
        if task["mode"] == "pytest":
            return grade_pytest(task, directory)
        if task["mode"] == "stdio":
            return grade_stdio(task, directory)
        raise ValueError(f"Unknown reward mode: {task['mode']!r}")

if __name__ == "__main__":
    for line in sys.stdin:
        request = json.loads(line)
        statuses = [grade_candidate(request["task"], code) for code in request["codes"]]
        print(json.dumps({"statuses": statuses}), flush=True)
