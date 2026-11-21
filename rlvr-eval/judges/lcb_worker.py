"""Run a separate upstream verifier subprocess for each completion."""

import json
import sys
import tempfile
from pathlib import Path

from worker import execute

OUTER_SECONDS = 30
MAX_CODE_CHARS = 120_000


def grade_request(request: dict) -> list[str]:
    verdicts = []
    with tempfile.TemporaryDirectory(dir="/tmp") as temporary:
        directory = Path(temporary)
        directory.chmod(0o755)
        (directory / "sample.json").write_text(
            json.dumps(request["task"]["sample"]), encoding="utf-8"
        )
        for code in request["codes"]:
            if not code or len(code) > MAX_CODE_CHARS:
                verdicts.append("invalid")
                continue

            (directory / "solution.py").write_text(code, encoding="utf-8")
            args = ["/opt/run_lcb.py", "sample.json", "solution.py"]
            status, output = execute(args, directory, OUTER_SECONDS)
            if status == "ok":
                status = "pass" if output.endswith(b"LCB_VERDICT pass\n") else "tests"
            verdicts.append(status)
    return verdicts


if __name__ == "__main__":
    for line in sys.stdin:
        statuses = grade_request(json.loads(line))
        print(json.dumps({"statuses": statuses}), flush=True)
