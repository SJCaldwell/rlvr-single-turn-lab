"""Adapt a single sandboxed call to the pinned LiveCodeBench verifier."""

import json
import sys
from pathlib import Path

from lcb_testing_util import run_test


def main() -> None:
    sample_file, solution_file = map(Path, sys.argv[1:])
    sample = json.loads(sample_file.read_text(encoding="utf-8"))
    code = solution_file.read_text(encoding="utf-8")
    results, _ = run_test(sample, test=code, debug=False, timeout=6)
    passed = bool(results) and all(result == 1 for result in results)
    print("LCB_VERDICT " + ("pass" if passed else "tests"))


if __name__ == "__main__":
    main()
