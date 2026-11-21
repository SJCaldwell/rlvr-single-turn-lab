"""Shared subprocess execution inside the judge containers."""

import os
import resource
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

def set_limits () -> None:
    file_limit = 2_000_000
    memory_limit = 384 * 1024 ** 2
    resource.setrlimit(resource.RLIMIT_FSIZE, (file_limit, file_limit))
    resource.setrlimit(resource.RLIMIT_AS, (memory_limit, memory_limit))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

def execute(
    args: list[str], directory: Path, timeout: float, input_text: str = ""
) -> tuple[str, bytes]:
    if timeout <= 0:
        return "timeout", b""
    
    #temporary files cap output growth without the pipe buffer blocking the child 
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        child = subprocess.Popen(
            [sys.executable, "-B", *args],
            cwd=directory,
            stdin=subprocess.PIPE,
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
            env={
                "PATH": "/usr/local/bin:/usr/bin:/bin",
                "LANG": "C.UTF-8",
                "OPENBLAS_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "1",
                "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
                "PYTHONHASHSEED": "0",
            },
            preexec_fn=set_limits,
            user=65534,
            group=65534,
            extra_groups=[],
        )
        try:
            child.communicate(input_text.encode("utf-8"), timeout=timeout)
            status = "ok" if child.returncode == 0 else "exit"
        except subprocess.TimeoutExpired:
            status = "timeout"
        finally:
            # clean up child processes left in the canidate's process group.
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()
        
        stdout.seek(0)
        return status, stdout.read()