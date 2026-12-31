"""Run a native test or reference command and retain its process evidence."""

from dataclasses import dataclass
import os
from pathlib import Path
import shlex
import signal
import subprocess
from time import monotonic


@dataclass(frozen=True)
class ProcessResult:
    command: tuple[str, ...]
    cwd: str
    status: str
    returncode: int | None
    duration_seconds: float
    stdout: str
    stderr: str

    @property
    def reproducer(self):
        return f"cd {shlex.quote(self.cwd)} && {shlex.join(self.command)}"

    def report(self):
        return (f"{self.status} (exit {self.returncode}, {self.duration_seconds:.3f}s)\n"
                f"Reproduce: {self.reproducer}\n"
                f"stdout:\n{self.stdout}\nstderr:\n{self.stderr}")


def run_process(argv, *, cwd, timeout):
    """Capture a command without a shell and distinguish timeout from exit."""

    command = tuple(os.fsdecode(argument) for argument in argv)
    cwd = str(Path(cwd).resolve())
    start = monotonic()
    try:
        process = subprocess.Popen(
            command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace", start_new_session=os.name == "posix",
        )
    except OSError as error:
        return ProcessResult(command, cwd, "unavailable", None, monotonic() - start, "", str(error))

    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except (subprocess.TimeoutExpired, KeyboardInterrupt) as error:
        # The CTest or CMake driver may have child processes sharing its pipes.
        if os.name == "posix":
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        else:
            process.kill()
        stdout, stderr = process.communicate()
        if isinstance(error, KeyboardInterrupt):
            raise
        return ProcessResult(command, cwd, "timeout", None, monotonic() - start, stdout, stderr)

    status = "passed" if process.returncode == 0 else "failed"
    return ProcessResult(command, cwd, status, process.returncode, monotonic() - start, stdout, stderr)
