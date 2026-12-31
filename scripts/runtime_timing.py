"""Write exact-candidate timing records for the installed-runtime job."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic_ns


def append(report, record):
    with report.open("a", encoding="utf-8") as output:
        output.write(json.dumps(record, sort_keys=True) + "\n")


def identity():
    return {
        "repository": os.environ["GITHUB_REPOSITORY"],
        "revision": os.environ["GITHUB_SHA"],
        "run_id": int(os.environ["GITHUB_RUN_ID"]),
        "attempt": int(os.environ["GITHUB_RUN_ATTEMPT"]),
        "job": os.environ["GITHUB_JOB"],
        "candidate_tree": os.environ["CANDIDATE_TREE"],
    }


def run(report, phase, label, command):
    source = identity()
    started = monotonic_ns()
    reason = None
    try:
        exit_code = subprocess.run(command, check=False).returncode
        duration = (monotonic_ns() - started) / 1e9
        outcome = "passed" if exit_code == 0 else "failed"
    except OSError as error:
        print(f"{label}: {error}", file=sys.stderr)
        exit_code = 127 if isinstance(error, FileNotFoundError) else 126
        duration = None
        outcome = "unavailable"
        reason = "Command not found." if exit_code == 127 else "Command could not start."
    try:
        append(report, {
            **source, "phase": phase, "name": label, "duration_seconds": duration,
            "outcome": outcome, "exit_code": exit_code, "reason": reason,
        })
    except OSError as error:
        print(f"::warning::Could not record runtime timing for {label}: {error}", file=sys.stderr)
    return exit_code if exit_code >= 0 else 128 - exit_code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("phase", choices=("build", "execution", "setup"))
    parser.add_argument("name")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.command:
        parser.error("a command is required")
    raise SystemExit(run(args.report, args.phase, args.name, args.command))


if __name__ == "__main__":
    main()
