"""Propose and exercise affected runtime checks without weakening the full PR gate."""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import re
import shlex
import subprocess
import sys
from time import monotonic
import xml.etree.ElementTree as ET


PYTEST_FILE = re.compile(r"(?:tests/(?:[A-Za-z0-9_-]+/)*test_[A-Za-z0-9_-]+\.py|examples/hyperelastic/test_acceptance\.py)")
NATIVE_TEST = re.compile(r"tests/native_cases\.py::test_native\[([a-z0-9_-]+)\]")
NATIVE_MODULE = "tests/native_cases.py"
FULL = ("tests", "examples/hyperelastic/test_acceptance.py", NATIVE_MODULE)
# These independently exercised case names come from tests/native_cases.py.
LESSONS = {
    "step1": (
        "tests/discretization/test_step_one_grids.py",
        "tests/discretization/test_grid_out.py",
        "native_step_one_grids",
        "reference_step1_tutorial",
    ),
    "step2": (
        "tests/discretization/test_dof_support_points.py",
        "tests/discretization/test_sparsity_patterns.py",
        "tests/discretization/test_sparsity_csr.py",
        "native_dof_support_points",
        "native_sparsity",
        "reference_step2_runtime",
    ),
    "step3": ("tests/integration/test_step3_tutorial.py", "reference_poisson"),
    "step4": (
        "tests/integration/test_step4_tutorial.py",
        "tests/integration/test_hexahedral_runtime.py",
        "reference_step4_manual_runtime",
        "native_hexahedron",
    ),
    "step5": ("tests/integration/test_step5_tutorial.py", "native_grid_in", "native_grid_vtk"),
    "step6": (
        "tests/documentation/test_step6_manual.py",
        "tests/documentation/test_step6_extensions.py",
        "reference_step6_compact",
        "reference_step6_square",
        "reference_step6_trace",
        "reference_step6_runtime",
    ),
    "step9": ("tests/integration/test_step9_tutorial.py", "reference_step9_workstream"),
    "step11": ("tests/integration/test_step11_tutorial.py", "reference_step11_runtime"),
    "step12": ("tests/integration/test_step12_tutorial.py", "reference_step12_tutorial"),
    "step13": ("tests/integration/test_step13_tutorial.py", "reference_step13_tutorial"),
    "step7": ("tests/integration/test_step7_tutorial.py", "native_error_norms"),
    "step8": ("tests/integration/test_step8_tutorial.py", "reference_step8_runtime"),
}
FEATURES = {
    "runtime/python/dealii/kelly_estimator.py": (
        "tests/discretization/test_kelly_estimator.py",
        "native_kelly",
        *LESSONS["step6"],
        *LESSONS["step8"],
        *LESSONS["step13"],
        "reference_triangle_amr_runtime",
    ),
}
RUNTIME_INPUTS = ("compiler/", "runtime/", "tests/", "examples/")
SHARED_INPUTS = {
    "pytest.ini", "pyproject.toml", "conftest.py", "docker/Dockerfile",
    ".github/dependencies/pull-image.sh", ".github/pr_checks.py",
    ".github/pr_runtime_checks.py", ".github/workflows/pr.yml",
    ".github/workflows/runtime.yml", "scripts/native_test.py",
    "scripts/generate_api_reference.py", "scripts/dimension_capabilities.json",
    "docs/adaptive-contract.md", "docs/reference/python.md",
}


def runtime_input(path):
    return path in SHARED_INPUTS or path.startswith(RUNTIME_INPUTS)


def selectors_for_path(path):
    parts = PurePosixPath(path).parts
    if path in FEATURES:
        return FEATURES[path]
    if path.startswith("examples/") and len(parts) > 2 and parts[1] in LESSONS:
        return LESSONS[parts[1]]
    if path.startswith("tests/reference/") and len(parts) > 3 and parts[2] in LESSONS:
        return LESSONS[parts[2]]
    if PYTEST_FILE.fullmatch(path):
        return (path,)
    return ()


def runtime_plan(paths, *, runtime, candidate_files=None, conservative=False):
    if not runtime:
        return {"mode": "deselected", "selectors": [], "reason": "No runtime suite selected."}
    if conservative:
        return {"mode": "full", "selectors": [], "reason": "Shared or unmapped infrastructure changed."}
    inputs = sorted(path for path in set(paths) if runtime_input(path))
    selectors = set()
    for path in inputs:
        if candidate_files is not None and path not in candidate_files:
            return {"mode": "full", "selectors": [], "reason": f"Removed or replaced input {path}."}
        selected = selectors_for_path(path)
        if not selected:
            return {"mode": "full", "selectors": [], "reason": f"Shared or unmapped input {path}."}
        for item in selected:
            if PYTEST_FILE.fullmatch(item):
                if candidate_files is not None and item not in candidate_files:
                    return {"mode": "full", "selectors": [], "reason": f"Mapped test {item} is absent."}
                selectors.add(item)
            else:
                selectors.add(f"{NATIVE_MODULE}::test_native[{item}]")
    if len(selectors) > 64 or sum(map(len, selectors)) > 12_000:
        return {"mode": "full", "selectors": [], "reason": "The affected test set is too broad for a focused trial."}
    if selectors:
        return {
            "mode": "focused", "selectors": sorted(selectors),
            "reason": f"Mapped {len(inputs)} changed runtime input(s) to explicit test files or native cases.",
        }
    return {"mode": "full", "selectors": [], "reason": "No safe focused mapping for the selected runtime suite."}


def command(plan):
    selectors = plan["selectors"]
    if plan["mode"] == "full":
        if selectors:
            raise ValueError("A full plan must not contain a narrowed selector list")
        selectors = FULL
    elif plan["mode"] != "focused" or not selectors:
        raise ValueError("A focused plan must select at least one test")
    if not all(PYTEST_FILE.fullmatch(item) or NATIVE_TEST.fullmatch(item) for item in plan["selectors"]):
        raise ValueError("Unexpected selector in runtime trial")
    return [sys.executable, "-m", "pytest", "-q", *selectors]


def describe(plan):
    if plan["mode"] == "deselected":
        return plan["reason"]
    local = ["python", *command(plan)[1:]]
    return f"{plan['reason']}\n\n```sh\n{shlex.join(local)}\n```"


def reuse_key():
    """Fingerprint the already installed wheels, never a cross-run cache key."""
    toolchain = subprocess.check_output(
        [os.environ.get("CXX", "c++"), "-dumpfullversion"], text=True).strip()
    inputs = (os.environ["CANDIDATE_TREE"], sys.implementation.cache_tag,
              toolchain, platform.machine(), os.environ["BASE_IMAGE"])
    return hashlib.sha256("\0".join(inputs).encode()).hexdigest()


def run_trial(plan, report, *, timeout=360):
    report.unlink(missing_ok=True)
    arguments = command(plan)
    if plan["mode"] != "focused":
        raise ValueError("Only a focused plan may run as a trial")
    # These are the CMake directories already built and tested by the full job.
    # An individual native test should use the existing artifacts for its suite.
    for suite, directory in (
        ("assembly", "assembly"), ("action", "action"), ("linear", "linear"),
        ("reference", "reference"), ("runtime", "runtime"), ("jit-native", "conditional-consumer"),
        ("compiler-consumer", "compiler-consumer"),
        ("binding-pybind11", "probe-pybind11"), ("binding-nanobind", "probe-nanobind"),
    ):
        build = Path("build") / directory
        if (build / "CMakeCache.txt").is_file():
            arguments += ["--native-build-dir", f"{suite}={build}"]
    subprocess.run([*arguments, f"--junitxml={report}"], check=True, timeout=timeout)
    executed = sum(int(suite.attrib["tests"]) - int(suite.attrib.get("skipped", 0))
                   for suite in ET.parse(report).iter("testsuite"))
    if not executed:
        raise ValueError("The focused invocation unexpectedly executed no cases")
    return executed


def measure_trial(plan, report, *, timing=None, full_status=None):
    record = {
        "phase": "advisory",
        "name": "focused-runtime",
        "mode": plan["mode"],
        "reason": plan["reason"],
        "selectors": plan["selectors"],
        "full_exit_code": full_status,
        "duration_seconds": None,
        "executed_cases": None,
        "outcome": "skipped",
    }
    try:
        if plan["mode"] != "focused":
            print(f"Trial not run. {plan['reason']}")
            return

        record["outcome"] = "unavailable"
        try:
            fingerprint = reuse_key()
        except (OSError, subprocess.SubprocessError):
            record["reason"] = "Could not fingerprint the installed wheels."
            raise

        print(f"Trial wheel fingerprint: {fingerprint}", flush=True)
        started = monotonic()
        record["outcome"] = "failed"
        try:
            record["executed_cases"] = run_trial(plan, report)
        except subprocess.TimeoutExpired:
            record["outcome"] = "timed_out"
            raise
        finally:
            record["duration_seconds"] = monotonic() - started
        record["outcome"] = "passed"
        print(f"Focused trial passed {record['executed_cases']} pytest case(s) in "
              f"{record['duration_seconds']:.1f} s using the installed wheels.")
    finally:
        if timing:
            from scripts.runtime_timing import identity

            try:
                timing.write_text(json.dumps({**identity(), **record}, sort_keys=True) + "\n")
            except OSError as error:
                print(f"::warning::Could not record focused runtime timing: {error}", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--timing", type=Path)
    parser.add_argument("--full-status", type=int)
    args = parser.parse_args()
    if args.timing:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    plan = json.loads(os.environ["AFFECTED_RUNTIME_PLAN"])
    measure_trial(plan, args.report, timing=args.timing, full_status=args.full_status)


if __name__ == "__main__":
    main()
