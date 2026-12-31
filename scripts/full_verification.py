"""Capture full-suite outcomes and verify the exact release candidate on GitHub."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess


REPOSITORY = "dealii/py-dealii"
WORKFLOW = ".github/workflows/full-verification.yml"
GATE = "Require complete verification"
SUITES = ("candidate", "compiler", "runtime", "notebook", "notebook_generation", "dependencies", "docs")


def api(endpoint):
    return json.loads(subprocess.check_output(["gh", "api", f"repos/{REPOSITORY}/{endpoint}"]))


def verified_case_id(identifier):
    """Preserve readable IDs and hash parameters that cannot appear in public evidence."""
    from verification_evidence import safe_text

    try:
        safe_text(identifier)
        if len(identifier) <= 512:
            return identifier
    except ValueError:
        pass
    base = identifier.split("[", 1)[0]
    safe_text(base)
    return f"{base[:440]}[sha256-{sha256(identifier.encode()).hexdigest()}]"


def runtime_evidence(run, jobs, directory):
    from verification_evidence import (assemble, case_record, ingest_junit, junit_id, reason_text,
                                       step7_measurements)

    runtime_job = next((job for job in jobs if job["name"] == "runtime / runtime"), None)
    if runtime_job is None or not (directory / "runtime-inventory.json").exists():
        return None

    def read(name):
        return (directory / name).read_text().strip()

    version = reason_text(read("python.txt"), "Unavailable")
    compiler = reason_text(read("cxx.txt"), "Unavailable")
    image = read("dependency-image.txt").rsplit("@", 1)[-1]
    environment = {"id": "runtime-linux-amd64", "image_digest": image,
                   "toolchain": {"python": version, "cxx": compiler, "deal.II": "9.8.0",
                                 "architecture": read("architecture.txt")}}
    scope = {"kind": "complete", "selector": "full-verification"}
    evidence_run = {"repository": REPOSITORY, "revision": run["head_sha"], "id": run["id"],
                    "attempt": run["run_attempt"], "timestamp": run["run_started_at"], "scope": scope}
    context = {"run": evidence_run, "environment": environment, "suite": "runtime-pytest",
               "source": {"job_id": runtime_job["id"], "url": runtime_job["html_url"]},
               "cases": [{"id": verified_case_id(name)} for name in json.loads(read("runtime-inventory.json"))],
               "job_outcome": runtime_job.get("conclusion")}
    junit = directory / "runtime-pytest.xml"
    results = ingest_junit(context, [junit] if junit.is_file() else [],
                           identify=lambda case: verified_case_id(junit_id(case)))
    cases = results["cases"]
    measurements = []
    step6 = directory / "step6" / "comparison.json"
    step7 = directory / "step7.json"
    reports = (("poisson-full-reference", directory / "poisson.json"),
               ("step6-full-reference", step6), ("step7-full-reference", step7))
    for case_id, report in reports:
        passed = report.is_file() and runtime_job["conclusion"] == "success"
        cases.append(case_record(context, {"id": case_id, "suite": "native-reference"},
                                 "passed" if passed else "missing",
                                 None if passed else "No successful full comparison was reported",
                                 attempted=passed))
    if cases[-1]["outcome"] == "passed":
        approved = Path(__file__).resolve().parents[1] / "tests/reference/step7/v9.8.0.json"
        fragment = step7_measurements(context, "step7-full-reference", json.loads(step7.read_text()),
                                      json.loads(approved.read_text()))
        measurements = fragment["measurements"]
        cases[-1]["expected_measurements"] = sorted(row["name"] for row in measurements)
    return assemble(evidence_run, [environment], cases, measurements)


def capture(directory):
    run = json.loads((directory / "run.json").read_text())
    pages = json.loads((directory / "jobs.json").read_text())
    suites = {name: result["result"] for name, result in json.loads(os.environ["SUITE_RESULTS"]).items()}
    jobs = [job for page in pages for job in page["jobs"]]
    report = {"run": run, "jobs": jobs, "suites": suites}
    (directory / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"## Full verification · `{run['head_sha']}`\n")
    print("| Required suite | Result |\n| --- | --- |")
    for suite in SUITES:
        print(f"| {suite} | {suites.get(suite, 'missing')} |")
    evidence = runtime_evidence(run, jobs, Path("runtime-verification"))
    if evidence is not None:
        (directory / "runtime-evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
        totals = evidence["coverage"]["execution"]
        print(f"\nRuntime cases executed: {totals['executed']}/{totals['eligible']}.")
        skipped = [case for case in evidence["cases"] if case["outcome"] != "passed"]
        for case in skipped:
            print(f"- `{case['id']}`: {case['outcome']} ({case['reason']})")
    if set(suites) != set(SUITES) or any(result != "success" for result in suites.values()):
        raise ValueError("A required suite failed, was skipped, or is missing")
    if evidence is None or any(case["outcome"] != "passed" for case in evidence["cases"]):
        raise ValueError("The complete runtime inventory did not report all required results")


def verify_run(run, candidate, run_id):
    if (run.get("path") != WORKFLOW or run.get("event") not in {"schedule", "workflow_dispatch"}
            or run.get("repository", {}).get("full_name") != REPOSITORY):
        raise ValueError("Expected a complete suite run from the upstream repository")
    if run.get("id") != run_id or run.get("head_sha") != candidate:
        raise ValueError("The workflow run does not match the candidate commit")
    if run.get("status") != "completed" or run.get("conclusion") != "success":
        raise ValueError("The latest attempt has not completed successfully")
    return run["run_attempt"]


def verify_jobs(jobs):
    successful = {job["name"] for job in jobs if job.get("conclusion") == "success"}
    if GATE not in successful:
        raise ValueError("The complete verification gate did not pass")
    if any(not any(job == suite or job.startswith(f"{suite} / ") for job in successful) for suite in SUITES[1:]):
        raise ValueError("A required reusable suite is missing")
    for suite in ("notebook", "dependencies"):
        for architecture in ("amd64", "arm64"):
            prefix = f"{suite} / build ({architecture}, "
            if not any(job.startswith(prefix) for job in successful):
                raise ValueError(f"{suite} is missing the required {architecture} result")



def preflight(candidate, run_id):
    if not re.fullmatch(r"[a-f0-9]{40}", candidate):
        raise ValueError("Use the full commit SHA of the candidate")
    endpoint = f"actions/runs/{run_id}"
    attempt = verify_run(api(endpoint), candidate, run_id)
    verify_jobs(api(f"{endpoint}/attempts/{attempt}/jobs?per_page=100")["jobs"])
    artifacts = api(f"{endpoint}/artifacts?per_page=100")["artifacts"]
    present = {artifact["name"] for artifact in artifacts if not artifact["expired"]}
    required = {f"full-verification-{attempt}", f"full-runtime-{attempt}"}
    if not required <= present:
        raise ValueError("Required evidence is absent or expired for the latest attempt")
    if verify_run(api(endpoint), candidate, run_id) != attempt:
        raise ValueError("A new attempt started while checking the candidate")
    print(f"Verified {candidate} in run {run_id}, attempt {attempt}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    capture_parser = commands.add_parser("capture")
    capture_parser.add_argument("directory", type=Path)
    preflight_parser = commands.add_parser("preflight")
    preflight_parser.add_argument("candidate")
    preflight_parser.add_argument("run_id", type=int)
    args = parser.parse_args()
    try:
        if args.command == "capture":
            capture(args.directory)
        else:
            preflight(args.candidate, args.run_id)
    except (ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
