"""Read verification results only from completed upstream main runs."""

import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory


REPOSITORY = "dealii/py-dealii"
WORKFLOW = ".github/workflows/full-verification.yml"
COVERAGE_WORKFLOW = ".github/workflows/coverage.yml"
COVERAGE_RUNS = "actions/workflows/coverage.yml/runs?branch=main&per_page=30"
COVERAGE_EVENTS = ("push", "workflow_dispatch")
GATE = "Require complete verification"
RUNTIME = "runtime / runtime"
SOURCE_EVENTS = ("schedule", "workflow_dispatch")
RUNS_BY_EVENT = {
    event: f"actions/runs?branch=main&event={event}&status=completed&per_page=30"
    for event in SOURCE_EVENTS
}


def trusted_main_run(run, workflow, events, *, completed=True):
    return (
        run.get("path") == workflow
        and run.get("event") in events
        and run.get("head_branch") == "main"
        and (run.get("repository") or {}).get("full_name") == REPOSITORY
        and (run.get("head_repository") or {}).get("full_name") == REPOSITORY
        and (not completed or run.get("status") == "completed")
        and re.fullmatch(r"[a-f0-9]{40}", run.get("head_sha", "")) is not None
        and isinstance(run.get("id"), int) and run["id"] > 0
        and isinstance(run.get("run_attempt"), int) and run["run_attempt"] > 0
    )


def upstream_verification(run):
    return trusted_main_run(run, WORKFLOW, SOURCE_EVENTS)


def upstream_coverage(run, *, completed=True):
    return trusted_main_run(run, COVERAGE_WORKFLOW, COVERAGE_EVENTS, completed=completed)


def coverage_plan(request, ancestor, revision):
    runs = [
        run for run in request(COVERAGE_RUNS)["workflow_runs"]
        if upstream_coverage(run, completed=False) and ancestor(run["head_sha"], revision)
    ]
    latest = max(runs, key=lambda run: run["id"], default=None)
    return {**run_identity(latest), "kind": "coverage"} if latest else None


def job_results(request, run):
    endpoint = f"actions/runs/{run['id']}/attempts/{run['run_attempt']}/jobs?per_page=100"
    return request(endpoint)["jobs"]


def run_identity(run):
    return {
        "id": run["id"], "attempt": run["run_attempt"], "revision": run["head_sha"],
        "conclusion": run["conclusion"],
    }


def plan(request, ancestor, revision):
    runs = [
        run for endpoint in RUNS_BY_EVENT.values() for run in request(endpoint)["workflow_runs"]
        if upstream_verification(run) and ancestor(run["head_sha"], revision)
    ]
    runs.sort(key=lambda run: (run["run_started_at"], run["id"]), reverse=True)
    if not runs:
        return []
    latest = runs[0]
    preferred = sorted(runs, key=lambda run: run["head_sha"] == revision, reverse=True)
    for run in preferred:
        if run["conclusion"] != "success":
            continue
        required = {f"full-verification-{run['run_attempt']}", f"full-runtime-{run['run_attempt']}"}
        available = {
            artifact["name"] for artifact in request(f"actions/runs/{run['id']}/artifacts")["artifacts"]
            if not artifact["expired"]
        }
        jobs = job_results(request, run)
        if required <= available and {GATE, RUNTIME} <= {
            job["name"] for job in jobs if job["conclusion"] == "success"
        }:
            return (
                ([{**run_identity(latest), "has_evidence": False}] if run is not latest else [])
                + [{**run_identity(run), "has_evidence": True}]
            )
    return [{**run_identity(latest), "has_evidence": False}]


def validate_identity(run, identity):
    if not upstream_verification(run) or run_identity(run) != {key: value for key, value in identity.items() if key != "has_evidence"}:
        raise ValueError("Upstream verification attempt changed or is not trusted")


def download(run_id, name, directory):
    subprocess.run(["gh", "run", "download", str(run_id), "-R", REPOSITORY,
                    "-n", name, "-D", str(directory)], check=True)


def dashboard_workflow(run, jobs):
    return {
        **run_identity(run),
        "repository": REPOSITORY,
        "scope": {"kind": "complete", "selector": "full-verification"},
        "started_at": run["run_started_at"], "completed_at": run["updated_at"],
        "jobs": [
            {
                "name": job["name"], "started_at": job["started_at"],
                "completed_at": job["completed_at"], "conclusion": job["conclusion"],
            }
            for job in jobs
        ],
    }


def measurement_record(run, jobs, fetch=download):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from verification_evidence import read_json, validate
    from verification_observations import append_observations

    successes = {job["name"]: job for job in jobs if job["conclusion"] == "success"}
    if not {GATE, RUNTIME} <= successes.keys():
        return None
    run_id, attempt, revision = run["id"], run["run_attempt"], run["head_sha"]
    with TemporaryDirectory(prefix="verification-evidence-") as directory:
        root = Path(directory)
        fetch(run_id, f"full-verification-{attempt}", root / "summary")
        fetch(run_id, f"full-runtime-{attempt}", root / "runtime")
        record = validate(read_json(root / "summary/runtime-evidence.json"))
        source = record["run"]
        if (source["repository"], source["id"], source["attempt"], source["revision"], source["scope"]) != (
            REPOSITORY, run_id, attempt, revision, {"kind": "complete", "selector": "full-verification"}
        ):
            raise ValueError("Verification evidence does not match the upstream run attempt")
        runtime = successes[RUNTIME]
        source = {"job_id": runtime["id"], "url": runtime["html_url"]}
        runtime_environments = {case["environment"] for case in record["cases"] if case["source"] == source}
        if len(runtime_environments) != 1:
            raise ValueError("The evidence does not identify a unique runtime environment")
        return append_observations(
            record, source, runtime_environments.pop(),
            read_json(root / "runtime/poisson.json"), read_json(root / "runtime/step6/comparison.json"),
        )


def instrumented_coverage(run, identity, jobs, fetch):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from verification_evidence import read_json, validate

    expected = {key: value for key, value in identity.items() if key != "kind"}
    if not upstream_coverage(run, completed=False) or run_identity(run) != expected:
        return None
    language_jobs = {"python": ("Python coverage", "python"), "cpp": ("C++ coverage", "c++")}
    by_name = {job["name"]: job for job in jobs}
    result = []
    with TemporaryDirectory(prefix="coverage-evidence-") as directory:
        root = Path(directory)
        for key, (job_name, language) in language_jobs.items():
            job = by_name.get(job_name)
            outcome = (job.get("conclusion") or job.get("status")) if job else "unavailable"
            rows = []
            if outcome == "success":
                try:
                    output = root / key
                    fetch(run["id"], f"coverage-{key}-{run['run_attempt']}", output)
                    record = validate(read_json(output / "evidence.json"), fragment=True)
                    source = record["run"]
                    scope = {"kind": "partial", "selector": f"{key} code coverage (full)"}
                    if (source["repository"], source["id"], source["attempt"], source["revision"], source["scope"]) != (
                        REPOSITORY, run["id"], run["run_attempt"], run["head_sha"], scope,
                    ):
                        raise ValueError("Coverage evidence has unexpected run identity or measurement scope")
                    proposed = record["coverage"]["code"]
                    if any(row["language"] != language or row["source"]["job_id"] != job["id"] for row in proposed):
                        raise ValueError("Coverage evidence has unexpected language or source job")
                    rows = proposed
                except (OSError, KeyError, TypeError, ValueError, subprocess.SubprocessError) as error:
                    print(f"{job_name} evidence unavailable: {error}")
            result.append({"language": language, "outcome": outcome, "rows": rows})
    workflow = dashboard_workflow(run, jobs)
    workflow["scope"] = {"kind": "partial", "selector": "instrumented-code-coverage"}
    return {"workflow": workflow, "measurements": result}


def prepare(request, identities, documented_revision, directory, base, fetch=download):
    directory.mkdir(parents=True, exist_ok=True)
    entries = []
    measurement = None
    coverage = None
    for identity in identities:
        run = request(f"actions/runs/{identity['id']}/attempts/{identity['attempt']}")
        if identity.get("kind") == "coverage":
            coverage = instrumented_coverage(run, identity, job_results(request, run), fetch)
            continue
        validate_identity(run, identity)
        jobs = job_results(request, run)
        record = measurement_record(run, jobs, fetch) if identity["has_evidence"] else None
        entries.append({"workflow": dashboard_workflow(run, jobs), "evidence": record})
        if record is not None and measurement is None:
            measurement = record
    dashboard = {
        "documentedRevision": documented_revision,
        "entries": entries,
        "coverage": coverage,
        "details": {
            "poisson": f"{base}verification/measurements/#poisson-full-reference",
            "step-6": f"{base}verification/measurements/#step6-full-reference",
        },
    }
    (directory / "dashboard.json").write_text(json.dumps(dashboard, allow_nan=False) + "\n")
    if measurement is not None:
        (directory / "measurements.json").write_text(json.dumps(measurement, allow_nan=False) + "\n")
