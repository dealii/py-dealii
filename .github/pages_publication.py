"""Plan and guard publication from upstream main using the deployed Git tree."""

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from api_changes import api_snapshot
from tutorial_changes import changed_keys, digest, git, report, snapshot
import verification_publication as verification


REPOSITORY = "dealii/py-dealii"
WORKFLOW = ".github/workflows/pages.yml"
ENVIRONMENT = "github-pages"
DEPLOY_STEP = "Deploy to GitHub Pages"
EVENTS = {"push", "workflow_dispatch", "workflow_run"}
JOB_URL = re.compile(
    rf"https://github\.com/{REPOSITORY}/actions/runs/(\d+)/job/(\d+)"
)


def trusted_event(repository, ref, event, source_run=None):
    if repository != REPOSITORY or ref != "refs/heads/main" or event not in EVENTS:
        return False
    if event != "workflow_run":
        return True
    return verification.upstream_verification(source_run or {}) or verification.upstream_coverage(source_run or {})


def api(path, *, paginate=False):
    args = ["gh", "api"]
    if paginate:
        args += ["--paginate", "--slurp"]
    result = json.loads(subprocess.check_output([*args, f"repos/{REPOSITORY}/{path}"]))
    if paginate:
        return [item for page in result for item in page]
    return result


@dataclass(frozen=True)
class Deployment:
    sha: str
    run: str
    attempt: int | None

    @property
    def artifact(self):
        return f"pages-reuse-{self.attempt}" if self.attempt else ""


def last_publication(request=api):
    """Use a successful Pages action as the baseline, including across workflow retries."""
    deployments = request(f"deployments?environment={ENVIRONMENT}&ref=main", paginate=True)
    for deployment in deployments:
        sha = deployment["sha"]
        if deployment["ref"] != "main" or deployment["environment"] != ENVIRONMENT:
            continue
        if not re.fullmatch(r"[a-f0-9]{40}", sha):
            continue
        for status in request(f"deployments/{deployment['id']}/statuses", paginate=True):
            job_link = JOB_URL.fullmatch(status.get("log_url") or "")
            if status["state"] != "success" or job_link is None:
                continue
            run_id, job_id = job_link.groups()
            run = request(f"actions/runs/{run_id}")
            if (
                run["path"] != WORKFLOW
                or run["head_branch"] != "main"
                or run["head_sha"] != sha
                or run["event"] not in EVENTS
                or run["head_repository"]["full_name"] != REPOSITORY
            ):
                continue
            job = request(f"actions/jobs/{job_id}")
            if job["run_id"] == int(run_id) and job["head_sha"] == sha and any(
                step["name"] == DEPLOY_STEP and step["conclusion"] == "success"
                for step in job["steps"]
            ):
                return Deployment(sha, run_id, job.get("run_attempt"))
    return None


def deployed_publication_digest(deployment):
    if not deployment or not deployment.attempt:
        return None
    with TemporaryDirectory(prefix="deployed-publication-") as directory:
        try:
            subprocess.run(
                ["gh", "run", "download", str(deployment.run), "-R", REPOSITORY,
                 "-n", f"pages-publication-{deployment.attempt}", "-D", directory],
                check=True, timeout=30, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            marker = json.loads((Path(directory) / "tutorial-publication.json").read_bytes())
        except (OSError, subprocess.SubprocessError, ValueError):
            return None
    if not isinstance(marker, dict) or marker.get("commit") != deployment.sha:
        return None
    fingerprint = marker.get("publication_digest")
    return fingerprint if isinstance(fingerprint, str) and re.fullmatch(r"[a-f0-9]{64}", fingerprint) else None


def latest_main():
    git("fetch", "--no-tags", f"https://github.com/{REPOSITORY}.git", "refs/heads/main")
    return git("rev-parse", "FETCH_HEAD").decode().strip()


def is_ancestor(before, after):
    result = subprocess.run(["git", "merge-base", "--is-ancestor", before, after])
    if result.returncode == 1:
        return False
    result.check_returncode()
    return True


def publication_snapshot(revision):
    tutorials = snapshot(revision)
    if tutorials is None:
        return None
    return {"tutorials": tutorials, "api": api_snapshot(revision)}


def freshness(candidate, latest, target, *, manual):
    if target is None:
        raise ValueError(f"No tutorial manifest at {candidate}")
    if candidate == latest:
        return True
    if manual or not is_ancestor(candidate, latest):
        return False
    return target == publication_snapshot(latest)


def publication(candidate, latest, baseline, *, manual, verification_changed=False):
    target = publication_snapshot(candidate)
    if not freshness(candidate, latest, target, manual=manual):
        return False, "Skipping Pages because main has newer publication inputs."
    if baseline and not is_ancestor(baseline, candidate):
        return False, f"Skipping Pages because the last successful publication ({baseline}) is newer."
    previous = publication_snapshot(baseline) if baseline else None
    if not manual and not verification_changed and previous == target:
        return False, f"Publication inputs match the last successful deployment ({baseline})."
    reason = "Manual full rebuild." if manual else "Tutorial or API reference inputs have changed."
    if verification_changed:
        reason = "The verification inputs have changed."
    if previous is None:
        reason += " No comparable deployed manifest is available, so this is a full build."
    previous_tutorials = previous["tutorials"] if previous else None
    api_changes = changed_keys(previous["api"] if previous else {}, target["api"])
    return True, (
        f"{reason}\n\n"
        f"Candidate: `{candidate}`  \n"
        f"Previous publication: `{baseline or 'none'}`  \n"
        f"Publication digest: `{digest(target)}`\n\n"
        f"```json\n{report(previous_tutorials, target['tutorials'])}\n```\n\n"
        f"Changed API reference inputs: {len(api_changes)}."
    )


def publication_plan(revision):
    plan = verification.plan(api, is_ancestor, revision)
    coverage = verification.coverage_plan(api, is_ancestor, revision)
    return [*plan, coverage] if coverage else plan


def changed_workflow_evidence(source_run, plan, planned_digest, deployment, deployed_digest=deployed_publication_digest):
    matches = source_run is not None and any(
        item["id"] == source_run["id"] and item["attempt"] == source_run["run_attempt"]
        for item in plan
    )
    return matches and deployed_digest(deployment) != planned_digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "seed", "fresh", "deploy", "verification"))
    args = parser.parse_args()
    candidate = os.environ["GITHUB_SHA"]
    event = os.environ["GITHUB_EVENT_NAME"]
    source_run = None
    if event == "workflow_run":
        source_run = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text()).get("workflow_run")
    if args.action != "seed" and not trusted_event(
        os.environ["GITHUB_REPOSITORY"], os.environ["GITHUB_REF"], event, source_run
    ):
        parser.error("Pages publication requires a trusted event on upstream main")
    if args.action == "verification":
        verification.prepare(
            api, json.loads(os.environ["EXPECTED_VERIFICATION_PLAN"]), candidate,
            Path(os.environ["VERIFICATION_OUTPUT"]), os.getenv("PY_DEALII_BASE", "/py-dealii/"),
        )
        return
    manual = event == "workflow_dispatch"
    outputs = {}
    if args.action == "seed":
        deployment = last_publication()
        explanation = "PR preview can read only the last successful upstream Pages artifact."
        if deployment and deployment.artifact:
            outputs.update(seed_run=deployment.run, seed_artifact=deployment.artifact)
    elif args.action == "plan":
        deployment = last_publication()
        baseline = deployment.sha if deployment else None
        latest = latest_main()
        plan = publication_plan(candidate)
        planned_digest = digest({"git": publication_snapshot(candidate), "verification": plan})
        verification_changed = changed_workflow_evidence(source_run, plan, planned_digest, deployment)
        result, explanation = publication(
            candidate, latest, baseline, manual=manual, verification_changed=verification_changed,
        )
        outputs["build"] = str(result).lower()
        if result:
            outputs["digest"] = planned_digest
            outputs["verification_plan"] = json.dumps(plan, separators=(",", ":"))
            if deployment and deployment.artifact and not manual:
                outputs.update(seed_run=deployment.run, seed_artifact=deployment.artifact)
    else:
        target = publication_snapshot(candidate)
        plan = json.loads(os.environ["EXPECTED_VERIFICATION_PLAN"])
        planned_digest = digest({"git": target, "verification": plan})
        if target is None or planned_digest != os.environ["EXPECTED_PUBLICATION_DIGEST"]:
            raise ValueError("Pages build inputs disagree with the planned publication digest")
        latest = latest_main()
        if publication_plan(latest) != plan:
            result = False
            explanation = "Skipping stale Pages artifact because the verification inputs changed."
        elif args.action == "deploy":
            deployment = last_publication()
            baseline = deployment.sha if deployment else None
            verification_changed = changed_workflow_evidence(source_run, plan, planned_digest, deployment)
            result, explanation = publication(
                candidate, latest, baseline, manual=manual, verification_changed=verification_changed,
            )
        else:
            result = freshness(candidate, latest, target, manual=manual)
            explanation = (
                "Pages artifact matches the current publication inputs."
                if result else "Skipping stale Pages artifact."
            )
        outputs["current"] = str(result).lower()
    print(explanation)
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as summary:
        print(explanation, file=summary)
    with open(os.environ["GITHUB_OUTPUT"], "a") as handle:
        for name, value in outputs.items():
            print(f"{name}={value}", file=handle)


if __name__ == "__main__":
    main()
