"""Synchronize the README and render read-only GitHub Actions evidence for Pages."""

import argparse
from datetime import datetime, timezone
import difflib
from functools import lru_cache
from html import escape
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import quote, urlencode

import yaml


REPOSITORY = "dealii/py-dealii"
GITHUB = f"https://github.com/{REPOSITORY}"
PAGES = "https://dealii.github.io/py-dealii/"
STATUS = PAGES + "project-status/"
BEGIN = "<!-- project-status:start -->"
END = "<!-- project-status:end -->"
ORDER = ("pr", "compiler", "runtime", "docs", "pages", "notebook-generation",
         "notebook-check", "notebook", "dependencies-check", "dependencies")
EVENT_LABELS = {
    "pull_request": "Pull requests", "push": "Pushes", "workflow_dispatch": "Manual",
    "schedule": "Scheduled", "release": "Release",
}
PUBLICATIONS = {
    "pages": ("Deploy to GitHub Pages", "Manual", PAGES),
    "notebook": ("Publish both architectures together", "Notebook package (access required)",
                 "https://github.com/orgs/dealii/packages/container/package/py-dealii"),
    "dependencies": ("Publish the tested digests in one index update", "Dependency package (access required)",
                     "https://github.com/orgs/dealii/packages/container/package/py-dealii-dependencies"),
}
COVERAGE_ROWS = ("Python code coverage", "C++ code coverage")
COLORS = {
    "Passed": "#227843", "Failed": "#b22939", "Cancelled": "#76591b", "Skipped": "#555",
    "Partial": "#76591b", "Pending": "#555", "Unavailable": "#555", "Published": "#227843",
}


def workflow_inventory(root):
    workflows = {}
    folder = root / ".github/workflows"
    for path in sorted([*folder.glob("*.yml"), *folder.glob("*.yaml")]):
        # BaseLoader keeps the YAML key "on" a string.
        document = yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
        if path.stem in workflows or not isinstance(document, dict) or not document.get("name"):
            raise ValueError(f"{path}: missing name or duplicate workflow identifier")
        events = document.get("on", {})
        if isinstance(events, str):
            events = [events]
        if isinstance(events, list):
            events = dict.fromkeys(events)
        if not isinstance(events, dict) or not events:
            raise ValueError(f"{path}: no workflow events")
        workflows[path.stem] = {"file": path.name, "name": document["name"],
                                "events": events, "jobs": document.get("jobs", {})}
    return workflows


def caller_jobs(workflows, target):
    uses = "./.github/workflows/" + workflows[target]["file"]
    return [(caller, job.get("name", identifier))
            for caller, workflow in workflows.items()
            for identifier, job in workflow["jobs"].items()
            if job.get("uses") == uses]


def ordered(workflows):
    return [*filter(workflows.__contains__, ORDER), *sorted(workflows.keys() - set(ORDER))]


def direct_event(workflow):
    return next((event for event in ("pull_request", "push", "schedule", "workflow_dispatch", "release")
                 if event in workflow["events"]), None)


def scope(workflows, name):
    events = workflows[name]["events"]
    labels = []
    for event in events:
        if event == "workflow_call":
            callers = caller_jobs(workflows, name)
            if any("pull_request" in workflows[caller]["events"] for caller, _ in callers):
                labels.append("Selected pull requests")
            if any(caller == "pages" for caller, _ in callers):
                labels.append("Pages builds")
            if not callers:
                labels.append("Reusable")
        elif event == "push" and "main" in (events[event] or {}).get("branches", ()):
            labels.append("Main pushes")
        else:
            labels.append(EVENT_LABELS.get(event, event.replace("_", " ")))
    return " · ".join(dict.fromkeys(labels))


def status_url(name):
    return f"{STATUS}#{name}"


def workflow_table(workflows):
    rows = ["## Project status", "", "| Workflow | Scope / trigger | Status | Results |",
            "| --- | --- | --- | --- |"]
    for name in ordered(workflows):
        workflow = workflows[name]
        title = re.sub(r"([|\[\]\\])", r"\\\1", workflow["name"])
        workflow_url = f"{GITHUB}/actions/workflows/{quote(workflow['file'])}"
        event = direct_event(workflow)
        if event:
            query = {"event": event}
            if event == "push":
                branches = (workflow["events"][event] or {}).get("branches", ())
                if "main" in branches:
                    query["branch"] = "main"
            badge = workflow_url + "/badge.svg?" + urlencode(query)
            evidence = workflow_url
        else:
            badge = f"{STATUS}{name}.svg"
            evidence = status_url(name)
        status = f"[![{title} status]({badge})]({evidence})"
        results = f"[Caller jobs]({evidence})" if not event else f"[Runs]({workflow_url})"
        if name in PUBLICATIONS:
            _, label, link = PUBLICATIONS[name]
            results = f"[Publication evidence]({status_url(name)}) · [{label}]({link})"
        rows.append(f"| [{title}]({workflow_url}) | {scope(workflows, name)} | {status} | {results} |")
    for title in COVERAGE_ROWS:
        rows.append(f"| {title} | Informational | Unavailable | [Measurement]({GITHUB}/issues/288) |")
    return "\n".join(rows)


def expected_readme(readme, table):
    region = f"{BEGIN}\n{table}\n{END}"
    anchor = "## Start Jupyter locally"
    if readme.count(anchor) != 1:
        raise ValueError(f"README must contain one {anchor!r} heading")
    if BEGIN not in readme and END not in readme:
        return readme.replace(anchor, region + "\n\n" + anchor, 1)
    if readme.count(BEGIN) != 1 or readme.count(END) != 1 or readme.index(BEGIN) > readme.index(END):
        raise ValueError("README project status markers are malformed")
    start = readme.index(BEGIN)
    end = readme.index(END) + len(END)
    if not readme[end:].startswith("\n\n" + anchor):
        raise ValueError("README project status markers must immediately precede the Jupyter heading")
    return readme[:start] + region + readme[end:]


@lru_cache(maxsize=None)
def github_api(endpoint):
    paginate = endpoint.startswith("actions/runs/") and "/jobs?" in endpoint
    flags = ["--paginate", "--slurp"] if paginate else []
    try:
        raw = subprocess.check_output(
            ["gh", "api", *flags, f"repos/{REPOSITORY}/{endpoint}"],
            text=True, timeout=30, stderr=subprocess.DEVNULL,
        )
        result = json.loads(raw)
        return result if paginate else [result]
    except (OSError, subprocess.SubprocessError, ValueError):
        print(f"Project status unavailable from {endpoint}")
        return []


def completed_runs(api, workflow):
    # Limit history for both a bounded snapshot and a bounded API budget.
    pages = api(f"actions/workflows/{quote(workflow['file'])}/runs?status=completed&per_page=10")
    return pages[0].get("workflow_runs", []) if pages else []



def latest_attempt_jobs(api, run):
    pages = api(f"actions/runs/{int(run['id'])}/jobs?filter=all&per_page=100")
    jobs = {}
    for page in pages:
        for job in page.get("jobs", []):
            prior = jobs.get(job["name"])
            if prior is None or attempt(job) > attempt(prior):
                jobs[job["name"]] = job
    return list(jobs.values())


def attempt(job):
    return job.get("run_attempt") or 1, job["id"]


def selected_jobs(jobs, prefix):
    parent = [job for job in jobs if job["name"] == prefix]
    children = [job for job in jobs if job["name"].startswith(prefix + " / ")]
    if not children or (parent and attempt(parent[0])[0] > max(attempt(job)[0] for job in children)):
        return parent
    return children


def job_state(jobs):
    conclusions = {job.get("conclusion") for job in jobs}
    if not conclusions:
        return "Unavailable"
    if conclusions & {"failure", "timed_out", "action_required", "startup_failure"}:
        return "Failed"
    if "cancelled" in conclusions:
        return "Cancelled"
    if any(job.get("status") != "completed" for job in jobs):
        return "Pending"
    if conclusions == {"success"}:
        return "Passed"
    if conclusions == {"skipped"}:
        return "Skipped"
    return "Partial"


def has_complete_include_matrix(jobs, workflow, prefix):
    for identifier, job in workflow["jobs"].items():
        matrix = job.get("strategy", {}).get("matrix", {})
        if isinstance(matrix, dict) and matrix.keys() == {"include"} and "name" not in job:
            stem = f"{prefix} / {identifier} ("
            matching = sum(record["name"].startswith(stem) for record in jobs)
            if matching < len(matrix["include"]):
                return False
    return True


def reusable_evidence(api, workflows, name):
    candidates = []
    for caller, prefix in caller_jobs(workflows, name):
        workflow = workflows[caller]
        runs = completed_runs(api, workflow)
        if runs:
            candidates.append((runs[0], prefix, workflow["name"]))
    if not candidates:
        return "Unavailable", None, [], ""
    run, prefix, caller = max(candidates, key=lambda record: record[0].get("updated_at", ""))
    jobs = selected_jobs(latest_attempt_jobs(api, run), prefix)
    status = job_state(jobs)
    if status == "Passed" and not has_complete_include_matrix(jobs, workflows[name], prefix):
        status = "Partial"
    return status, run, jobs, caller


def last_publication(api, workflows, name):
    expected_step, _, _ = PUBLICATIONS[name]
    for run in completed_runs(api, workflows[name]):
        if (run.get("head_branch") != "main" or run.get("event") not in {"push", "workflow_dispatch"}
                or (run.get("head_repository") or {}).get("full_name") != REPOSITORY):
            continue
        jobs = [job for job in latest_attempt_jobs(api, run)
                if job.get("conclusion") == "success"
                and any(step.get("name") == expected_step and step.get("conclusion") == "success"
                        for step in job.get("steps", []))]
        if jobs:
            return "Published", run, jobs, "Most recent successful publication in the examined runs"
    return "Unavailable", None, [], "No verified publication in the examined runs"


def svg_badge(title, value):
    width = max(50, 8 * len(value) + 10)
    label = escape(f"{title} {value}", quote=True)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="22"'
            f' role="img" aria-label="{label}"><title>{label}</title>'
            f'<rect width="{width}" height="22" rx="3" fill="{COLORS[value]}"/>'
            f'<text x="{width // 2}" y="15" fill="#fff" text-anchor="middle"'
            f' font-family="system-ui,sans-serif" font-size="12">{escape(value)}</text></svg>\n')



def evidence_section(name, title, evidence):
    status, run, jobs, label = evidence
    section = [f'<section id="{escape(name, quote=True)}"><h2>{escape(title)}</h2>', f"<p>{status}</p>"]
    if label:
        section.append(f"<p>{escape(label)}</p>")
    if run:
        url = f"{GITHUB}/actions/runs/{int(run['id'])}"
        details = f"{run.get('event', '')} · {run.get('head_sha', '')[:12]} · {run.get('updated_at', '')}"
        section.append(f'<p><a href="{url}">Caller run</a> · {escape(details)}</p>')
    if jobs:
        section.append("<ul>")
        for job in sorted(jobs, key=lambda record: record["name"]):
            url = f"{GITHUB}/actions/runs/{int(run['id'])}/job/{int(job['id'])}"
            conclusion = job.get("conclusion") or job.get("status") or "unavailable"
            section.append(f'<li><a href="{url}">{escape(job["name"])}</a>'
                           f' · {escape(conclusion)} · attempt {attempt(job)[0]}</li>')
        section.append("</ul>")
    return "".join(section) + "</section>"


def write_assets(workflows, destination, api=github_api):
    destination.mkdir(parents=True, exist_ok=True)
    sections = []
    for name in ordered(workflows):
        workflow = workflows[name]
        if name in PUBLICATIONS:
            evidence = last_publication(api, workflows, name)
        elif not direct_event(workflow):
            evidence = reusable_evidence(api, workflows, name)
            (destination / f"{name}.svg").write_text(svg_badge(workflow["name"], evidence[0]), encoding="utf-8")
        else:
            continue
        sections.append(evidence_section(name, workflow["name"], evidence))
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    page = (
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>Project status evidence</title><style>'
        'body{font:1rem/1.5 system-ui,sans-serif;max-width:52rem;margin:2rem auto;padding:0 1rem}'
        'section{border-top:1px solid #ccc;padding-bottom:1rem}a{overflow-wrap:anywhere}'
        '</style><main><h1>Project status evidence</h1>'
        f'<p>Actions snapshot <time datetime="{timestamp}">{timestamp}</time>. '
        'Refreshed with site publication.</p>'
        + "".join(sections) + "</main></html>\n"
    )
    (destination / "index.html").write_text(page, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--write-readme", action="store_true")
    mode.add_argument("--write-assets", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    workflows = workflow_inventory(root)
    if args.write_assets:
        write_assets(workflows, args.write_assets)
        return
    readme = root / "README.md"
    actual = readme.read_text(encoding="utf-8")
    expected = expected_readme(actual, workflow_table(workflows))
    if args.write_readme:
        readme.write_text(expected, encoding="utf-8")
    elif actual != expected:
        print("Update the workflow table with python .github/project_status.py --write-readme")
        print("".join(difflib.unified_diff(actual.splitlines(True), expected.splitlines(True),
                                         "README.md", "README.md (expected)")))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
