"""Offline checks for workflow inventory and Actions evidence aggregation."""

import re
import subprocess
from pathlib import Path
import tempfile
import unittest

import yaml

from project_status import (
    BEGIN, COVERAGE_ROWS, END, coverage_assets, coverage_inputs_current, expected_readme, job_state,
    last_publication, latest_attempt_jobs, planned_coverage_run, reusable_evidence, workflow_inventory,
    workflow_table, write_assets,
)


ROOT = Path(__file__).resolve().parents[1]


def run(identity, *, event="pull_request", timestamp="2026-03-01T10:00:00Z"):
    return {"id": identity, "head_branch": "main", "event": event, "head_sha": "1" * 40,
            "updated_at": timestamp, "head_repository": {"full_name": "dealii/py-dealii"}}


def job(identity, name, conclusion="success", *, attempt=1, steps=()):
    return {"id": identity, "name": name, "status": "completed", "conclusion": conclusion,
            "steps": steps, "run_attempt": attempt}


def mock_api(runs=(), jobs=()):
    def request(endpoint):
        if endpoint.startswith("actions/workflows/"):
            file = endpoint.split("/")[2]
            return [{"workflow_runs": dict(runs).get(file, [])}]
        identity = int(endpoint.split("/")[2])
        return [{"jobs": dict(jobs).get(identity, [])}]
    return request


class ProjectStatusTests(unittest.TestCase):
    def setUp(self):
        self.workflows = workflow_inventory(ROOT)

    def test_inventory_and_readme_coverage_match_checkout(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        table = workflow_table(self.workflows)
        self.assertEqual(expected_readme(readme, table), readme)
        self.assertLess(readme.index(BEGIN), readme.index("## Start Jupyter locally"))
        self.assertLess(readme.index("Read the [py-dealii manual]"), readme.index(BEGIN))
        self.assertLess(readme.index(BEGIN), readme.index(END))
        for workflow in self.workflows.values():
            self.assertIn(f"/actions/workflows/{workflow['file']})", table)
        self.assertEqual(table.count("| [!["), len(self.workflows) + len(COVERAGE_ROWS))
        for language, title in COVERAGE_ROWS.items():
            self.assertIn(f"| {title} | Informational · Main |", table)
            self.assertIn(f"/project-status/coverage-{language}.svg", table)
            self.assertIn(f"/project-status/coverage-{language}-outcome.svg", table)
        self.assertIn("pr.yml/badge.svg?event=pull_request", table)
        self.assertIn("runtime.yml/badge.svg?event=push&branch=main", table)
        self.assertIn("dependencies.yml/badge.svg?event=workflow_dispatch", table)
        self.assertIn("After Full verification / Code coverage", table)

    def test_coverage_zero_is_measured_and_failed_rerun_does_not_find_older_data(self):
        older = {**run(40, event="push"), "run_attempt": 1}
        latest = {**run(41, event="push"), "run_attempt": 2}
        foreign = {**run(42, event="push"), "run_attempt": 1, "head_repository": {"full_name": "fork/project"}}
        pull = {**run(43), "run_attempt": 1}
        api = mock_api(
            [("coverage.yml", [pull, latest, foreign, older])],
            [(41, [job(8, "Python coverage", attempt=2),
                   job(9, "C++ coverage", "failure", attempt=2),
                   job(7, "C++ coverage", attempt=1)])],
        )
        downloads = []

        def download(run_id, attempt_id, language):
            downloads.append((run_id, attempt_id, language))
            return {
                "schema_version": 1, "trusted": True, "revision": latest["head_sha"],
                "run_id": run_id, "attempt": attempt_id, "language": language,
                "workload": "full", "status": "reported", "tool": "coverage.py 7",
                "source": {"job_id": 8, "url": "https://github.com/dealii/py-dealii/actions/runs/41/job/8"},
                "totals": {"covered": 0, "total": 12},
                "packages": {"compiler": {"covered": 0, "total": 12}},
            }

        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory)
            python, cpp = coverage_assets(destination, api, download, latest["head_sha"])
            self.assertIn("0.0%", (destination / "coverage-python.svg").read_text())
            self.assertIn("Passed", python)
            self.assertIn("0 of 12 source lines covered.", python)
            self.assertIn("<caption>Measured source lines by package</caption>", python)
            self.assertIn("<p>Failed</p>", cpp)
            self.assertIn(">Failed<", (destination / "coverage-cpp-outcome.svg").read_text())
            self.assertIn("Unavailable", (destination / "coverage-cpp.svg").read_text())
            self.assertEqual(downloads, [(41, 2, "python")])

            python, _ = coverage_assets(destination, api, download, "f" * 40)
            self.assertIn("0.0% (stale)", (destination / "coverage-python.svg").read_text())
            self.assertIn("Coverage is stale", python)

            python, _ = coverage_assets(destination, api, lambda *_: None, latest["head_sha"])
            self.assertIn("<p>Passed</p>", python)
            self.assertIn("Coverage measurement unavailable", python)

    def test_published_coverage_attempt_must_match_the_planned_identity(self):
        trusted = {**run(40, event="push"), "path": ".github/workflows/coverage.yml",
                   "run_attempt": 2, "status": "completed", "conclusion": "success",
                   "repository": {"full_name": "dealii/py-dealii"}}
        identity = {"id": 40, "attempt": 2, "revision": trusted["head_sha"],
                    "conclusion": "success", "kind": "coverage"}
        self.assertEqual(planned_coverage_run(lambda _path: [trusted], identity), trusted)
        self.assertIsNone(planned_coverage_run(lambda _path: [{**trusted, "run_attempt": 1}], identity))
        self.assertIsNone(planned_coverage_run(lambda _path: [{**trusted, "event": "pull_request"}], identity))
        self.assertIsNone(planned_coverage_run(lambda _path: [], identity))

    def test_coverage_input_compatibility_distinguishes_docs_and_nested_source_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def git(*args):
                return subprocess.check_output(
                    ["git", "-c", "user.name=Tests", "-c", "user.email=tests@example.invalid",
                     "-c", "commit.gpgsign=false", *args],
                    cwd=root, text=True, stderr=subprocess.DEVNULL,
                ).strip()

            def commit():
                git("add", ".")
                git("commit", "-qm", "test change")
                return git("rev-parse", "HEAD")

            git("init", "-q")
            source = root / "runtime/src/module.py"
            source.parent.mkdir(parents=True)
            source.write_text("answer = 40", encoding="utf-8")
            measured = commit()
            (root / "README.md").write_text("Description", encoding="utf-8")
            docs = commit()
            source.write_text("answer = 42", encoding="utf-8")
            changed = commit()
            coverage = self.workflows["coverage"]
            self.assertTrue(coverage_inputs_current(root, coverage, measured, docs))
            self.assertFalse(coverage_inputs_current(root, coverage, measured, changed))

    def test_added_renamed_and_deleted_workflows_change_the_generated_table(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workflows = root / ".github/workflows"
            workflows.mkdir(parents=True)
            initial = workflows / "pulse.yaml"
            initial.write_text('name: "Check pulse"\non: [push, workflow_dispatch]\njobs: {}\n')
            old = workflow_table(workflow_inventory(root))
            self.assertIn("pulse.yaml/badge.svg?event=push", old)
            renamed = initial.with_name("nightly.yml")
            initial.rename(renamed)
            renamed.write_text("name: Nightly\non:\n  schedule:\n    - cron: '1 1 * * *'\n")
            current = workflow_table(workflow_inventory(root))
            self.assertNotEqual(old, current)
            self.assertIn("nightly.yml/badge.svg?event=schedule", current)
            self.assertNotIn("pulse", current)
            renamed.unlink()
            self.assertNotIn("nightly.yml", workflow_table(workflow_inventory(root)))

    def test_matrix_failure_and_rerun_keep_other_architecture(self):
        workflow_run = run(40)
        amd = "notebook / build (amd64, ubuntu-24.04)"
        arm = "notebook / build (arm64, ubuntu-24.04-arm)"
        jobs = [job(1, amd), job(2, arm, "failure")]
        api = mock_api([("pr.yml", [workflow_run])], [(40, jobs)])
        self.assertEqual(reusable_evidence(api, self.workflows, "notebook-check")[0], "Failed")

        jobs.extend([job(3, arm, attempt=2)])
        state, _, result, caller = reusable_evidence(api, self.workflows, "notebook-check")
        self.assertEqual(state, "Passed")
        self.assertEqual({entry["id"] for entry in result}, {1, 3})
        self.assertEqual(caller, "Pull request checks")
        self.assertEqual(len(latest_attempt_jobs(api, workflow_run)), 2)

    def test_successful_caller_with_skipped_suite_and_cancelled_job(self):
        workflow_run = run(40)
        api = mock_api([("pr.yml", [workflow_run])], [(40, [
            job(1, "Required PR checks"), job(2, "notebook", "skipped"),
        ])])
        self.assertEqual(reusable_evidence(api, self.workflows, "notebook-check")[0], "Skipped")
        self.assertEqual(job_state([job(2, "notebook / build", "cancelled")]), "Cancelled")

    def test_missing_matrix_architecture_cannot_turn_badge_green(self):
        api = mock_api([("pr.yml", [run(40)])], [(40, [
            job(1, "notebook / build (amd64, ubuntu-24.04)"),
        ])])
        self.assertEqual(reusable_evidence(api, self.workflows, "notebook-check")[0], "Partial")

    def test_noop_success_is_not_a_publication(self):
        latest = run(40, event="push")
        earlier = run(39, event="workflow_dispatch", timestamp="2026-03-01T09:00:00Z")
        deploy = job(2, "deploy", steps=[{"name": "Deploy to GitHub Pages", "conclusion": "success"}])
        api = mock_api([("pages.yml", [latest, earlier])], [(40, [job(1, "plan")]), (39, [deploy])])
        state, actual, jobs, _ = last_publication(api, self.workflows, "pages")
        self.assertEqual((state, actual["id"], jobs[0]["id"]), ("Published", 39, 2))

    def test_missing_manual_runs_and_public_assets_have_explicit_state(self):
        api = mock_api()
        self.assertEqual(last_publication(api, self.workflows, "dependencies")[0], "Unavailable")
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            write_assets(self.workflows, output, api)
            badge = (output / "notebook-check.svg").read_text(encoding="utf-8")
            self.assertIn('aria-label="Notebook image checks Unavailable"', badge)
            page = (output / "index.html").read_text(encoding="utf-8")
            self.assertIn('id="dependencies"', page)
            evidence_ids = set(re.findall(r'<section id="([^"]+)">', page))
            self.assertEqual(evidence_ids, {"dependencies", "dependencies-check", "docs", "notebook",
                                            "notebook-check", "notebook-generation", "pages",
                                            "coverage-cpp", "coverage-python"})


class WorkflowSyntaxTest(unittest.TestCase):
    def test_workflow_mappings_have_unique_keys(self):
        for workflow in sorted((ROOT / ".github/workflows").glob("*.y*ml")):
            pending = [yaml.compose(workflow.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)]
            while pending:
                node = pending.pop()
                if isinstance(node, yaml.MappingNode):
                    keys = set()
                    for key, value in node.value:
                        location = f"{workflow.name}:{key.start_mark.line + 1}"
                        self.assertNotIn(key.value, keys, f"Duplicate workflow key at {location}")
                        keys.add(key.value)
                        pending.append(value)
                elif isinstance(node, yaml.SequenceNode):
                    pending.extend(node.value)


if __name__ == "__main__":
    unittest.main()
