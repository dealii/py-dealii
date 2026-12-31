"""Check which upstream Actions attempts are eligible for Pages."""

from copy import deepcopy
from unittest import TestCase

from pages_publication import changed_workflow_evidence, trusted_event
from verification_publication import (
    COVERAGE_RUNS, COVERAGE_WORKFLOW, GATE, REPOSITORY, RUNTIME, RUNS_BY_EVENT, WORKFLOW,
    coverage_plan, plan, run_identity,
)


def run(number, **changes):
    return {
        "path": WORKFLOW, "event": "schedule", "id": number, "run_attempt": 2,
        "head_branch": "main", "head_sha": f"{number:040x}",
        "repository": {"full_name": REPOSITORY}, "head_repository": {"full_name": REPOSITORY},
        "status": "completed", "conclusion": "success",
        "run_started_at": f"2026-03-{number:02d}T03:17:00Z",
        **changes,
    }


class VerificationPublicationTests(TestCase):
    def test_only_trusted_upstream_attempts_can_trigger_the_planner(self):
        for source, expected in (
            (run(2), True),
            (run(2, event="pull_request"), False),
            (run(2, event="workflow_dispatch"), True),
            (run(2, path=".github/workflows/pr.yml"), False),
            (run(2, head_repository={"full_name": "fork/py-dealii"}), False),
            (run(2, head_branch="candidate"), False),
            (run(2, path=COVERAGE_WORKFLOW, event="push"), True),
            (run(2, path=COVERAGE_WORKFLOW, event="workflow_dispatch"), True),
            (run(2, path=COVERAGE_WORKFLOW, event="pull_request"), False),
            (run(2, path=COVERAGE_WORKFLOW, status="in_progress", event="push"), False),
            (run(2, path=COVERAGE_WORKFLOW, repository={"full_name": "fork/py-dealii"}, event="push"), False),
        ):
            self.assertEqual(trusted_event(REPOSITORY, "refs/heads/main", "workflow_run", source), expected)
        self.assertFalse(trusted_event("fork/py-dealii", "refs/heads/main", "workflow_run", run(2)))

    def test_coverage_plan_keeps_latest_failed_attempt_on_published_ancestry(self):
        older = run(1, path=COVERAGE_WORKFLOW, event="push")
        latest = run(2, path=COVERAGE_WORKFLOW, event="push", conclusion="failure")
        newer_commit = run(3, path=COVERAGE_WORKFLOW, event="push")
        fork = run(4, path=COVERAGE_WORKFLOW, event="push", head_repository={"full_name": "fork/py-dealii"})
        pull = run(5, path=COVERAGE_WORKFLOW, event="pull_request")
        responses = {COVERAGE_RUNS: {"workflow_runs": [newer_commit, pull, older, fork, latest]}}
        identity = coverage_plan(responses.__getitem__, lambda sha, tip: sha <= tip, latest["head_sha"])
        self.assertEqual(identity, {**run_identity(latest), "kind": "coverage"})
        self.assertIsNone(coverage_plan(responses.__getitem__, lambda *_: False, latest["head_sha"]))

    def test_pending_latest_coverage_replaces_the_old_report_identity(self):
        older = run(1, path=COVERAGE_WORKFLOW, event="push")
        latest = run(2, path=COVERAGE_WORKFLOW, event="push", status="in_progress", conclusion=None)
        response = {COVERAGE_RUNS: {"workflow_runs": [older, latest]}}
        identity = coverage_plan(response.__getitem__, lambda *_: True, latest["head_sha"])
        self.assertEqual(identity, {**run_identity(latest), "kind": "coverage"})
        self.assertFalse(trusted_event(REPOSITORY, "refs/heads/main", "workflow_run", latest))

    def test_matching_deployed_plan_skips_a_repeat_workflow_completion(self):
        source = run(2, path=COVERAGE_WORKFLOW, event="push")
        plan = [{**run_identity(source), "kind": "coverage"}]
        self.assertFalse(changed_workflow_evidence(source, plan, "same", None, lambda _: "same"))
        self.assertTrue(changed_workflow_evidence(source, plan, "new", None, lambda _: "old"))
        self.assertFalse(changed_workflow_evidence({**source, "run_attempt": 1}, plan, "new", None, lambda _: "old"))

    def test_select_latest_failed_and_last_complete_artifact_on_the_ancestry(self):
        good = run(1)
        latest = run(2, conclusion="failure")
        other = run(3)
        responses = {
            RUNS_BY_EVENT["schedule"]: {"workflow_runs": [other, latest, good, run(4, event="pull_request")]},
            RUNS_BY_EVENT["workflow_dispatch"]: {"workflow_runs": []},
            "actions/runs/1/artifacts": {
                "artifacts": [
                    {"name": name, "expired": False}
                    for name in ("full-runtime-2", "full-verification-2")
                ],
            },
            "actions/runs/1/attempts/2/jobs?per_page=100": {
                "jobs": [{"name": name, "conclusion": "success"} for name in (GATE, RUNTIME)],
            },
        }
        def ancestor(before, after):
            return int(before, 16) <= int(after, 16)

        actual = plan(responses.__getitem__, ancestor, latest["head_sha"])
        self.assertEqual(actual, [
            {**run_identity(latest), "has_evidence": False},
            {**run_identity(good), "has_evidence": True},
        ])
        expired = deepcopy(responses)
        expired["actions/runs/1/artifacts"]["artifacts"][0]["expired"] = True
        self.assertEqual(plan(expired.__getitem__, ancestor, latest["head_sha"]), [
            {**run_identity(latest), "has_evidence": False},
        ])
        jobs = responses["actions/runs/1/attempts/2/jobs?per_page=100"]["jobs"]
        jobs[0]["conclusion"] = "failure"
        self.assertEqual(plan(responses.__getitem__, ancestor, latest["head_sha"]), [
            {**run_identity(latest), "has_evidence": False},
        ])

    def test_prefers_success_at_documented_revision_over_a_newer_historical_rerun(self):
        same_revision = run(1, event="workflow_dispatch", head_sha=f"{3:040x}")
        newer_historical = run(2)
        responses = {
            RUNS_BY_EVENT["schedule"]: {"workflow_runs": [newer_historical]},
            RUNS_BY_EVENT["workflow_dispatch"]: {"workflow_runs": [same_revision]},
            "actions/runs/1/artifacts": {
                "artifacts": [
                    {"name": name, "expired": False}
                    for name in ("full-runtime-2", "full-verification-2")
                ],
            },
            "actions/runs/1/attempts/2/jobs?per_page=100": {
                "jobs": [{"name": name, "conclusion": "success"} for name in (GATE, RUNTIME)],
            },
        }
        self.assertEqual(plan(responses.__getitem__, lambda *_: True, same_revision["head_sha"]), [
            {**run_identity(newer_historical), "has_evidence": False},
            {**run_identity(same_revision), "has_evidence": True},
        ])


class VerificationObservationTests(TestCase):
    def test_rates_from_observations_and_error_limits(self):
        try:
            import jsonschema  # noqa: F401
        except ImportError:
            self.skipTest("jsonschema is required to exercise the runtime evidence contract")
        import sys
        from pathlib import Path
        scripts = str(Path(__file__).resolve().parents[1] / "scripts")
        sys.path.insert(0, scripts)
        self.addCleanup(sys.path.remove, scripts)
        from verification_observations import STEP6_MODES, poisson_measurements, step6_measurements

        case = {"id": "test", "environment": "linux", "source": {}}
        study = {
            "solve_quadrature": 4,
            "results": [
                {"mesh": "quadrilateral", "degree": 1, "problem": "polynomial",
                 "n": n, "l2": 1 / n**2, "h1_seminorm": 1 / n, "error_quadrature": [5, 7],
                 "l2_rate": 2 if n != 8 else None, "h1_rate": 1 if n != 8 else None}
                for n in (8, 16, 32)
            ],
        }
        observations = poisson_measurements(case, study)
        self.assertEqual([[sample["actual"] for sample in record["sequence"]] for record in observations],
                         [[2, 2], [1, 1]])
        study["results"][-1]["l2_rate"] = 1
        with self.assertRaisesRegex(ValueError, "recorded errors"):
            poisson_measurements(case, study)
        step6 = {
            "dealii_version": "9.8.0",
            "reference_settings": {"degree": 2, "gauss_points": 3, "refine_fraction": 0.30,
                                   "coarsen_fraction": 0.03, "relative_tolerance": 1e-6,
                                   "ssor": 1.2, "max_iterations": 1000},
            **{route: {mode: {"cycles": [
                {"cycle": index, "active_cells": 20 + index, "solution_error": 1e-11, "action_error": 1e-13}
                for index in range(8)]} for mode in STEP6_MODES} for route in ("free", "replay")},
        }
        errors = step6_measurements(case, step6)
        self.assertEqual(len(errors), 16)
        self.assertEqual(errors[0]["sequence"][-1]["cells"], 27)
        step6["free"]["numpy"]["cycles"].pop()
        with self.assertRaisesRegex(ValueError, "missing cycles"):
            step6_measurements(case, step6)
