"""Exercise the advisory PR plan and retained suite requirements offline."""

import ast
from contextlib import ExitStack
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from textwrap import dedent
import unittest
from unittest.mock import patch

from pr_checks import SUITES, selection, selection_summary
from pr_runtime_checks import FEATURES, LESSONS, NATIVE_TEST, PYTEST_FILE, command, run_trial, runtime_plan
import pr_runtime_checks as trial
from scripts import runtime_timing
import test_tutorial_ci


REPOSITORY = Path(__file__).resolve().parents[1]
PR_WORKFLOW = REPOSITORY / ".github/workflows/pr.yml"
RUNTIME_WORKFLOW = REPOSITORY / ".github/workflows/runtime.yml"


class SelectionTest(unittest.TestCase):
    def plan(self, paths, *, candidate=None, tutorials=False):
        reasons, conservative = selection(paths, tutorials=tutorials)
        plan = runtime_plan(paths, runtime="runtime" in reasons, candidate_files=candidate,
                            conservative=conservative)
        return set(reasons), plan

    def test_test_only_and_fixture_only(self):
        path = "tests/discretization/test_grid_out.py"
        suites, plan = self.plan([path], candidate={path})
        self.assertEqual(suites, {"runtime"})
        self.assertEqual(plan["selectors"], [path])
        suites, plan = self.plan(["tests/fixtures/asymmetric.py"])
        self.assertEqual(suites, {"compiler", "runtime"})
        self.assertEqual(plan["mode"], "full")
        self.assertEqual(self.plan(["pytest.ini"])[0], set(SUITES))
        self.assertEqual(self.plan(["tests/conftest.py"])[0], set(SUITES))

    def test_tutorial_exercises_native_wheel_notebook_and_site(self):
        suites, plan = self.plan(["examples/step2/step2.py"], tutorials=True)
        self.assertEqual(suites, {"runtime", "docs", "notebook", "notebook_generation"})
        self.assertEqual(plan["mode"], "focused")
        self.assertTrue(any("reference_step2_runtime" in name for name in plan["selectors"]))
        self.assertNotIn("tests/integration/test_step7_tutorial.py", plan["selectors"])

    def test_step8_source_and_reference_select_the_lesson(self):
        for path in ("examples/step8/step8.py", "tests/reference/step8/step8_reference.cc"):
            with self.subTest(path=path):
                _, plan = self.plan([path], tutorials=path.startswith("examples/"))
                self.assertEqual(plan["mode"], "focused")
                self.assertEqual(set(plan["selectors"]), {
                    "tests/integration/test_step8_tutorial.py",
                    "tests/native_cases.py::test_native[reference_step8_runtime]",
                })

    def test_removed_declared_input_still_selects_affected_consumers(self):
        path = "data/removed.csv"
        before = {"entries": {"tutorials/step-2": {"metadata": {
            "status": "published", "python": "examples/step2/step2.py", "inputs": [{"path": path}],
        }}}}
        after = {"entries": {}}
        reasons, conservative = selection([path], tutorials=True, revisions=(before, after))
        self.assertEqual(set(reasons), {"runtime", "docs", "notebook", "notebook_generation"})
        self.assertEqual(runtime_plan([path], runtime=True, conservative=conservative)["mode"], "full")

    def test_reference_case_and_shared_native_inputs(self):
        _, focused = self.plan(["tests/reference/step1/step1_reference.cc"])
        self.assertEqual(focused["mode"], "focused")
        self.assertTrue(any("reference_step1_tutorial" in name for name in focused["selectors"]))
        suites, shared = self.plan(["runtime/cpp/discretization/native_common.h"])
        self.assertEqual(suites, {"runtime", "notebook", "docs"})
        self.assertEqual(shared["mode"], "full")

    def test_compiler_transitive_effects_and_unmapped_code(self):
        suites, plan = self.plan(["compiler/src/dealii_ufl/__init__.py"])
        self.assertTrue({"compiler", "runtime", "notebook", "docs"} <= suites)
        self.assertEqual(plan["mode"], "full")
        suites, plan = self.plan(["new_tool.py", "tests/discretization/test_grid_out.py"])
        self.assertEqual(suites, set(SUITES))
        self.assertEqual(plan["mode"], "full")

    def test_empty_diff_and_absent_mapped_test(self):
        suites, plan = self.plan(["", ""])
        self.assertEqual(suites, set())
        self.assertEqual(plan["mode"], "deselected")
        self.assertIn("deselected", selection_summary({}, plan))
        path = "examples/step1/step1.py"
        _, plan = self.plan([path], candidate={path})
        self.assertEqual(plan["mode"], "full")
        self.assertIn("Mapped test", plan["reason"])

    def test_fork_merge_candidate_includes_rename_and_delete(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)

            def git(*args):
                return subprocess.check_output(
                    ["git", "-c", "user.name=CI", "-c", "user.email=ci@example.invalid", *args],
                    cwd=root, text=True, stderr=subprocess.PIPE,
                )

            git("init", "--initial-branch=main")
            (root / "tests").mkdir()
            (root / "tests/test_old.py").write_text("def test_one():\n    assert True\n")
            (root / "tests/test_deleted.py").write_text("def test_two():\n    assert True\n")
            git("add", ".")
            git("commit", "-m", "Shared base")
            git("branch", "fork-head")
            (root / "README.md").write_text("base edit")
            git("add", ".")
            git("commit", "-m", "Advance base")
            git("checkout", "fork-head")
            git("mv", "tests/test_old.py", "tests/test_new.py")
            git("rm", "tests/test_deleted.py")
            git("commit", "-m", "Rename and delete on fork")
            git("checkout", "main")
            git("merge", "--no-ff", "fork-head", "-m", "GitHub merge candidate")
            paths = git("diff", "--name-only", "--no-renames", "-z", "HEAD^1", "HEAD").split("\0")
            candidate = set(git("ls-tree", "-r", "--name-only", "-z", "HEAD").split("\0"))
            self.assertEqual(set(paths) - {""}, {
                "tests/test_old.py", "tests/test_new.py", "tests/test_deleted.py",
            })
            suites, plan = self.plan(paths, candidate=candidate)
            self.assertEqual(suites, {"runtime"})
            self.assertEqual(plan["mode"], "full")
            self.assertIn("Removed", plan["reason"])

    def test_mapping_matches_candidate_test_registry(self):
        source = (REPOSITORY / "tests/native_cases.py").read_text()
        cases = ast.literal_eval(next(
            node.value for node in ast.parse(source).body
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "CASES" for target in node.targets)
        ))
        native_names = {name for suite in cases.values() for name in suite}
        for target in {item for group in (*LESSONS.values(), *FEATURES.values()) for item in group}:
            with self.subTest(target=target):
                if PYTEST_FILE.fullmatch(target):
                    self.assertTrue((REPOSITORY / target).is_file())
                else:
                    self.assertRegex(f"tests/native_cases.py::test_native[{target}]", NATIVE_TEST)
                    self.assertIn(target, native_names)


class TrialTest(unittest.TestCase):
    PLAN = {"mode": "focused", "selectors": ["tests/test_selected.py"], "reason": "Fixture"}

    def test_execution_uses_only_selected_paths_and_rejects_empty_report(self):
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "trial.xml"

            def run(args, **kwargs):
                self.assertEqual(args[:5], [sys.executable, "-m", "pytest", "-q", "tests/test_selected.py"])
                self.assertNotIn("tests/test_unrelated.py", args)
                self.assertTrue(kwargs["check"])
                report.write_text('<testsuites><testsuite tests="2" skipped="1"/></testsuites>')

            with patch("pr_runtime_checks.subprocess.run", side_effect=run):
                self.assertEqual(run_trial(self.PLAN, report), 1)

            def empty(*args, **kwargs):
                report.write_text('<testsuites><testsuite tests="1" skipped="1"/></testsuites>')

            with patch("pr_runtime_checks.subprocess.run", side_effect=empty):
                with self.assertRaisesRegex(ValueError, "executed no cases"):
                    run_trial(self.PLAN, report)

    def test_selected_failure_is_not_an_empty_success(self):
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "trial.xml"
            with patch("pr_runtime_checks.subprocess.run", side_effect=subprocess.CalledProcessError(1, ["pytest"])):
                with self.assertRaises(subprocess.CalledProcessError):
                    run_trial(self.PLAN, report)
        with self.assertRaisesRegex(ValueError, "Unexpected selector"):
            command({**self.PLAN, "selectors": ["--override-ini"]})

    def test_required_runtime_results_remain_authoritative_during_trial(self):
        workflow = RUNTIME_WORKFLOW.read_text()
        expected_suffix = workflow.split("\n          )\n", 1)[1].split("\n          CONTAINER", 1)[0]
        for serial_status, mpi_status, trial_status, expected_status in (
            (1, 0, 0, 1),
            (0, 2, 0, 2),
            (0, 0, 1, 0),
        ):
            with self.subTest(serial=serial_status, mpi=mpi_status, trial=trial_status):
                test = dedent(f"""\
                    set -e
                    python() {{ echo TrialRan; return {trial_status}; }}
                    timed() {{
                      if [[ "$2" == mpi-communicators ]]; then
                        echo MpiRan
                        return {mpi_status}
                      fi
                    }}
                    AFFECTED_RUNTIME_PLAN=fixture
                    set +e
                    (
                      set -e
                      exit {serial_status}
                    )
                    """) + dedent(expected_suffix)
                run = subprocess.run(["bash"], input=test, text=True, capture_output=True)
                self.assertEqual(run.returncode, expected_status)
                self.assertIn("MpiRan", run.stdout)
                self.assertIn("TrialRan", run.stdout)

    def test_metadata_and_coverage_cannot_substitute_for_required_results(self):
        workflow = PR_WORKFLOW.read_text()
        required = workflow.split("\n  required:\n", 1)[1]
        needs = re.search(r"^    needs: \[(.*)\]$", required, re.MULTILINE).group(1).split(", ")
        self.assertEqual(set(needs), {*SUITES, "changes"})
        self.assertIn("if: always()", required)
        self.assertNotRegex(RUNTIME_WORKFLOW.read_text(), r"(?m)^\s+(?:needs|uses):.*\bcoverage\b")

        outputs = dict.fromkeys(SUITES, "false")
        outputs["runtime"] = "true"
        outputs["runtime_plan"] = json.dumps(self.PLAN)
        statuses = dict.fromkeys(SUITES, {"result": "skipped"})
        statuses["runtime"] = {"result": "success"}
        statuses["changes"] = {"result": "success", "outputs": outputs}
        for coverage in (None, {"result": "failure"}, {"result": "success", "percentage": 0}):
            all_jobs = {**statuses, "coverage": coverage}
            self.assertEqual(test_tutorial_ci.RequiredChecksTest.run_gate("pr.yml", {job: all_jobs[job] for job in needs}), 0)
        for actual in ("skipped", "cancelled", "failure"):
            self.assertNotEqual(
                test_tutorial_ci.RequiredChecksTest.run_gate("pr.yml", {**statuses, "runtime": {"result": actual}}), 0,
            )
        self.assertNotEqual(
            test_tutorial_ci.RequiredChecksTest.run_gate("pr.yml", {name: job for name, job in statuses.items()
                                                    if name != "runtime"}), 0,
        )


class RuntimeTimingTest(unittest.TestCase):
    def setUp(self):
        resources = ExitStack()
        self.addCleanup(resources.close)
        self.temp = resources.enter_context(tempfile.TemporaryDirectory())
        self.root = Path(self.temp)
        resources.enter_context(patch.dict("os.environ", {
            "GITHUB_REPOSITORY": "dealii/py-dealii",
            "GITHUB_SHA": "a" * 40,
            "GITHUB_RUN_ID": "123",
            "GITHUB_RUN_ATTEMPT": "2",
            "GITHUB_JOB": "runtime",
            "CANDIDATE_TREE": "b" * 40,
        }))

    def test_build_and_execution_use_real_exit_codes(self):
        report = self.root / "runtime-timing.jsonl"
        for phase, status in (("build", 0), ("execution", 4)):
            code = runtime_timing.run(report, phase, "sample", [sys.executable, "-c", f"raise SystemExit({status})"])
            self.assertEqual(code, status)
        build, execution = map(json.loads, report.read_text().splitlines())
        self.assertEqual((build["phase"], build["outcome"]), ("build", "passed"))
        self.assertEqual((execution["phase"], execution["outcome"]), ("execution", "failed"))
        self.assertGreater(build["duration_seconds"], 0)
        self.assertEqual(execution["exit_code"], 4)
        self.assertEqual(execution["attempt"], 2)
        self.assertEqual(execution["candidate_tree"], "b" * 40)

    def test_timing_write_failure_does_not_replace_required_result(self):
        with patch.object(runtime_timing, "append", side_effect=OSError("report unavailable")):
            code = runtime_timing.run(self.root, "execution", "sample",
                                      [sys.executable, "-c", "raise SystemExit(4)"])
        self.assertEqual(code, 4)

    def test_command_that_did_not_start_has_no_duration(self):
        report = self.root / "runtime-timing.jsonl"
        code = runtime_timing.run(report, "build", "sample", [str(self.root / "missing")])
        record = json.loads(report.read_text())
        self.assertEqual(code, 127)
        self.assertEqual(record["outcome"], "unavailable")
        self.assertIsNone(record["duration_seconds"])

    def test_skipped_trial_has_a_reason_and_no_duration(self):
        report = self.root / "focused-runtime.json"
        plan = {"mode": "full", "reason": "Shared input changed.", "selectors": []}
        trial.measure_trial(plan, self.root / "junit.xml", timing=report, full_status=0)
        record = json.loads(report.read_text())
        self.assertEqual(record["outcome"], "skipped")
        self.assertEqual(record["reason"], plan["reason"])
        self.assertIsNone(record["duration_seconds"])
        self.assertEqual(record["full_exit_code"], 0)

    def test_timeout_preserves_advisory_and_required_outcomes(self):
        report = self.root / "focused-runtime.json"
        plan = {"mode": "focused", "reason": "Mapped input.", "selectors": ["test_example.py"]}
        with patch.object(trial, "reuse_key", return_value="fingerprint"):
            with patch.object(trial, "run_trial", side_effect=subprocess.TimeoutExpired("pytest", 360)):
                with self.assertRaises(subprocess.TimeoutExpired):
                    trial.measure_trial(plan, self.root / "junit.xml", timing=report, full_status=1)
        record = json.loads(report.read_text())
        self.assertEqual(record["outcome"], "timed_out")
        self.assertIsNotNone(record["duration_seconds"])
        self.assertIsNone(record["executed_cases"])
        self.assertEqual(record["full_exit_code"], 1)
