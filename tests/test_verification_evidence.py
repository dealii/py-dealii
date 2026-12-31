"""Contract tests using standalone evidence artifacts and no native runtime."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import sys
import unittest

from scripts.verification_evidence import (code_coverage, ingest_junit, read_json, reconcile,
                                           step7_measurements, validate)


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
FIXTURES = SCRIPTS / "fixtures/verification-evidence"
ORACLE = SCRIPTS.parent / "tests/reference/step7/v9.8.0.json"


class EvidenceTest(unittest.TestCase):
    def setUp(self):
        self.context = read_json(FIXTURES / "context.json")
        self.report = FIXTURES / "report.xml"
        self.passing = "tests.integration.test_step7::test_tracking"

    def test_junit_and_native_details_keep_exact_outcomes(self):
        evidence = ingest_junit(self.context, [self.report])
        by_name = {case["id"].split("::")[1]: case for case in evidence["cases"]}
        self.assertEqual(by_name["test_tracking"]["outcome"], "passed")
        self.assertEqual(by_name["test_load"]["outcome"], "failed")
        self.assertEqual(by_name["test_geometry"]["outcome"], "errored")
        self.assertEqual(by_name["test_terminal"]["outcome"], "timed_out")
        self.assertEqual(by_name["test_terminal"]["timings"]["execution_seconds"], 60.0)
        self.assertEqual(by_name["test_optional"]["outcome"], "skipped")
        self.assertEqual(by_name["test_optional"]["reason"], "Renderer unavailable in [path]")
        self.assertEqual(by_name["test_missing"]["outcome"], "missing")
        native = by_name["test_native[native_action]"]
        self.assertEqual(native["suite"], "action")
        self.assertEqual(native["timings"], {"build_seconds": 95.0, "execution_seconds": 3.1})
        self.assertEqual(evidence["coverage"]["execution"], {"executed": 5, "eligible": 7})
        self.assertEqual(evidence["coverage"]["code"], [])
        self.assertEqual(evidence["coverage"]["measurements"]["expected"], 2)
        serialized = json.dumps(evidence)
        for private in ("/private/", "<script>", "must not be published", "Detailed private output"):
            self.assertNotIn(private, serialized)

    def test_native_build_timeout_has_no_execution_duration(self):
        identifier = "tests.native_cases::test_native[native_action]"
        self.context["cases"] = [{"id": identifier}]
        with TemporaryDirectory() as directory:
            report = Path(directory) / "build-timeout.xml"
            report.write_text(
                '<testsuite><testcase classname="tests.native_cases" '
                'name="test_native[native_action]" time="98"><properties>'
                '<property name="native_suite" value="action"/>'
                '<property name="native_phase" value="build"/>'
                '<property name="native_status" value="timeout"/>'
                '<property name="native_build_duration_seconds" value="98"/>'
                '</properties><failure message="Native build timed out"/></testcase></testsuite>',
                encoding="utf-8",
            )
            evidence = ingest_junit(self.context, [report])
        case, = evidence["cases"]
        self.assertEqual(case["outcome"], "timed_out")
        self.assertEqual(case["reason"], "Native build timed out")
        self.assertFalse(case["attempted"])
        self.assertEqual(case["timings"], {"build_seconds": 98.0, "execution_seconds": None})

    def test_partial_selection_and_cancelled_job_are_not_successes(self):
        self.context["run"]["scope"] = {"kind": "partial", "selector": "Changed runtime case"}
        self.context["cases"] = [
            {"id": self.passing},
            {"id": "tests.integration.test_vector::test_load", "selected": False,
             "selection_reason": "No affected vector code"},
        ]
        self.context["job_outcome"] = "cancelled"
        partial = ingest_junit(self.context, [])
        self.assertEqual(partial["coverage"]["execution"], {"executed": 0, "eligible": 1})
        records = {case["outcome"]: case for case in partial["cases"]}
        self.assertEqual(records["cancelled"]["reason"], "Job cancelled before reporting")
        self.assertEqual(records["deselected"]["reason"], "No affected vector code")
        self.context["job_outcome"] = "timed_out"
        timed_out = ingest_junit(self.context, [])
        self.assertEqual(timed_out["coverage"]["execution"], {"executed": 0, "eligible": 1})
        self.assertTrue(any(case["outcome"] == "timed_out" for case in timed_out["cases"]))

    def test_step7_quantities_and_independent_code_coverage(self):
        evidence = ingest_junit(self.context, [self.report])
        reference = read_json(ORACLE)
        candidate = {"studies": {
            name: [{**row, "cpp_precision": row["errors"]} for row in rows[:3]]
            for name, rows in reference["studies"].items()
        }}
        fragment = step7_measurements(self.context, self.passing, candidate, reference)
        metrics = [{
            "language": "C++", "tool": "gcovr", "kind": "lines", "covered": 0, "total": 20,
            "revision": self.context["run"]["revision"],
        }]
        code = code_coverage(self.context, metrics)
        with self.assertRaisesRegex(ValueError, "impossible counts"):
            code_coverage(self.context, [{**metrics[0], "covered": 21}])
        combined = reconcile([code, evidence, fragment])
        self.assertEqual(reconcile([fragment, evidence, code]), combined)
        self.assertEqual(len(combined["measurements"]), 12)
        self.assertEqual(len(combined["measurements"][0]["sequence"]), 3)
        self.assertEqual(combined["measurements"][0]["reference"]["type"], "independent_cpp")
        self.assertEqual(combined["coverage"]["code"][0]["covered"], 0)
        self.assertEqual(combined["coverage"]["execution"]["executed"], 5)
        self.assertEqual(combined["coverage"]["measurements"]["matched"], 1)
        self.assertEqual(combined["coverage"]["measurements"]["missing"][0]["name"], "one missing diagnostic")

        corrupted = deepcopy(fragment)
        corrupted["measurements"][0]["actual"] = float("nan")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            reconcile([evidence, corrupted])
        corrupted["measurements"][0]["actual"] = -1.0
        with self.assertRaisesRegex(ValueError, "final sequence sample"):
            reconcile([evidence, corrupted])
        with self.assertRaisesRegex(ValueError, "nonempty case inventory"):
            reconcile([fragment])
        orphan = deepcopy(fragment)
        orphan["measurements"][0]["case_id"] = "tests::unregistered"
        with self.assertRaisesRegex(ValueError, "measurement lacks a case"):
            reconcile([evidence, orphan])

    def test_reject_mixed_scopes_attempts_identity_and_duplicate_cases(self):
        evidence = ingest_junit(self.context, [self.report])
        with self.assertRaisesRegex(ValueError, "duplicate case"):
            reconcile([evidence, evidence])
        for attribute, value in (("attempt", 2), ("revision", "1" * 40),
                                 ("scope", {"kind": "partial", "selector": "Runtime"})):
            with self.subTest(attribute=attribute):
                changed = deepcopy(evidence)
                changed["run"][attribute] = value
                with self.assertRaisesRegex(ValueError, "different runs"):
                    reconcile([evidence, changed])

        changed = deepcopy(evidence)
        changed["schema_version"] = 2
        with self.assertRaisesRegex(ValueError, "schema_version"):
            validate(changed)
        changed = deepcopy(evidence)
        changed["environments"][0]["toolchain"]["python"] = "3.11.0"
        with self.assertRaisesRegex(ValueError, "mismatched environment"):
            reconcile([evidence, changed])
        changed = deepcopy(evidence)
        changed["cases"][0]["source"]["job_id"] = 1
        with self.assertRaisesRegex(ValueError, "does not identify a job"):
            validate(changed)

    def test_requires_inventory_and_rejects_junit_outside_plan(self):
        self.context["cases"] = []
        with self.assertRaisesRegex(ValueError, "nonempty case inventory"):
            ingest_junit(self.context, [self.report])
        self.context["cases"] = [{"id": self.passing}]
        with self.assertRaisesRegex(ValueError, "outside the inventory"):
            ingest_junit(self.context, [self.report])

    def test_cli_writes_deterministic_evidence(self):
        args = [sys.executable, str(SCRIPTS / "verification_evidence.py"),
                "junit", "--metadata", str(FIXTURES / "context.json"), "--junit", str(self.report)]
        raw = subprocess.check_output(args)
        self.assertEqual(raw, subprocess.check_output(args))
        self.assertEqual(json.loads(raw), ingest_junit(self.context, [self.report]))


if __name__ == "__main__":
    unittest.main()
