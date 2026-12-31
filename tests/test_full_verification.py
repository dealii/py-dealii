"""Release preflight rejects stale, incomplete and superseded verification."""

from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import full_verification as verification


class FullVerificationTest(unittest.TestCase):
    def setUp(self):
        self.candidate = "a" * 40
        self.run = {
            "id": 123, "head_sha": self.candidate, "run_attempt": 2,
            "status": "completed", "conclusion": "success",
            "repository": {"full_name": verification.REPOSITORY},
            "path": verification.WORKFLOW, "event": "workflow_dispatch",
        }
        self.jobs = [{"name": verification.GATE, "conclusion": "success"}]
        self.jobs += [{"name": f"{suite} / check", "conclusion": "success"}
                      for suite in verification.SUITES[1:]]
        for suite in ("notebook", "dependencies"):
            self.jobs += [{"name": f"{suite} / build ({arch}, {runner})", "conclusion": "success"}
                          for arch, runner in (("amd64", "ubuntu-24.04"),
                                               ("arm64", "ubuntu-24.04-arm"))]
        self.artifacts = [{"name": f"{name}-2", "expired": False}
                          for name in ("full-verification", "full-runtime")]

    def preflight(self, *, last_run=None):
        replies = [self.run, {"jobs": self.jobs}, {"artifacts": self.artifacts}, last_run or self.run]
        with patch.object(verification, "api", side_effect=replies), redirect_stdout(io.StringIO()):
            verification.preflight(self.candidate, 123)

    def test_receives_current_exact_manual_or_nightly_success(self):
        self.preflight()
        self.run["event"] = "schedule"
        self.preflight()

    def test_green_run_for_previous_commit_is_ineligible(self):
        self.run["head_sha"] = "b" * 40
        with self.assertRaisesRegex(ValueError, "candidate commit"):
            self.preflight()

    def test_partial_run_is_ineligible(self):
        self.run["event"] = "pull_request"
        with self.assertRaisesRegex(ValueError, "complete suite"):
            self.preflight()

    def test_latest_attempt_must_pass(self):
        for conclusion in ("cancelled", "failure", "timed_out", "skipped"):
            with self.subTest(conclusion=conclusion):
                self.run["conclusion"] = conclusion
                with self.assertRaisesRegex(ValueError, "completed successfully"):
                    self.preflight()

    def test_required_suite_must_pass(self):
        self.jobs[verification.SUITES.index("docs")]["conclusion"] = "skipped"
        with self.assertRaisesRegex(ValueError, "reusable suite"):
            self.preflight()

    def test_arm_result_is_required(self):
        self.jobs.pop()
        with self.assertRaisesRegex(ValueError, "arm64 result"):
            self.preflight()

    def test_stale_artifact_cannot_cover_a_rerun(self):
        self.artifacts[0]["name"] = "full-verification-1"
        with self.assertRaisesRegex(ValueError, "evidence is absent"):
            self.preflight()

    def test_rerun_started_during_preflight(self):
        with self.assertRaisesRegex(ValueError, "new attempt"):
            self.preflight(last_run={**self.run, "run_attempt": 3})


if __name__ == "__main__":
    unittest.main()
