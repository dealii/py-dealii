"""Regression cases for independent source-level coverage counters."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import code_coverage as coverage


def test_relocated_python_source_includes_unexecuted_package_file(tmp_path):
    locations = {"dealii": tmp_path / "dealii", "dealii_ufl": tmp_path / "dealii_ufl"}
    data = {"files": {}}
    manifest = {"files": {}}
    for package, executed in (("dealii", [1]), ("dealii_ufl", [])):
        locations[package].mkdir()
        path = locations[package] / "__init__.py"
        path.write_text("answer = 42\n")
        name = f"{coverage.PYTHON_ROOTS[package]}/__init__.py"
        manifest["files"][name] = coverage.source_info(path)
        data["files"][str(path)] = {
            "executed_lines": executed, "missing_lines": [] if executed else [1], "excluded_lines": [],
            "summary": {"num_statements": 1, "covered_lines": len(executed), "missing_lines": 1 - len(executed)},
        }
    records = coverage.python_coverage(data, manifest, locations, tmp_path)
    assert coverage.packages(records) == {"dealii": {"covered": 1, "total": 1},
                                         "dealii_ufl": {"covered": 0, "total": 1}}
    package = locations["dealii_ufl"] / "__init__.py"
    package.write_text("answer = 43\n")
    with pytest.raises(ValueError, match="differs from checkout"):
        coverage.python_coverage(data, manifest, locations, tmp_path)
    data["files"].pop(str(package))
    with pytest.raises(ValueError, match="missing packaged source"):
        coverage.python_coverage(data, manifest, locations, tmp_path)


def test_native_eligible_lines_are_unioned_across_objects(tmp_path):
    name = "runtime/cpp/example.hh"
    source = tmp_path / name
    source.parent.mkdir(parents=True)
    source.write_text("one\ntwo\nthree\n")
    manifest = {"files": {name: coverage.source_info(source)}}

    def document(hits):
        return {"current_working_directory": str(tmp_path), "files": [
            {"file": str(source), "lines": [
                {"line_number": number, "count": count} for number, count in enumerate(hits, 1)
            ]},
            {"file": "/external/third-party.cc", "lines": [{"line_number": 1, "count": 9}]},
        ]}

    assert coverage.gcc_coverage([document([3, 0, 0]), document([0, 4, 0])], manifest, tmp_path) == {
        name: {"eligible": [1, 2, 3], "covered": [1, 2]},
    }
    with pytest.raises(ValueError, match="invalid GCC coverage counter"):
        coverage.gcc_coverage([document([1, -1, 0])], manifest, tmp_path)
    with pytest.raises(ValueError, match="binding counters"):
        coverage.gcc_reports(tmp_path, "gcov").__next__()


def test_zero_coverage_requires_eligible_lines_and_correct_revision():
    name = "runtime/cpp/example.cc"
    manifest = {"revision": "a" * 40, "files": {name: {"lines": 2}}}
    report = {"revision": "a" * 40, "language": "cpp", "tool": "gcov 12",
              "files": {name: {"eligible": [1, 2], "covered": []}}}
    assert coverage.validate_measurement(report, manifest, "cpp") == report
    with pytest.raises(ValueError, match="wrong revision"):
        coverage.validate_measurement({**report, "revision": "b" * 40}, manifest, "cpp")
    with pytest.raises(ValueError, match="no eligible"):
        coverage.validate_measurement({**report, "files": {name: {"eligible": [], "covered": []}}}, manifest, "cpp")


def test_baseline_requires_current_successful_upstream_attempt():
    revision = "a" * 40
    digest = "sha256:" + "d" * 64
    report = {
        "status": "reported", "trusted": True, "revision": revision, "run_id": 25, "attempt": 2,
        "language": "cpp", "tool": "gcov 12", "image_digest": digest, "workload": "full", "schema_version": 1,
        "totals": {"covered": 1, "total": 2},
        "files": {"runtime/cpp/example.cc": {"eligible": [1, 2], "covered": [1]}},
    }
    run = {"status": "completed", "conclusion": "success", "head_sha": revision, "id": 25, "run_attempt": 2,
           "head_branch": "main", "event": "push", "head_repository": {"full_name": "dealii/py-dealii"}}
    assert coverage.trusted_baseline(report, run, revision, report, digest) == report
    for changes, reason in (({"conclusion": "failure"}, "did not pass"),
                            ({"run_attempt": 3}, "stale"), ({"event": "pull_request"}, "upstream main")):
        with pytest.raises(ValueError, match=reason):
            coverage.trusted_baseline(report, {**run, **changes}, revision, report, digest)


def test_changed_line_scope_handles_added_and_removed_lines():
    old, new = coverage.hunk_lines("""diff --git a/runtime/cpp/a.cc b/runtime/cpp/a.cc
--- a/runtime/cpp/a.cc
+++ b/runtime/cpp/a.cc
@@ -2,2 +2 @@
-vanished
-replaced
+new
""")
    name = "runtime/cpp/a.cc"
    assert old == {name: {2, 3}}
    assert new == {name: {2}}
    assert coverage.changed_counts({name: {"eligible": [1, 2, 3], "covered": [1, 2]}}, old) == {
        "covered": 1, "total": 2,
    }
