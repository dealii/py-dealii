"""Regression coverage for the native pytest adapter without a deal.II build."""

from collections import Counter
import re
import shutil
import sys
from types import SimpleNamespace

import pytest

import native_cases
from scripts.native_test import ProcessResult, run_process


def test_native_inventory_matches_ctest_registrations():
    assert native_cases.SUITES.keys() == native_cases.CASES.keys()
    for suite, project in native_cases.SUITES.items():
        cmake = native_cases.REPOSITORY / project.source / "CMakeLists.txt"
        registered = re.findall(r"add_test\s*\(\s*NAME\s+([\w-]+)", cmake.read_text())
        wrapped = set(native_cases.CASES[suite])
        direct = native_cases.DIRECT_PYTHON_CASES.get(suite, set())
        assert not wrapped & direct
        assert Counter(registered) == Counter(wrapped | direct), suite

    ids = [native_cases.case_id(suite, name)
           for suite, cases in native_cases.CASES.items() for name in cases]
    assert len(set(ids)) == len(ids)


def test_build_union_once_per_suite(monkeypatch, tmp_path):
    commands = []

    def successful(command, *, cwd, timeout):
        commands.append(command)
        return ProcessResult(tuple(command), str(cwd), "passed", 0, 0.0, "", "")

    monkeypatch.setattr(native_cases, "run_process", successful)
    options = {
        "native_build_root": str(tmp_path),
        "native_build_dir": [f"assembly={tmp_path / 'existing'}"],
        "native_cmake_arg": [],
        "native_build_timeout": 30,
        "native_test_timeout": 10,
        "native_allow_optional_skip": False,
    }
    selected = [{"suite": "assembly", "name": name}
                for name in ("assembly_scalar_cell", "assembly_vector_cell")]
    manager = native_cases.NativeBuilds(SimpleNamespace(getoption=options.__getitem__), selected)
    assert manager.prepare("assembly") == manager.prepare("assembly")
    assert len(commands) == 2
    assert commands[0][0:2] == ["cmake", "-S"]
    assert commands[1][0:3] == ["cmake", "--build", str(tmp_path / "existing")]
    assert commands[1][-3:] == ["--target", "scalar_cell_test", "vector_cell_test"]


def test_process_evidence_distinguishes_exit_timeout_and_missing_executable(tmp_path):
    result = run_process(
        [sys.executable, "-c", 'import sys; print("value"); print("detail", file=sys.stderr); sys.exit(12)'],
        cwd=tmp_path, timeout=5,
    )
    assert (result.status, result.returncode, result.stdout, result.stderr) == (
        "failed", 12, "value\n", "detail\n",
    )
    assert str(tmp_path) in result.reproducer

    timeout = run_process([sys.executable, "-c", "import time; time.sleep(30)"], cwd=tmp_path, timeout=0.1)
    assert (timeout.status, timeout.returncode) == ("timeout", None)

    unavailable = run_process([tmp_path / "absent"], cwd=tmp_path, timeout=5)
    assert (unavailable.status, unavailable.returncode) == ("unavailable", None)
    assert "absent" in unavailable.stderr


@pytest.mark.skipif(shutil.which("ctest") is None, reason="standalone CTest is not installed")
def test_ctest_exact_selector_rejects_empty_selection_and_broken_executable(tmp_path):
    (tmp_path / "CTestTestfile.cmake").write_text(
        f'add_test("good" "{sys.executable}" "-c" "print(42)")\n'
        f'add_test("good_neighbor" "{tmp_path / "neighbor"}")\n'
        f'add_test("broken" "{tmp_path / "expected_binary"}")\n',
        encoding="utf-8",
    )
    passed = native_cases.run_ctest(tmp_path, "good", 5)
    assert passed.status == "passed", passed.report()
    assert "42" in passed.stdout and "good_neighbor" not in passed.stdout
    empty = native_cases.run_ctest(tmp_path, "missing_case", 5)
    assert empty.status == "failed"
    assert "No tests were found" in empty.stdout + empty.stderr
    broken = native_cases.run_ctest(tmp_path, "broken", 5)
    assert broken.status == "failed"
    assert "expected_binary" in broken.stdout + broken.stderr
