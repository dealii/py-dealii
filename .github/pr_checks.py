"""Select PR suites from NUL-delimited paths, including both sides of renames."""

import sys


def select(paths):
    all_suites = {".github/pr_checks.py", ".github/workflows/pr.yml"}
    if all_suites.intersection(paths):
        return {"compiler", "runtime", "notebook", "docs"}

    suites = set()
    for path in paths:
        if path in {
            ".github/workflows/compiler.yml",
            "docs/reference/ufl.md",
            "tests/documentation/test_manual_api.py",
        } or path.startswith(
            ("compiler/", "tests/fixtures/", "tests/forms/", "tests/jit/")
        ):
            suites.add("compiler")
        if path in {
            ".github/workflows/runtime.yml",
            "docs/adaptive-contract.md",
            "docs/reference/python.md",
        } or path.startswith(
            ("compiler/", "runtime/", "tests/", "examples/")
        ):
            suites.add("runtime")
        if path == ".github/workflows/notebook.yml" or path.startswith(
            ("docker/", "notebooks/", "compiler/", "runtime/")
        ):
            suites.add("notebook")
        if path in {
            ".github/workflows/docs.yml", ".github/workflows/pages.yml", "README.md"
        } or path.startswith(
            ("docs/", "site/", "examples/", "notebooks/")
        ):
            suites.add("docs")
    return suites


if __name__ == "__main__":
    selected = select(sys.stdin.buffer.read().decode(errors="surrogateescape").split("\0"))
    for name in ("compiler", "runtime", "notebook", "docs"):
        print(f"{name}={str(name in selected).lower()}")
