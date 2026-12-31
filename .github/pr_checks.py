"""Select PR suites from NUL-delimited paths, including both sides of renames."""

import argparse
import sys

from api_changes import DIMENSION_CAPABILITIES, GENERATOR, affects_api_reference
from notebook_generation_changes import affects_notebook_generation, affects_notebook_image_inputs
from tutorial_changes import CONTENT_ROOTS, registered_paths, report, snapshot


def select(paths, *, tutorials=None, revisions=None):
    paths = set(paths)
    all_suites = {".github/pr_checks.py", ".github/workflows/pr.yml"}
    if all_suites.intersection(paths):
        return {"compiler", "runtime", "notebook", "docs", "dependencies", "notebook_generation"}

    if tutorials is None:
        tutorials = bool(registered_paths().intersection(paths)) or any(
            path.startswith(CONTENT_ROOTS) for path in paths
        )
    suites = {"docs"} if tutorials else set()
    for path in paths:
        if path in {
            ".github/workflows/dependencies.yml",
            ".github/workflows/dependencies-check.yml",
            "compiler/pyproject.toml",
            "runtime/pyproject.toml",
            "tests/integration/test_solve.py",
            "tests/jit/test_ufl_kernel.py",
        } or path.startswith(".github/dependencies/"):
            suites.add("dependencies")
        if path in {
            ".github/workflows/compiler.yml",
            "docs/reference/ufl.md",
            GENERATOR,
            "tests/documentation/test_manual_api.py",
        } or path.startswith(
            ("compiler/", "tests/fixtures/", "tests/forms/", "tests/jit/")
        ):
            suites.add("compiler")
        if path in {
            ".github/workflows/runtime.yml",
            ".github/dependencies/pull-image.sh",
            "docker/Dockerfile",
            "docs/adaptive-contract.md",
            "docs/reference/python.md",
            GENERATOR,
            DIMENSION_CAPABILITIES,
        } or path.startswith(
            ("compiler/", "runtime/", "tests/", "examples/")
        ):
            suites.add("runtime")
        if path in {
            ".github/workflows/notebook.yml",
            ".github/workflows/notebook-check.yml",
            ".github/dependencies/pull-image.sh",
        } or path.startswith(
            ("docker/", "notebooks/", "compiler/", "runtime/")
        ):
            suites.add("notebook")
        if affects_api_reference(path) or path in {
            ".github/workflows/docs.yml",
            ".github/workflows/pages.yml",
            ".github/pages_publication.py",
            ".github/tutorial_changes.py",
            ".github/test_tutorial_ci.py",
            ".github/pages_execution.sh",
            "scripts/notebook_reuse.py",
            "README.md",
        } or path.startswith(
            ("docs/", "site/")
        ):
            suites.add("docs")
    if affects_notebook_generation(paths, revisions=revisions):
        suites.add("notebook_generation")
    if affects_notebook_image_inputs(paths, revisions=revisions):
        suites.add("notebook")
    return suites


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revisions", nargs=2, metavar=("BASE", "HEAD"))
    args = parser.parse_args()
    paths = sys.stdin.buffer.read().decode(errors="surrogateescape").split("\0")
    tutorials = None
    revisions = None
    if args.revisions:
        before, after = map(snapshot, args.revisions)
        revisions = (before, after)
        tutorials = before != after
        print(report(before, after), file=sys.stderr)
    selected = select(paths, tutorials=tutorials, revisions=revisions)
    for name in ("compiler", "runtime", "notebook", "docs", "dependencies", "notebook_generation"):
        print(f"{name}={str(name in selected).lower()}")
