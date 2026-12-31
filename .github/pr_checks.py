"""Select PR suites from NUL-delimited paths, including both sides of renames."""

import argparse
import json
from pathlib import Path, PurePosixPath
import sys

from api_changes import DIMENSION_CAPABILITIES, GENERATOR, affects_api_reference
from notebook_generation_changes import (
    IMAGE_INPUTS,
    TOOL_FILES,
    affects_notebook_generation,
    affects_notebook_image_inputs,
    catalog_example_changes,
)
from pr_runtime_checks import describe, runtime_input, runtime_plan
from tutorial_changes import CONTENT_ROOTS, git, registered_paths, report, snapshot


SUITES = ("compiler", "runtime", "notebook", "docs", "dependencies", "notebook_generation")
COMMON = {
    ".github/pr_checks.py", ".github/pr_runtime_checks.py", ".github/test_pr_checks.py",
    ".github/workflows/pr.yml", "pytest.ini", "conftest.py", "tests/conftest.py", "pyproject.toml",
}
CODE_SUFFIXES = {".py", ".sh", ".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".cmake", ".mjs", ".js", ".ts"}


def unmapped_code(path):
    leaf = PurePosixPath(path)
    return (
        leaf.suffix in CODE_SUFFIXES
        or leaf.name in {"CMakeLists.txt", "Dockerfile"}
        or path.startswith(".github/workflows/") and leaf.suffix in {".yaml", ".yml"}
    )


def selection(paths, *, tutorials=None, revisions=None):
    paths = set(paths) - {""}
    reasons = {name: set() for name in SUITES}

    def add(name, reason):
        reasons[name].add(reason)

    if COMMON.intersection(paths):
        return {name: {"Shared PR infrastructure"} for name in SUITES}, True

    changed_examples = catalog_example_changes(paths, revisions=revisions)
    if tutorials is None:
        tutorials = bool(registered_paths().intersection(paths)) or any(
            path.startswith(CONTENT_ROOTS) for path in paths
        )
    if tutorials or changed_examples:
        add("docs", "Changed tutorial publication inputs")

    unknown = False
    for path in paths:
        owned = False

        def match(name, reason, condition):
            nonlocal owned
            if condition:
                add(name, reason)
                owned = True

        match("dependencies", "Dependency workflow, dependency contract or package manifest", path in {
            ".github/workflows/dependencies.yml",
            ".github/workflows/dependencies-check.yml",
            "compiler/pyproject.toml",
            "runtime/pyproject.toml",
            "tests/integration/test_solve.py",
            "tests/jit/test_ufl_kernel.py",
        } or path.startswith(".github/dependencies/"))
        match("compiler", "Standalone compiler, fixture, form or JIT inputs", path in {
            ".github/workflows/compiler.yml",
            "docs/reference/ufl.md",
            GENERATOR,
            "tests/documentation/test_manual_api.py",
        } or path.startswith(("compiler/", "tests/fixtures/", "tests/forms/", "tests/jit/")))
        match("runtime", "Installed runtime, affected tests or an executable example", path in {
            ".github/workflows/runtime.yml",
            ".github/dependencies/pull-image.sh",
            "docker/Dockerfile",
            "docs/adaptive-contract.md",
            "docs/reference/python.md",
            "scripts/native_test.py",
            GENERATOR,
            DIMENSION_CAPABILITIES,
        } or path.startswith(("compiler/", "runtime/", "tests/", "examples/")))
        match("notebook", "Notebook image, package or image-input workflow", path in {
            ".github/workflows/notebook.yml",
            ".github/workflows/notebook-check.yml",
            ".github/dependencies/pull-image.sh",
        } or path.startswith(("docker/", "notebooks/", "compiler/", "runtime/")))
        match("docs", "Manual, API metadata or publication workflow", affects_api_reference(path) or path in {
            ".github/workflows/docs.yml",
            ".github/workflows/pages.yml",
            ".github/pages_publication.py",
            ".github/tutorial_changes.py",
            ".github/test_tutorial_ci.py",
            ".github/pages_execution.sh",
            "scripts/notebook_reuse.py",
            "README.md",
        } or path.startswith(("docs/", "site/")))
        known_notebook_input = path in TOOL_FILES or path in IMAGE_INPUTS or path.startswith(
            "scripts/tests/fixtures/notebook_execution/"
        )
        if not owned and not known_notebook_input and path not in changed_examples and unmapped_code(path):
            unknown = True

    if changed_examples:
        add("runtime", "Declared executable tutorial or input changed")
    if affects_notebook_generation(paths, changed_examples=changed_examples):
        add("notebook_generation", "Notebook generator, catalog or registered example inputs")
    if affects_notebook_image_inputs(paths, changed_examples=changed_examples):
        add("notebook", "Notebook startup index or registered example inputs")
    if unknown:
        for name in SUITES:
            add(name, "Unmapped code changed")
    unmapped_input = any(not runtime_input(path) for path in changed_examples)
    return {name: why for name, why in reasons.items() if why}, unknown or unmapped_input


def select(paths, *, tutorials=None, revisions=None):
    reasons, _ = selection(paths, tutorials=tutorials, revisions=revisions)
    return set(reasons)


def selection_summary(reasons, plan):
    lines = ["## Pull request checks", ""]
    for name in SUITES:
        why = reasons.get(name)
        if why:
            lines.append(f"- **{name}** runs for " + ", ".join(reason[0].lower() + reason[1:]
                                                               for reason in sorted(why)))
        else:
            lines.append(f"- **{name}** is deselected.")
    lines += ["", "### Runtime trial", "", describe(plan),
              "", "The full selected suites still determine the required result."]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revisions", nargs=2, metavar=("BASE", "CANDIDATE"))
    parser.add_argument("--summary", type=Path, help="append a human-readable selection and propose a runtime trial")
    args = parser.parse_args()
    paths = sys.stdin.buffer.read().decode(errors="surrogateescape").split("\0")
    tutorials = None
    revisions = None
    candidate_files = None
    if args.revisions:
        before, after = map(snapshot, args.revisions)
        revisions = (before, after)
        tutorials = before != after
        print(report(before, after), file=sys.stderr)
        if args.summary:
            candidate_files = set(git("ls-tree", "-r", "--name-only", "-z", args.revisions[1])
                                  .decode(errors="surrogateescape").split("\0"))
    reasons, conservative = selection(paths, tutorials=tutorials, revisions=revisions)
    for name in SUITES:
        print(f"{name}={str(name in reasons).lower()}")
    if args.summary:
        plan = runtime_plan(paths, runtime="runtime" in reasons, candidate_files=candidate_files,
                            conservative=conservative)
        print("runtime_plan=" + json.dumps(plan, separators=(",", ":")))
        with args.summary.open("a", encoding="utf-8", errors="backslashreplace") as summary:
            summary.write(selection_summary(reasons, plan))


if __name__ == "__main__":
    main()
