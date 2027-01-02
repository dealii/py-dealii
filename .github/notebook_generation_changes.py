"""Select notebook generation and execution checks for tool and catalog input changes."""

from pathlib import Path, PurePosixPath
import sys


REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY))
from scripts.guide_catalog import GUIDES, SCHEMA as GUIDE_SCHEMA, read_effective_catalog
from scripts.tutorial_catalog import CATALOG
TOOL_FILES = {
    ".github/notebook_generation_changes.py",
    ".github/workflows/notebook-generation.yml",
    "scripts/generate_notebooks.py",
    "scripts/guide_catalog.py",
    "scripts/notebook_execution.py",
    "scripts/notebook_kernel.py",
    "scripts/notebook_mpi.py",
    "scripts/notebook_reuse.py",
    "scripts/notebook_series.py",
    "scripts/notebook_webm.py",
    "scripts/requirements-notebook-execution.txt",
    "scripts/tests/test_execute_notebooks.py",
    "scripts/tests/test_notebook_mpi.py",
    "scripts/tests/test_notebook_series.py",
    "site/catalog/executed-manifest.schema.json",
    "scripts/requirements-notebooks.txt",
    "scripts/tests/test_generate_notebooks.py",
    "site/catalog/README.md",
    CATALOG, GUIDES, GUIDE_SCHEMA,
    "scripts/tutorial_catalog.py",
    "site/catalog/upstream.json",
    "site/catalog/schema.json",
    "site/catalog/refresh.py",
}
IMAGE_INPUTS = {
    CATALOG, GUIDES, GUIDE_SCHEMA,
    "scripts/tutorial_catalog.py",
    "site/catalog/upstream.json",
    "scripts/generate_notebooks.py",
    "scripts/guide_catalog.py",
    "scripts/notebook_execution.py",
    "scripts/notebook_kernel.py",
    "scripts/notebook_mpi.py",
    "scripts/tests/test_notebook_mpi.py",
    "scripts/notebook_reuse.py",
    "scripts/notebook_series.py",
    "scripts/notebook_webm.py",
}


def affects_notebook_image_inputs(paths, repository=REPOSITORY, *, revisions=None, changed_examples=None):
    if IMAGE_INPUTS.intersection(paths):
        return True
    if changed_examples is None:
        changed_examples = catalog_example_changes(paths, repository, revisions)
    return bool(changed_examples)


def affects_notebook_generation(paths, repository=REPOSITORY, *, revisions=None, changed_examples=None):
    if TOOL_FILES.intersection(paths) or any(
        path.startswith("scripts/tests/fixtures/notebook_execution/") for path in paths
    ):
        return True
    if changed_examples is None:
        changed_examples = catalog_example_changes(paths, repository, revisions)
    return bool(changed_examples)


def example_inputs(entry):
    source = PurePosixPath(entry.get("python") or entry["source"])
    return {source.as_posix(), source.with_name("notebook.json").as_posix(),
            *(item["path"] for item in entry["inputs"])}


def catalog_example_changes(paths, repository=REPOSITORY, revisions=None):
    paths = set(paths) - {""}
    if not paths:
        return set()
    if revisions is None:
        entries = read_effective_catalog(repository)["entries"]
    else:
        entries = (record["metadata"] for revision in revisions if revision is not None
                   for record in revision["entries"].values())
    return set().union(*(paths & example_inputs(entry) for entry in entries
                         if entry.get("status") in {"implemented", "published"}))
