"""Select notebook generation and execution checks for tool and catalog input changes."""

from pathlib import Path, PurePosixPath
import sys


REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY))
from scripts.guide_catalog import GUIDES, SCHEMA as GUIDE_SCHEMA, read_registered_guides
from scripts.tutorial_catalog import CATALOG, read_catalog
TOOL_FILES = {
    ".github/notebook_generation_changes.py",
    ".github/workflows/notebook-generation.yml",
    "scripts/generate_notebooks.py",
    "scripts/guide_catalog.py",
    "scripts/notebook_execution.py",
    "scripts/notebook_kernel.py",
    "scripts/notebook_reuse.py",
    "scripts/requirements-notebook-execution.txt",
    "scripts/tests/test_execute_notebooks.py",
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
    "scripts/notebook_reuse.py",
}


def affects_notebook_image_inputs(paths, repository=REPOSITORY, *, revisions=None):
    return bool(IMAGE_INPUTS.intersection(paths)) or uses_catalog_examples(paths, repository, revisions)


def affects_notebook_generation(paths, repository=REPOSITORY, *, revisions=None):
    if TOOL_FILES.intersection(paths) or any(
        path.startswith("scripts/tests/fixtures/notebook_execution/") for path in paths
    ):
        return True
    return uses_catalog_examples(paths, repository, revisions)


def example_inputs(entry):
    if entry.get("collection") == "guide":
        return {entry["source"], *(item["path"] for item in entry["inputs"])}
    source = PurePosixPath(entry["python"])
    return {source.as_posix(), source.with_name("notebook.json").as_posix(),
            *(item["path"] for item in entry["inputs"])}


def uses_catalog_examples(paths, repository, revisions=None):
    examples = {path for path in paths if path.startswith("examples/")}
    if not examples:
        return False
    if revisions is None:
        entries = [*read_catalog(repository)["entries"],
                   *({**guide, "collection": "guide"} for guide in read_registered_guides(repository))]
    else:
        entries = (record["metadata"] for revision in revisions if revision is not None
                   for record in revision["entries"].values())
    return any(examples & example_inputs(entry) for entry in entries
               if entry.get("status") in {"implemented", "published"})
