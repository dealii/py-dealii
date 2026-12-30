"""Select notebook generation and execution checks for tool and catalog input changes."""

import json
from pathlib import Path


CATALOG = "site/catalog/catalog.json"
REPOSITORY = Path(__file__).resolve().parents[1]
TOOL_FILES = {
    ".github/notebook_generation_changes.py",
    ".github/workflows/notebook-generation.yml",
    "scripts/generate_notebooks.py",
    "scripts/notebook_execution.py",
    "scripts/notebook_kernel.py",
    "scripts/notebook_reuse.py",
    "scripts/requirements-notebook-execution.txt",
    "scripts/tests/test_execute_notebooks.py",
    "site/catalog/executed-manifest.schema.json",
    "scripts/requirements-notebooks.txt",
    "scripts/tests/test_generate_notebooks.py",
    "site/catalog/README.md",
    CATALOG,
    "site/catalog/schema.json",
    "site/catalog/upstream.json",
}
IMAGE_INPUTS = {
    CATALOG,
    "scripts/generate_notebooks.py",
    "scripts/notebook_execution.py",
    "scripts/notebook_kernel.py",
    "scripts/notebook_reuse.py",
}


def affects_notebook_image_inputs(paths, repository=REPOSITORY):
    return bool(IMAGE_INPUTS.intersection(paths)) or uses_catalog_examples(paths, repository)


def affects_notebook_generation(paths, repository=REPOSITORY):
    if TOOL_FILES.intersection(paths) or any(
        path.startswith("scripts/tests/fixtures/notebook_execution/") for path in paths
    ):
        return True
    return uses_catalog_examples(paths, repository)


def uses_catalog_examples(paths, repository):
    examples = {path for path in paths if path.startswith("examples/")}
    if not examples:
        return False
    catalog = json.loads((repository / CATALOG).read_bytes())
    for entry in catalog["entries"]:
        if entry["status"] in {"implemented", "published"}:
            if examples.intersection([entry["python"], *(item["path"] for item in entry["inputs"])]):
                return True
    return False
