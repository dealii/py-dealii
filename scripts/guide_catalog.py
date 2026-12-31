"""Read standalone Guides as shared notebook entry records."""

import json
from pathlib import PurePosixPath

if __package__:
    from .tutorial_catalog import safe_relative
else:
    from tutorial_catalog import safe_relative


GUIDES = "site/scripts/tutorial-guides.json"
SCHEMA = "site/catalog/guides.schema.json"
CHAPTER_ROUTES = {"tutorial": "tutorials", "gallery": "code-gallery"}


def registered_guides(raw):
    catalog = json.loads(raw)
    if isinstance(catalog, list):
        # Pages can compare with published trees from before the catalog was versioned.
        return catalog
    if catalog["schema_version"] != 1:
        raise ValueError("unsupported Guides catalog version")
    return catalog["entries"]


def read_registered_guides(repository):
    filename = repository / GUIDES
    return registered_guides(filename.read_bytes()) if filename.is_file() else []


def runnable_guides(repository, chapters):
    """Validate the live catalog without importing or executing guide sources."""
    filename = repository / GUIDES
    if not filename.is_file():
        return
    from jsonschema import Draft7Validator

    catalog = json.loads(filename.read_bytes())
    schema = json.loads((repository / SCHEMA).read_bytes())
    error = next(Draft7Validator(schema).iter_errors(catalog), None)
    if error is not None:
        raise ValueError(f"invalid Guides catalog at {error.json_path}: {error.message}")

    routes = {"guides", *CHAPTER_ROUTES.values()}
    routes.update(f"{CHAPTER_ROUTES[entry['collection']]}/{entry['slug']}" for entry in chapters)
    chapter_ids = {entry["id"] for entry in chapters}
    ids = set()
    for guide in catalog["entries"]:
        entry_id, route, source = (guide[key] for key in ("id", "route", "source"))
        if entry_id in ids or route in routes:
            raise ValueError(f"duplicate guide ID or route: {entry_id} ({route})")
        ids.add(entry_id)
        routes.add(route)
        if unknown := set(guide["related"]) - chapter_ids:
            raise ValueError(f"{entry_id}: unknown related chapter {min(unknown)}")
        paths = [source, *guide.get("downloads", [])]
        if "legacy_source" in guide:
            paths.append(guide["legacy_source"])
        if guide["status"] == "static":
            paths.extend(guide["inputs"])
        else:
            paths.extend(path for item in guide["inputs"] for path in (item["path"], item["target"]))
        if invalid := next((path for path in paths if not safe_relative(path)), None):
            raise ValueError(f"{entry_id}: unsafe relative path {invalid!r}")
        if guide["status"] == "static":
            continue
        if not PurePosixPath(source).is_relative_to(PurePosixPath("examples", "guides", entry_id)):
            raise ValueError(f"{entry_id}: expected its source under examples/guides/{entry_id}/")
        yield {**guide, "collection": "guide", "slug": entry_id, "python": source, "assets": []}
