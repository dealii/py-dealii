"""Compare the registered tutorial inputs in two committed Git trees."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.guide_catalog import GUIDES, discovered_lessons, read_effective_catalog, registered_guides, related_links
from scripts.tutorial_catalog import CATALOG, effective_catalog


CONTENT_ROOTS = ("docs/tutorials/", "docs/code-gallery/", "site/src/pages/verification/")
COLLECTION_ROUTES = {"tutorial": "tutorials", "gallery": "code-gallery", "guide": "guides", "native": "native-tutorials"}
EXECUTION_ROOTS = ("compiler/src/", "runtime/cpp/", "runtime/python/")
PUBLICATION_FILES = {
    ".github/project_status.py",
    ".github/verification_publication.py",
    "docs/verification-studies.md",
    "scripts/verification-evidence.schema.json",
    "scripts/verification_observations.py",
    "site/scripts/verification-studies.mjs",
    ".github/project-status-requirements.txt",
    "compiler/pyproject.toml",
    "docker/Dockerfile",
    "docker/ci/stage-notebook-mpi.sh",
    "runtime/CMakeLists.txt",
    "runtime/pyproject.toml",
    "scripts/generate_notebooks.py",
    "scripts/guide_catalog.py",
    "scripts/notebook_execution.py",
    "scripts/notebook_kernel.py",
    "scripts/notebook_mpi.py",
    "scripts/notebook_reuse.py",
    "scripts/notebook_series.py",
    "scripts/notebook_webm.py",
    "scripts/tutorial_catalog.py",
    "site/astro.config.mjs",
    "site/catalog/guides.schema.json",
    "site/catalog/pages.mjs",
    "site/catalog/schema.json",
    "site/catalog/executed-manifest.schema.json",
    "site/catalog/tutorial-map.mjs",
    "site/catalog/validate.mjs",
    "site/scripts/guide-catalog.mjs",
    "site/scripts/manual.mjs",
    "site/scripts/guides.mjs",
    "site/scripts/notebook-artifacts.mjs",
    "site/scripts/notebook-chapters.mjs",
    "site/scripts/notebook-downloads.mjs",
    "site/scripts/notebook-site.mjs",
    "site/scripts/page-render-cache.mjs",
    "site/src/components/TutorialMap.astro",
    "site/src/components/Hero.astro",
    "site/src/components/SiteTitle.astro",
    "site/src/components/TutorialPageTitle.astro",
    "site/src/components/tutorial-map.ts",
    "site/src/styles/site.css",
    "site/src/content/docs/index.mdx",
}


def git(*args):
    return subprocess.check_output(["git", *args])


def guide_paths(guide):
    paths = {guide["source"], *guide.get("downloads", ()),
             *(item if isinstance(item, str) else item["path"] for item in guide["inputs"])}
    if "legacy_source" in guide:
        paths.add(guide["legacy_source"])
    return paths


def catalog_paths(entry):
    paths = {*entry["assets"], *(source["path"] for source in entry["inputs"])}
    paths.update(path for path in (entry.get("python"), entry.get("page")) if path)
    return paths


def registered_paths():
    root = Path(__file__).resolve().parents[1]
    catalog = read_effective_catalog(root)
    return set().union(*(guide_paths(entry) if entry["collection"] == "guide"
                         else catalog_paths(entry) for entry in catalog["entries"]))


def catalog_entries(catalog):
    """Include the reading links for both ends of each catalog edge."""
    def route(entry):
        return f"{COLLECTION_ROUTES[entry['collection']]}/{entry['slug']}"

    entries = catalog["entries"]
    labels = {entry["id"]: [route(entry), entry["id"], entry["title"]] for entry in entries}
    followups = {entry["id"]: [] for entry in entries}
    for entry in entries:
        for prerequisite in entry["prerequisites"]:
            followups[prerequisite].append(labels[entry["id"]])

    for entry in entries:
        metadata = {
            **entry,
            "read_before": [labels[prerequisite] for prerequisite in entry["prerequisites"]],
            "read_after": followups[entry["id"]],
        }
        yield route(entry), metadata, catalog_paths(entry)


def snapshot(revision):
    """Return each guide's metadata and tracked inputs, plus unassigned tutorial files."""
    files = {}
    for entry in git("ls-tree", "-r", "-z", revision, "--").split(b"\0"):
        if entry:
            info, path = entry.split(b"\t", 1)
            files[path.decode(errors="surrogateescape")] = info.decode()

    if GUIDES not in files and CATALOG not in files:
        return None

    entries = {}
    groups = {}
    guide_links = []
    assigned = set()

    def add_entry(slug, metadata, paths):
        if slug in entries:
            raise ValueError(f"Duplicate tutorial route: {slug}")
        assigned.update(paths)
        entries[slug] = {
            "metadata": metadata,
            "files": {path: files.get(path) for path in sorted(paths)},
        }

    def read(path):
        return git("show", f"{revision}:{path}")

    regular_files = {path for path, info in files.items() if info.startswith(("100644 ", "100755 "))}
    catalog = effective_catalog(json.loads(read(CATALOG)), regular_files, read) if CATALOG in files else {"entries": []}
    registered = registered_guides(read(GUIDES)) if GUIDES in files else []
    local = list(discovered_lessons(regular_files, read, [guide for guide in registered if "source" in guide]))
    chapters = {entry["id"]: entry for entry in [*catalog["entries"], *local]
                if entry["collection"] != "guide"}
    related_chapters = {entry["id"]: [entry["title"], entry["status"], entry["collection"], entry["slug"]]
                        for entry in chapters.values()}
    for slug, metadata, paths in catalog_entries(catalog):
        add_entry(slug, metadata, paths)
    for lesson in local:
        group = "Native tutorials" if lesson["collection"] == "native" else "Guides"
        groups.setdefault(group, []).append((lesson["order"], lesson["route"]))
        if lesson.get("landingLabel"):
            guide_links.append([lesson["route"], lesson["landingLabel"]])
        paths = guide_paths(lesson) if lesson["collection"] == "guide" else catalog_paths(lesson)
        add_entry(lesson["route"], {**lesson, "related_links": related_links(lesson, chapters, read)}, paths)
    if registered:
        for guide in registered:
            slug = guide["route"] if "route" in guide else guide["slug"]
            public = guide.get("status") != "implemented"
            if public:
                groups.setdefault(guide.get("group", "Guides"), []).append(slug)
                if guide.get("landingLabel"):
                    guide_links.append([slug, guide["landingLabel"]])
            metadata = guide if "route" in guide else {key: value for key, value in guide.items() if key != "inputs"}
            if "route" in guide:
                metadata = {**guide, "collection": "guide",
                            "related_links": [related_chapters.get(target.split("#", 1)[0])
                                              for target in guide["related"]]}
            add_entry(slug, metadata, guide_paths(guide))
    return {
        "entries": entries,
        "navigation": {"groups": groups, "tutorials_landing": guide_links},
        "unassigned": {
            path: info for path, info in files.items()
            if (path.startswith(CONTENT_ROOTS + EXECUTION_ROOTS) or path in PUBLICATION_FILES)
            and path not in assigned
        },
    }


def digest(manifest):
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def difference(before, after):
    """Explain additions, removals and changed inputs, including both sides of renames."""
    empty = {"entries": {}, "navigation": {}, "unassigned": {}}
    before = before if before is not None else empty
    after = after if after is not None else empty
    entries = {}
    catalog_landings = set()
    if before["navigation"].get("tutorials_landing") != after["navigation"].get("tutorials_landing"):
        catalog_landings.add(COLLECTION_ROUTES["tutorial"])
    for slug in sorted(before["entries"].keys() | after["entries"].keys()):
        old = before["entries"].get(slug, {})
        new = after["entries"].get(slug, {})
        if old == new:
            continue
        paths = old.get("files", {})
        targets = new.get("files", {})
        old_metadata = old.get("metadata", {})
        new_metadata = new.get("metadata", {})
        if old_metadata != new_metadata:
            for metadata in (old_metadata, new_metadata):
                if "collection" in metadata:
                    catalog_landings.add(COLLECTION_ROUTES[metadata["collection"]])
        entries[slug] = {
            "change": "added" if not old else "removed" if not new else "changed",
            "metadata": old_metadata != new_metadata,
            "paths": changed_keys(paths, targets),
        }
    return {
        "entries": entries,
        "navigation": before["navigation"] != after["navigation"],
        "catalog_landings": sorted(catalog_landings),
        "unassigned": changed_keys(before["unassigned"], after["unassigned"]),
    }


def changed_keys(before, after):
    return [
        key for key in sorted(before.keys() | after.keys())
        if key not in before or key not in after or before[key] != after[key]
    ]


def report(before, after):
    changes = difference(before, after)
    return json.dumps(changes, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("head")
    revisions = parser.parse_args()
    print(report(snapshot(revisions.base), snapshot(revisions.head)))
