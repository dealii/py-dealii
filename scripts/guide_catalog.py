"""Read standalone Guides as shared notebook entry records."""

import argparse
import io
import json
from pathlib import Path, PurePosixPath
import re
import tokenize

if __package__:
    from .tutorial_catalog import (MARKER, REPOSITORY, example_files, local_options, notebook_options,
                                   read_catalog, safe_relative, source_title)
else:
    from tutorial_catalog import (MARKER, REPOSITORY, example_files, local_options, notebook_options,
                                   read_catalog, safe_relative, source_title)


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
    ids = set()
    for guide in catalog["entries"]:
        entry_id, route, source = (guide[key] for key in ("id", "route", "source"))
        if entry_id in ids or route in routes:
            raise ValueError(f"duplicate guide ID or route: {entry_id} ({route})")
        ids.add(entry_id)
        routes.add(route)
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


LOCAL_SOURCE = re.compile(
    r"examples/(?P<folder>native|guides)/(?P<slug>[a-z0-9]+(?:-[a-z0-9]+)*)/"
    r"[A-Za-z_][A-Za-z0-9_]*\.py"
)
LOCAL_RELATION = re.compile(r"(?:native/)?[A-Za-z0-9_][A-Za-z0-9_-]*(?:#[A-Za-z][A-Za-z0-9_.:-]*)?")
ROUTE_ROOTS = {"native": "native-tutorials", "guide": "guides", **CHAPTER_ROUTES}
LOCAL_FIELDS = {"description", "order", "related", "route", "legacy_source", "landingLabel"}


def discovered_lessons(files, read, registered):
    candidates = {}
    registered_sources = {guide["source"] for guide in registered if guide.get("status") != "static"}
    for path in sorted(files):
        match = LOCAL_SOURCE.fullmatch(path)
        if not match or any(part.startswith("_") for part in PurePosixPath(path).parts[2:]):
            continue
        title = source_title(read(path), path)
        if title is None:
            continue
        key = match["folder"], match["slug"]
        if key in candidates:
            raise ValueError(f"multiple primary percent scripts for {key[1]}: {candidates[key][0]}, {path}")
        candidates[key] = path, title

    for (folder, slug), (source, title) in candidates.items():
        # Keep older trees and pre-migration registry rows readable.
        if source in registered_sources:
            continue
        collection = "native" if folder == "native" else "guide"
        identifier = f"native/{slug}" if collection == "native" else slug
        directory = f"examples/{folder}/{slug}"
        options = local_options(directory, files, read, fields=LOCAL_FIELDS)
        options = notebook_options(source, directory, options, files)
        default_route = f"{ROUTE_ROOTS[collection]}/{slug}"
        route = options.get("route", default_route)
        legacy = options.get("legacy_source")
        description = options.get("description", "")
        order = options.get("order", 100)
        related = options.get("related", [])
        landing_label = options.get("landingLabel")
        if route != default_route and (collection != "guide" or route != f"tutorials/{slug}"):
            raise ValueError(f"{identifier}: invalid route {route!r}")
        if legacy is not None and (collection != "guide" or not safe_relative(legacy)
                                   or not legacy.startswith("docs/tutorials/")
                                   or not legacy.endswith(".md")):
            raise ValueError(f"{identifier}: invalid legacy source {legacy!r}")
        if (not isinstance(description, str)
                or type(order) is not int or order < 0
                or landing_label is not None and (not isinstance(landing_label, str) or not landing_label.strip())
                or not isinstance(related, list)
                or any(not isinstance(item, str) or not LOCAL_RELATION.fullmatch(item) for item in related)
                or len(set(related)) != len(related)):
            raise ValueError(f"{identifier}: invalid description, order, landing label or related lesson")
        yield {
            "expected_outputs": [], **options, "title": title, "description": description,
            "id": identifier, "collection": collection, "slug": slug, "route": route,
            "source": source, "python": source, "status": "published", "assets": [],
            "related": related, "order": order, "require_cell_ids": False,
        }


def section_ids(source):
    """Read stable anchors from Markdown percent cells and explicit cell IDs."""
    tokens = tokenize.generate_tokens(io.StringIO(source.decode("utf-8-sig")).readline)
    sections = set()
    heading_counts = {}
    markdown = False
    first = True
    for token in tokens:
        if token.type != tokenize.COMMENT or token.start[1] != 0:
            continue
        if marker := MARKER.fullmatch(token.string):
            markdown = marker["markdown"]
            if marker["id"] and not first:
                sections.add("notebook-" + marker["id"])
            first = False
        elif markdown and (heading := re.fullmatch(r"# #{2,6} +(.+?) *(?: +#+)?", token.string)):
            slug = re.sub(r"[^\w -]", "", heading[1]).strip().lower().replace(" ", "-")
            suffix = heading_counts.get(slug, 0)
            anchor = slug if not suffix else f"{slug}-{suffix}"
            while anchor in sections:
                suffix += 1
                anchor = f"{slug}-{suffix}"
            heading_counts[slug] = suffix + 1
            if slug:
                sections.add(anchor)
    return sections


def related_links(entry, chapters, read=None):
    links = []
    for relation in entry.get("related", []):
        name, _, section = relation.partition("#")
        chapter = chapters.get(name)
        if chapter is None:
            raise ValueError(f"{entry['id']}: unknown related chapter {name}")
        root = ROUTE_ROOTS[chapter["collection"]]
        route = chapter.get("route", f"{root}/{chapter['slug']}")
        if section and read is not None and chapter["status"] == "published":
            try:
                anchors = section_ids(read(chapter["python"])) if chapter.get("python") else set()
            except (SyntaxError, tokenize.TokenError, UnicodeError) as error:
                raise ValueError(f"{name}: cannot read tutorial sections: {error}") from error
            if section not in anchors:
                raise ValueError(f"{entry['id']}: missing section {section} in {name}")
        if chapter["status"] != "published":
            if section:
                raise ValueError(f"{entry['id']}: section {section} targets unpublished chapter {name}")
            route, section = root, f"reading-{chapter['slug']}"
        links.append({
            "id": name, "title": chapter["title"], "route": route,
            "section": section or None, "published": chapter["status"] == "published",
            "worked": chapter["status"] == "published" and bool(section),
        })
    if entry["collection"] == "guide" and entry.get("order", 100) < 100 and not any(
            link["worked"] for link in links):
        raise ValueError(f"{entry['id']}: a core guide needs a published tutorial section")
    return links


def catalog_with_lessons(upstream, files, read, registered):
    existing = [
        {**entry, "collection": "guide", "slug": entry["id"], "assets": [],
         "python": entry["source"] if entry["status"] != "static" else None}
        for entry in registered
    ]
    discovered = sorted(discovered_lessons(files, read, registered),
                        key=lambda entry: (entry["collection"], entry["order"], entry["slug"]))
    chapters = {
        entry["id"]: entry for entry in [*upstream["entries"], *discovered]
        if entry["collection"] != "guide"
    }
    guide_ids = set()
    routes = set(ROUTE_ROOTS.values())
    routes.update(f"{ROUTE_ROOTS[entry['collection']]}/{entry['slug']}" for entry in upstream["entries"])
    for entry in [*existing, *discovered]:
        identifier, route = entry["id"], entry["route"]
        if route in routes or (entry["collection"] == "guide" and identifier in guide_ids):
            raise ValueError(f"duplicate guide ID or route: {identifier} ({route})")
        if entry["collection"] == "guide":
            guide_ids.add(identifier)
        routes.add(route)
        entry["related_links"] = related_links(entry, chapters, read)
    return {**upstream, "entries": [*upstream["entries"], *discovered, *existing]}


def read_effective_catalog(repository=REPOSITORY, *, validate_registry=False):
    repository = Path(repository).resolve()
    upstream = read_catalog(repository)
    registered = read_registered_guides(repository)
    if validate_registry and registered:
        # Keep validating the legacy registry while static pages still use it.
        list(runnable_guides(repository, upstream["entries"]))
    # Legacy paths identify redirects in the manual. The notebook image
    # intentionally packages example files without old Markdown pages.
    return catalog_with_lessons(upstream, example_files(repository),
                                lambda path: (repository / path).read_bytes(), registered)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, default=REPOSITORY)
    args = parser.parse_args()
    try:
        print(json.dumps(read_effective_catalog(args.repository), ensure_ascii=False))
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(1, f"{error}\n")
