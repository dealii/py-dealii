"""Stage and check the image's catalog downloads using executed notebook bundles."""

import argparse
import json
from pathlib import Path
import sys

import nbformat

from notebook_index import render
from scripts.generate_notebooks import (
    CATALOG, RUNNABLE, build_bundle, bundle_path, json_bytes, output_file, relative_path, stage,
    write_file,
)
from scripts.notebook_execution import execute_bundle, verify_bundle


def catalog_entries(repository):
    catalog = json.loads((repository / CATALOG).read_bytes())
    if catalog["schema_version"] != 1:
        raise ValueError("unsupported tutorial catalog version")
    entries = [entry for entry in catalog["entries"] if entry["status"] in RUNNABLE]
    paths = [bundle_path(entry) for entry in entries]
    if len(paths) != len(set(paths)):
        raise ValueError("duplicate runnable catalog bundle")
    return entries


def start_notebook(repository, notebooks):
    return json_bytes(render((repository / "notebooks/Start.ipynb").read_bytes(), notebooks))


def trusted_downloads(seed, runtime_id):
    if seed is not None and runtime_id is not None:
        marker = seed / "runtime-id"
        downloads = seed / "downloads"
        if marker.is_file() and marker.read_bytes() == runtime_id.read_bytes() and downloads.is_dir():
            return downloads
    return None


def stage_downloads(repository, destination, cache=None):
    """Write a complete projection of the current catalog into a fresh directory."""
    if destination.exists() or destination.is_symlink():
        raise ValueError(f"expected a fresh notebook directory: {destination}")
    entries = catalog_entries(repository)
    downloads = destination / "downloads"
    downloads.mkdir(parents=True)
    notebooks, executed = [], []
    for entry in entries:
        base = bundle_path(entry)
        converted = build_bundle(entry, repository)
        name = relative_path(json.loads(converted["manifest.json"])["notebook"]["path"])
        files = None
        if cache is not None:
            try:
                saved = {path: output_file(cache, base / path).read_bytes() for path in converted}
                verify_bundle(entry, converted, saved, "short")
            except (OSError, ValueError, KeyError, TypeError, nbformat.ValidationError) as error:
                print(f"Regenerating {base}: {error}")
            else:
                print(f"Reused {base}")
                files = saved
        if files is None:
            files = execute_bundle(entry, converted, "short")
            executed.append(base / name)
            print(f"Executed {base}")
        notebooks.append((entry, name))
        for path, data in files.items():
            write_file(downloads / base / path, data)
    write_file(destination / "Start.ipynb", start_notebook(repository, notebooks))
    # Prefer a newly executed entry for smoke coverage and use the first entry on a warm build.
    candidates = executed or [bundle_path(entry) / name for entry, name in notebooks]
    return candidates[0].as_posix() if candidates else ""


def verify_downloads(repository, destination):
    """Check every stored bundle and the rendered index without starting a kernel."""
    entries = catalog_entries(repository)
    downloads = destination / "downloads"
    if not downloads.is_dir() or downloads.is_symlink():
        raise ValueError("missing real downloads directory")
    problems = stage(entries, downloads, repository, check=True, all_entries=True, execute=True)
    if problems:
        raise ValueError("\n".join(problems))
    notebooks = [
        (entry, relative_path(json.loads((downloads / bundle_path(entry) / "manifest.json").read_bytes())
                              ["notebook"]["path"]))
        for entry in entries
    ]
    if (destination / "Start.ipynb").read_bytes() != start_notebook(repository, notebooks):
        raise ValueError("Start.ipynb index differs from the verified downloads")
    return notebooks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--seed", type=Path)
    parser.add_argument("--runtime-id", type=Path)
    parser.add_argument("--smoke-target", type=Path, required=True)
    args = parser.parse_args()
    try:
        target = stage_downloads(args.repository, args.destination,
                                 trusted_downloads(args.seed, args.runtime_id))
        verify_downloads(args.repository, args.destination)
        args.smoke_target.write_text(target, encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, nbformat.ValidationError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
