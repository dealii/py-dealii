"""Verify shipped catalog notebooks and rerun a representative bundle."""

import json
import os
from pathlib import Path
import sys
from time import monotonic

import nbformat

from notebook_downloads import verify_downloads
from scripts.generate_notebooks import bundle_path
from scripts.notebook_execution import clean_outputs, inspect_outputs, run_kernel


def rerun(entry, bundle, name):
    assert os.geteuid() != 0, "The notebook kernel must inherit a non-root identity"
    manifest = json.loads((bundle / "manifest.json").read_bytes())
    notebook = nbformat.read(bundle / name, as_version=4)
    records = [manifest["source"], *manifest["inputs"]]
    if "launcher" in manifest:
        records.append(manifest["launcher"])
    files = {file["path"]: (bundle / file["path"]).read_bytes()
             for file in records}
    settings = manifest["execution"]["settings"]
    started = monotonic()
    private_paths, mpi = run_kernel(notebook, files, manifest["source"]["path"], settings)
    elapsed = monotonic() - started
    clean_outputs(notebook, settings, private_paths)
    outputs, _ = inspect_outputs(notebook, entry, settings)
    assert outputs == manifest["outputs"], f"Output kinds changed during rerun of {name}"
    assert mpi == manifest["execution"].get("mpi"), f"MPI provenance changed during rerun of {name}"
    print(f"Reran {entry['id']} as UID {os.geteuid()} in {elapsed:.1f} s and verified saved output kinds.")


def main(repository, destination, selected):
    notebooks = verify_downloads(repository, destination)
    print(f"Verified Start links and all stored files and outputs for {len(notebooks)} bundle(s).")
    reruns = []
    found_selected = False
    for entry, name in notebooks:
        base = bundle_path(entry)
        folder = destination / "downloads" / base
        assert all(os.access(path, os.W_OK) for path in [folder, *folder.rglob("*")]), folder
        indexed_path = (base / name).as_posix()
        if indexed_path == selected:
            found_selected = True
        if indexed_path == selected or entry["id"] == "step-6":
            reruns.append((entry, folder, name))
    assert found_selected or (not notebooks and not selected), f"Missing representative notebook: {selected}"
    for candidate in reruns:
        rerun(*candidate)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path.cwd(), (Path.home() / ".notebook-smoke-target").read_text())
