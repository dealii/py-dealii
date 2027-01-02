"""Stage current Pages bundles, reusing verified short-profile results by chapter."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from time import monotonic

import nbformat

if __package__:
    from .notebook_series import read_assets
    from .generate_notebooks import (
        REPOSITORY, build_bundle, bundle_path, catalog_entries, file_record, json_bytes, output_file, write_file,
    )
    from .notebook_execution import (
        effective_profile, environment_record, execute_bundle, tool_versions, verify_bundle,
    )
else:
    from notebook_series import read_assets
    from generate_notebooks import (
        REPOSITORY, build_bundle, bundle_path, catalog_entries, file_record, json_bytes, output_file, write_file,
    )
    from notebook_execution import (
        effective_profile, environment_record, execute_bundle, tool_versions, verify_bundle,
    )


PROFILE = "short"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def code_cells(notebook):
    return [cell for cell in notebook.cells if cell.cell_type == "code"]


def code_inputs(notebook):
    return [{key: value for key, value in cell.items() if key not in {"outputs", "execution_count"}}
            for cell in code_cells(notebook)]


def reuse_bundle(entry, converted, folder, record, key):
    previous_key = record.get("key")
    if previous_key != key:
        if not isinstance(previous_key, dict):
            raise ValueError("unsupported execution key")
        changed = sorted(name for name in previous_key.keys() | key.keys()
                         if previous_key.get(name) != key.get(name))
        raise ValueError(f"changed execution inputs: {', '.join(changed)}")
    manifest_bytes = output_file(folder, Path("manifest.json")).read_bytes()
    if record.get("manifest") != digest(manifest_bytes):
        raise ValueError("cached manifest digest changed")
    saved = json.loads(manifest_bytes)
    clean = json.loads(converted["manifest.json"])
    name = clean["notebook"]["path"]
    notebook_bytes = output_file(folder, Path(name)).read_bytes()
    if saved["stage"] != "executed" or saved["notebook"] != file_record(name, notebook_bytes):
        raise ValueError("cached executed notebook digest changed")
    assets = read_assets(saved, lambda filename: output_file(folder, Path(filename)).read_bytes())
    existing = {**converted, **assets, name: notebook_bytes, "manifest.json": manifest_bytes}
    try:
        verify_bundle(entry, converted, existing, PROFILE)
    except (ValueError, KeyError, TypeError, nbformat.ValidationError):
        # Presentation or source metadata changed. Verify again after rebinding
        # the recorded outputs to the current conversion.
        pass
    else:
        return existing
    previous = nbformat.reads(notebook_bytes.decode(), as_version=4)
    nbformat.validate(previous)
    current = nbformat.reads(converted[name].decode(), as_version=4)
    if code_inputs(previous) != code_inputs(current):
        raise ValueError("cached code cells differ from the current chapter")

    # The current conversion owns prose, original links, source, and input metadata.
    for old, new in zip(code_cells(previous), code_cells(current), strict=True):
        new.outputs = old.outputs
        new.execution_count = old.execution_count
    notebook = json_bytes(current)
    manifest = {**clean, "stage": "executed", "notebook": file_record(name, notebook),
                "outputs": saved["outputs"], "execution": saved["execution"]}
    if "time_series" in saved:
        manifest["time_series"] = saved["time_series"]
    files = {**converted, **assets, name: notebook, "manifest.json": json_bytes(manifest)}
    verify_bundle(entry, converted, files, PROFILE)
    return files


def stage(entries, repository, destination, *, seed=None, runtime_id):
    """Produce a complete verified execution tree or leave the destination absent."""
    if destination.exists() or destination.is_symlink():
        raise ValueError(f"expected a fresh execution directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    identity = {"runtime": runtime_id, "environment": environment_record(), "tools": tool_versions()}
    cached = {}
    if seed is not None:
        try:
            cached = json.loads(output_file(seed, Path("keys.json")).read_bytes())
            if not isinstance(cached, dict):
                raise ValueError("invalid execution index")
        except (OSError, ValueError) as error:
            print(f"Execution seed unavailable: {error}", flush=True)
            cached = {}

    executed = []
    start = monotonic()
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        staging = Path(temporary) / "executions"
        index = {}
        for entry in entries:
            chapter_start = monotonic()
            route = bundle_path(entry)
            converted = build_bundle(entry, repository)
            manifest = json.loads(converted["manifest.json"])
            name = manifest["notebook"]["path"]
            notebook = nbformat.reads(converted[name].decode(), as_version=4)
            settings = effective_profile(entry, PROFILE)
            # Catalog editors can serialize equal numbers as 0 or 0.0. Match
            # the bundle verifier's numerical equality when hashing settings.
            settings["checks"] = [
                {name: int(value) if isinstance(value, float) and value.is_integer() else value
                 for name, value in check.items()}
                for check in settings["checks"]
            ]
            execution_inputs = {
                **identity,
                "entry": manifest["entry"],
                "script": manifest["source"]["path"],
                "code": code_inputs(notebook),
                "inputs": {item["path"]: item["sha256"] for item in manifest["inputs"]},
                "profile": PROFILE,
                "settings": settings,
                "expected_outputs": entry["expected_outputs"],
            }
            if "mpi" in settings:
                # MPI executes the complete script, including code shown as
                # teaching text in the generated notebook.
                execution_inputs["mpi_program"] = [manifest["source"]["sha256"],
                                                    manifest["launcher"]["sha256"]]
            key = {name: digest(json_bytes(value)) for name, value in execution_inputs.items()}
            files = None
            reason = "no previous result for this chapter"
            if route.as_posix() in cached:
                try:
                    files = reuse_bundle(entry, converted, seed / route, cached[route.as_posix()], key)
                except (OSError, ValueError, KeyError, TypeError, AttributeError, nbformat.ValidationError) as error:
                    reason = str(error)
            if files is None:
                print(f"Execution miss {route}: {reason}", flush=True)
                files = execute_bundle(entry, converted, PROFILE)
                verify_bundle(entry, converted, files, PROFILE)
                executed.append(route / name)
                result = "executed"
            else:
                result = "reused"
            for filename, contents in files.items():
                write_file(staging / route / filename, contents)
            index[route.as_posix()] = {"key": key, "manifest": digest(files["manifest.json"])}
            print(f"Execution {result} {route} in {monotonic() - chapter_start:.2f}s", flush=True)
        write_file(staging / "keys.json", json_bytes(index))
        staging.rename(destination)
    print(f"Execution summary: {len(entries) - len(executed)} reused, {len(executed)} executed "
          f"in {monotonic() - start:.2f}s", flush=True)
    return executed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, default=REPOSITORY)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=Path)
    parser.add_argument("--runtime-id", required=True)
    args = parser.parse_args()
    try:
        repository = args.repository.resolve()
        stage(catalog_entries(repository, {"published"}), repository, args.output,
              seed=args.seed, runtime_id=args.runtime_id)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, nbformat.ValidationError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
