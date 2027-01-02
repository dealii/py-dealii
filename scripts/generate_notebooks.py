#!/usr/bin/env python3
"""Convert cataloged Python percent scripts into clean notebook bundles."""

import argparse
import hashlib
import io
import json
import re
import sys
import tempfile
import tokenize
from pathlib import Path, PurePosixPath

import nbformat


if __package__:
    from .guide_catalog import GUIDES, read_effective_catalog
    from .tutorial_catalog import CATALOG, MARKER
else:
    from guide_catalog import GUIDES, read_effective_catalog
    from tutorial_catalog import CATALOG, MARKER


REPOSITORY = Path(__file__).resolve().parents[1]
COLLECTIONS = ("tutorial", "gallery", "guide", "native")
RUNNABLE = {"implemented", "published"}
SEGMENT = r"[A-Za-z0-9_.-]+"
SLUG = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
STEP = re.compile(r"step-([1-9][0-9]*)")
GALLERY = re.compile(r"[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*")
MPI_LAUNCHER = "py_dealii_notebook_mpi.py"
MPI_CELL = "mpi-run"


def chapter_mpi(entry):
    profile = entry.get("run_profile") or {}
    if "mpi" not in profile:
        return None
    if __package__:
        from .notebook_mpi import mpi_profile
    else:
        from notebook_mpi import mpi_profile
    return mpi_profile(profile)


def convert(entry, source):
    """Return a validated, unexecuted notebook from a catalog entry and UTF-8 text."""
    name = entry["python"]
    source = source.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    lines = source.split("\n")
    markers = []
    try:
        # Tokenization distinguishes delimiters from text inside multiline strings.
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            line, column = token.start
            if token.type != tokenize.COMMENT or column or not token.string.startswith("# %%"):
                continue
            match = MARKER.fullmatch(token.string)
            if not match:
                raise ValueError(f"{name}:{line}: malformed percent cell header")
            markers.append((line, match))
        compile(source, name, "exec", dont_inherit=True)
    except tokenize.TokenError as error:
        raise ValueError(f"{name}:{error.args[1][0]}: {error.args[0]}") from error
    except SyntaxError as error:
        raise ValueError(f"{name}:{error.lineno}: {error.msg}") from error

    if not markers or any(
        line.strip() and not line.startswith("#") for line in lines[: markers[0][0] - 1]
    ):
        raise ValueError(f"{name}: start the script with a percent cell after the optional comment header")

    cells = []
    ids = set()
    has_code = False
    for index, (line, marker) in enumerate(markers):
        end = markers[index + 1][0] - 1 if index + 1 < len(markers) else len(lines)
        contents = lines[line:end]
        if entry["collection"] == "guide" and entry.get("require_cell_ids", True) and not marker["id"]:
            raise ValueError(f"{name}:{line}: guide cells require an explicit ID")
        cell_id = marker["id"] or f"cell-{index + 1}"
        if cell_id in ids:
            raise ValueError(f"{name}:{line}: duplicate cell ID {cell_id}")
        ids.add(cell_id)
        if marker["markdown"]:
            markdown = []
            for number, content in enumerate(contents, start=line + 1):
                if content.strip() and not content.startswith(("# ", "#\t")) and content != "#":
                    raise ValueError(f"{name}:{number}: Markdown cell lines must be Python comments")
                markdown.append(content[2:] if content.startswith(("# ", "#\t")) else "")
            while markdown and not markdown[-1]:
                markdown.pop()
            if index == 0:
                if not markdown or not re.fullmatch(r"# +\S.*", markdown[0]):
                    raise ValueError(f"{name}:{line + 1}: first Markdown line must be a level-one title")
                if entry["collection"] in {"tutorial", "gallery"}:
                    add_upstream_links(entry, markdown)
                if entry["collection"] == "guide":
                    add_worked_tutorial_links(entry, markdown)
            cells.append(nbformat.v4.new_markdown_cell("\n".join(markdown), id=cell_id))
        else:
            if index == 0:
                raise ValueError(f"{name}:{line}: the first cell must be Markdown with a title")
            code = "\n".join(contents).rstrip("\n")
            try:
                compile(code, name, "exec", dont_inherit=True)
            except SyntaxError as error:
                raise ValueError(f"{name}:{line + (error.lineno or 0)}: {error.msg}") from error
            has_code |= any(line.strip() and not line.lstrip().startswith("#") for line in contents)
            cells.append(nbformat.v4.new_code_cell(code, id=cell_id))

    if not has_code:
        raise ValueError(f"{name}: expected at least one nonempty code cell")
    mpi = chapter_mpi(entry)
    if mpi:
        if MPI_CELL in ids:
            raise ValueError(f"{name}: cell ID {MPI_CELL} is reserved for the MPI launch")
        for index, cell in enumerate(cells):
            if cell.cell_type == "code":
                fence = "~" * max(3, 1 + max(map(len, re.findall(r"~+", cell.source)), default=0))
                cells[index] = nbformat.v4.new_markdown_cell(
                    f"{fence}python\n{cell.source}\n{fence}", id=cell.id
                )
        settings = entry["run_profile"].get("execution", {})
        invocation = (f"from {Path(MPI_LAUNCHER).stem} import display_notebook\n\n"
                      f"display_notebook({Path(name).name!r}, {mpi!r}, "
                      f"args={settings.get('args', [])!r}, timeout={settings.get('timeout_seconds', 60)!r})")
        cells.append(nbformat.v4.new_code_cell(invocation, id=MPI_CELL))
    notebook = nbformat.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "file_extension": ".py", "mimetype": "text/x-python"},
        },
    )
    nbformat.validate(notebook)
    return notebook


def add_upstream_links(entry, markdown):
    upstream = entry["upstream"]
    chapter, pinned_source = upstream["documentation"], upstream["source"]
    if any(not re.fullmatch(r"https://[^\s<>]+", url) for url in (chapter, pinned_source)):
        raise ValueError(f"{entry['id']}: expected HTTPS upstream links from the catalog")
    original = ("Original C++ tutorial" if entry["collection"] == "tutorial"
                else "Original Code Gallery entry")
    links = [f"[{original}](<{chapter}>)", f"[Pinned source](<{pinned_source}>)"]
    program = upstream.get("program")
    if program:
        if not re.fullmatch(r"https://[^\s<>]+", program):
            raise ValueError(f"{entry['id']}: expected an HTTPS link to the original program")
        links.append(f"[Original C++ source](<{program}>)")
    first_text = next((i for i in range(1, len(markdown)) if markdown[i].strip()), None)
    authored_links = re.findall(r"\[[^\]]+\]\(<?(https://[^>\s)]+)>?\)",
                                markdown[first_text]) if first_text is not None else []
    if chapter in authored_links and pinned_source in authored_links:
        if program and program not in authored_links:
            markdown[first_text] += f" · {links[-1]}"
    else:
        markdown[1:1] = ["", " · ".join(links)]
        if len(markdown) > 3 and markdown[3]:
            markdown.insert(3, "")


def add_worked_tutorial_links(entry, markdown):
    links = []
    for target in entry.get("related_links", []):
        if not target["worked"]:
            continue
        label = re.sub(r"([\\\[\]<>`*_&])", r"\\\1", target["title"])
        url = f"https://dealii.github.io/py-dealii/{target['route']}/#{target['section']}"
        links.append(f"[{label}](<{url}>)")
    if links:
        markdown[1:1] = ["", "## See it in a tutorial", "", *(f"- {link}" for link in links), ""]


def catalog_entries(repository, statuses):
    """Select bundles from the numbered, Gallery and standalone guide catalogs."""
    catalog = read_effective_catalog(repository, validate_registry=True)
    if catalog["schema_version"] != 1:
        raise ValueError("unsupported tutorial catalog version")
    entries = catalog["entries"]
    selected = [entry for entry in entries if entry["status"] != "static" and (statuses is None or entry["status"] in statuses)]
    if len({bundle_path(entry) for entry in selected}) != len(selected):
        raise ValueError("duplicate notebook bundle")
    return selected


def relative_path(value):
    parts = value.split("/")
    if any(part in (".", "..") or not re.fullmatch(SEGMENT, part) for part in parts):
        raise ValueError(f"unsafe relative path {value!r}")
    return PurePosixPath(value)


def read_file(repository, value, allowed):
    path = relative_path(value)
    if not path.is_relative_to(allowed):
        raise ValueError(f"{value}: expected a path under {allowed}")
    resolved = (repository / path).resolve()
    if not resolved.is_relative_to(repository / allowed):
        raise ValueError(f"{value}: resolves outside {allowed}")
    if not resolved.is_file():
        raise ValueError(f"missing file {value}")
    return resolved.read_bytes()


def file_record(path, data, **metadata):
    return {"path": path, "sha256": hashlib.sha256(data).hexdigest(), **metadata}


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")


def bundle_path(entry):
    collection, slug, entry_id = (entry[key] for key in ("collection", "slug", "id"))
    if collection not in COLLECTIONS or not SLUG.fullmatch(slug):
        raise ValueError(f"{entry_id}: invalid collection or slug")
    return PurePosixPath(collection, slug)


def build_bundle(entry, repository=REPOSITORY):
    """Return bundle-relative POSIX filenames and exact bytes, without writing or running code."""
    collection = bundle_path(entry).parts[0]
    entry_id, source_path = entry["id"], entry["python"]
    step = STEP.fullmatch(entry_id)
    if entry["status"] not in RUNNABLE:
        raise ValueError(f"{entry_id}: entry is planned and has no runnable port")
    if not isinstance(source_path, str):
        raise ValueError(f"{entry_id}: expected a runnable Python source")
    if collection == "tutorial":
        if not step or entry["slug"] != entry_id:
            raise ValueError(f"{entry_id}: invalid numbered tutorial ID or slug")
        stem = f"step{step[1]}"
        source_dir = f"examples/{stem}"
        if source_path != f"{source_dir}/{stem}.py":
            raise ValueError(f"{entry_id}: expected the canonical source {source_dir}/{stem}.py")
    elif collection == "native":
        slug = entry["slug"]
        source_dir = f"examples/native/{slug}"
        if entry_id != f"native/{slug}" or not source_path.endswith(".py"):
            raise ValueError(f"{entry_id}: invalid native tutorial ID or Python source")
    elif collection == "guide":
        source_dir = f"examples/guides/{entry_id}"
        if entry_id != entry["slug"] or not source_path.endswith(".py"):
            raise ValueError(f"{entry_id}: invalid guide ID or Python source")
    else:
        if not GALLERY.fullmatch(entry_id) or not source_path.endswith(".py"):
            raise ValueError(f"{entry_id}: invalid Gallery ID or Python source")
        source_dir = f"examples/gallery/{entry_id}"

    repository = Path(repository).resolve()
    source = read_file(repository, source_path, source_dir)
    source_name = PurePosixPath(source_path).name
    notebook_name = PurePosixPath(source_path).with_suffix(".ipynb").name
    try:
        encoding, _ = tokenize.detect_encoding(io.BytesIO(source).readline)
    except SyntaxError as error:
        raise ValueError(f"{source_path}: {error.msg}") from error
    if encoding not in {"utf-8", "utf-8-sig"}:
        raise ValueError(f"{source_path}: expected a UTF-8 Python script")
    notebook = convert(entry, source.decode(encoding))
    notebook_data = json_bytes(notebook)
    files = {source_name: source, notebook_name: notebook_data}
    manifest_name = "manifest.json"
    reserved = {PurePosixPath(name) for name in (*files, manifest_name)}
    if "time_series" in entry["run_profile"]:
        reserved.add(PurePosixPath("series"))
    inputs = []
    for item in sorted(entry["inputs"], key=lambda item: item["target"]):
        target = relative_path(item["target"])
        if any(target.is_relative_to(path) or path.is_relative_to(target) for path in reserved):
            raise ValueError(f"{entry_id}: conflicting input target {target}")
        reserved.add(target)
        data = read_file(repository, item["path"], "examples")
        files[target.as_posix()] = data
        inputs.append(file_record(target.as_posix(), data, repository_path=item["path"],
                                  attribution=item["attribution"]))

    manifest = {
        "schema_version": 1,
        "stage": "converted",
        "entry": {key: entry[key] for key in ("collection", "id", "slug")},
        "source": file_record(source_name, source, repository_path=source_path),
        "notebook": file_record(notebook_name, notebook_data),
        "inputs": inputs,
        "run_profile": entry["run_profile"],
    }
    if chapter_mpi(entry):
        helper = PurePosixPath(MPI_LAUNCHER)
        if any(helper.is_relative_to(path) or path.is_relative_to(helper) for path in reserved):
            raise ValueError(f"{entry_id}: conflicting MPI launcher path")
        helper_source = Path(__file__).with_name("notebook_mpi.py").read_bytes()
        files[MPI_LAUNCHER] = helper_source
        manifest["launcher"] = file_record(MPI_LAUNCHER, helper_source, repository_path="scripts/notebook_mpi.py")
    files[manifest_name] = json_bytes(manifest)
    return files


def output_file(root, path):
    for parent in reversed(path.parents):
        folder = root / parent
        if folder.is_symlink() or (folder.exists() and not folder.is_dir()):
            raise ValueError(f"{folder}: expected an output directory without a symlink")
    candidate = root / path
    if candidate.is_symlink() or (candidate.exists() and not candidate.is_file()):
        raise ValueError(f"{candidate}: expected an output file without a symlink")
    return candidate


def write_file(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            handle.write(data)
            handle.close()
            temp.chmod(0o644)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def stage(entries, output, repository, *, check, all_entries, execute=False, profile="short"):
    if output.is_symlink() or (output.exists() and not output.is_dir()):
        raise ValueError(f"{output}: expected an output directory without a symlink")
    output = output.resolve()
    if execute:
        if __package__:
            from . import notebook_execution, notebook_series
        else:
            import notebook_execution
            import notebook_series

    expected = {}
    selected = set()
    problems = []
    for entry in entries:
        base = bundle_path(entry)
        if base in selected:
            raise ValueError(f"duplicate bundle {base}")
        selected.add(base)
        files = build_bundle(entry, repository)
        if execute:
            try:
                if check:
                    current = {}
                    for filename in files:
                        path = output_file(output, base / filename)
                        if path.exists():
                            current[filename] = path.read_bytes()
                        else:
                            problems.append(f"missing {base / filename}")
                    if len(current) == len(files):
                        manifest = json.loads(current["manifest.json"])
                        current.update(notebook_series.read_assets(
                            manifest, lambda filename: output_file(output, base / filename).read_bytes(),
                        ))
                        notebook_execution.verify_bundle(entry, files, current, profile)
                        files = current
                else:
                    files = notebook_execution.execute_bundle(entry, files, profile)
            except ImportError as error:
                raise ValueError(f"{base}: install requirements-notebook-execution.txt ({error})") from error
            except (OSError, ValueError, KeyError, TypeError, RuntimeError, nbformat.ValidationError) as error:
                raise ValueError(f"{base}: {error}") from error
        for filename, data in files.items():
            expected[base / filename] = data

    if check or execute:
        scopes = map(PurePosixPath, COLLECTIONS) if all_entries else sorted(selected)
        for scope in scopes:
            folder = output / scope
            if folder.is_symlink() or (folder.exists() and not folder.is_dir()):
                problems.append(f"unexpected {scope}")
                continue
            for path in sorted(folder.rglob("*")):
                relative = path.relative_to(output)
                if (path.is_symlink() or not path.is_dir()) and relative not in expected:
                    problems.append(f"unexpected {relative}")
        if execute and (check or problems):
            return problems

    changed = {}
    for relative, data in expected.items():
        path = output_file(output, relative)
        if not path.exists():
            problems.append(f"missing {relative}")
            changed[path] = data
        elif path.read_bytes() != data:
            problems.append(f"changed {relative}")
            changed[path] = data
    if check:
        return problems

    for path, data in changed.items():
        write_file(path, data)
    return []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--step", type=int, metavar="N", help="convert numbered tutorial N")
    selection.add_argument("--gallery", metavar="ID", help="convert a case-sensitive Gallery project ID")
    selection.add_argument("--native", metavar="SLUG", help="convert a native tutorial")
    selection.add_argument("--guide", metavar="ID", help="convert a standalone guide ID")
    selection.add_argument("--all", action="store_true", help="convert all implemented and published entries")
    parser.add_argument("--output", type=Path, required=True, help="directory for generated downloads")
    parser.add_argument("--check", action="store_true", help="report missing, changed or unexpected files without writing")
    parser.add_argument("--execute", action="store_true", help="save verified results from a fresh kernel")
    parser.add_argument("--profile", choices=("short", "full"), help="execution profile (default: short)")
    args = parser.parse_args()
    if args.profile and not args.execute:
        parser.error("--profile requires --execute")
    try:
        entries = catalog_entries(REPOSITORY, RUNNABLE if args.all else None)
        if not args.all:
            if args.step is not None:
                collection, entry_id = "tutorial", f"step-{args.step}"
            elif args.gallery is not None:
                collection, entry_id = "gallery", args.gallery
            elif args.native is not None:
                collection, entry_id = "native", f"native/{args.native}"
            else:
                collection, entry_id = "guide", args.guide
            entries = [entry for entry in entries
                       if (entry["collection"], entry["id"]) == (collection, entry_id)]
            if not entries:
                raise ValueError(f"unknown {collection} entry {entry_id}")
        problems = stage(entries, args.output, REPOSITORY, check=args.check, all_entries=args.all,
                         execute=args.execute, profile=args.profile or "short")
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    if problems:
        parser.exit(1, "\n".join(problems) + "\n")
    action = "Checked" if args.check else "Executed" if args.execute else "Generated"
    print(f"{action} {len(entries)} notebook bundle(s).")


if __name__ == "__main__":
    main()
