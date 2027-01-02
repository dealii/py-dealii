"""Combine the pinned inventory and local sources without importing examples."""

import argparse
import io
import json
from pathlib import Path, PurePosixPath
import re
import tokenize


CATALOG = "site/catalog/catalog.json"
PINS = "site/catalog/upstream.json"
REPOSITORY = Path(__file__).resolve().parents[1]
STEP = re.compile(r"examples/step([0-9]+)/step\1\.py")
GALLERY = re.compile(r"examples/gallery/([A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*)/\1\.py")
MARKER = re.compile(r'# %%(?: +(?P<markdown>\[markdown\]))?(?: +id="(?P<id>[A-Za-z0-9_-]{1,64})")? *')
HEADING = re.compile(r"# # +(?P<title>\S.*)$")
SAFE_PATH = re.compile(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*")


def source_title(source, filename):
    text = source.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    if not any(line.startswith("# %%") for line in lines):
        return None
    try:
        comments = (token for token in tokenize.generate_tokens(io.StringIO(text).readline)
                    if token.type == tokenize.COMMENT and token.start[1] == 0
                    and token.string.startswith("# %%"))
        marker = next(comments, None)
    except (SyntaxError, tokenize.TokenError) as error:
        raise ValueError(f"{filename}: cannot read percent cell header: {error}") from error
    if marker is None:
        return None
    line = marker.start[0]
    cell = MARKER.fullmatch(marker.string)
    heading = HEADING.fullmatch(lines[line])
    if not cell or not cell["markdown"] or not heading:
        raise ValueError(f"{filename}:{line}: start with a Markdown percent cell and a level-one heading")
    if any(value.strip() and not value.startswith("#") for value in lines[:line - 1]):
        raise ValueError(f"{filename}:{line}: unexpected code before the first percent cell")
    return re.sub(r" +#+$", "", heading["title"].rstrip())


def safe_relative(value):
    return isinstance(value, str) and SAFE_PATH.fullmatch(value) and not (
        {".", ".."} & set(value.split("/"))
    )


def local_options(directory, files, read, *, fields=()):
    filename = directory + "/notebook.json"
    options = json.loads(read(filename)) if filename in files else {}
    if not isinstance(options, dict) or options.keys() - {"inputs", "run_profile", "expected_outputs", *fields}:
        raise ValueError(f"{filename}: unknown notebook options")
    inputs = options.get("inputs", [])
    if not isinstance(inputs, list):
        raise ValueError(f"{filename}: inputs must be a list")
    for item in inputs:
        if (not isinstance(item, dict) or item.keys() != {"path", "target", "attribution"}
                or not safe_relative(item["path"]) or not item["path"].startswith("examples/")
                or item["path"] not in files or not safe_relative(item["target"])
                or not isinstance(item["attribution"], str) or not item["attribution"].strip()):
            raise ValueError(f"{filename}: invalid input {item!r}")
    if ("run_profile" in options and not isinstance(options["run_profile"], dict)
            or "expected_outputs" in options and not isinstance(options["expected_outputs"], list)):
        raise ValueError(f"{filename}: expected a run profile object and a list of output checks")
    return options


def notebook_options(source, directory, options, files):
    options = dict(options)
    profile = options.pop("run_profile", {})
    command = f"python {PurePosixPath(source).name}"
    if "mpi" in profile:
        if __package__:
            from .notebook_mpi import mpi_profile
        else:
            from notebook_mpi import mpi_profile
        mpi = mpi_profile(profile)
        command = f"mpiexec -n {mpi['ranks']} {command}"
    profile = {"command": command, **profile}
    inputs = list(options.pop("inputs", []))
    declared = {item["path"] for item in inputs}
    asset_root = directory + "/assets/"
    for asset in sorted(path for path in files if path.startswith(asset_root)):
        if asset not in declared:
            if not safe_relative(asset):
                raise ValueError(f"{asset}: invalid conventional asset path")
            inputs.append({"path": asset, "target": asset.removeprefix(directory + "/"),
                           "attribution": "Distributed with the Python example"})
    return dict(options, inputs=inputs, run_profile=profile)


def effective_catalog(inventory, files, read):
    """Apply the same rules to a Git tree and a working directory."""
    if "pins" not in inventory:
        # The previous catalog format is needed when comparing historical trees.
        return inventory
    if inventory["schema_version"] != 1:
        raise ValueError("unsupported tutorial catalog version")
    if inventory["pins"] != json.loads(read(PINS)):
        raise ValueError("Tutorial inventory is out of date. Run python3 site/catalog/refresh.py --write")

    entries = {}
    for record in inventory["entries"]:
        identifier = record["id"]
        if identifier in entries:
            raise ValueError(f"duplicate upstream entry {identifier}")
        entries[identifier] = {
            **record, "status": "planned", "python": None, "page": None,
            "inputs": [], "assets": [], "expected_outputs": [], "run_profile": None, "followups": [],
        }

    files = {path for path in files if not any(part.startswith(".") or part == "__pycache__"
                                                for part in path.split("/"))}
    for path in sorted(files):
        step, gallery = STEP.fullmatch(path), GALLERY.fullmatch(path)
        if not (step or gallery):
            continue
        identifier = "step-" + step[1] if step else gallery[1]
        title = source_title(read(path), path)
        if title is None:
            continue
        collection = "tutorial" if step else "gallery"
        if identifier not in entries or entries[identifier]["collection"] != collection:
            raise ValueError(f"{path}: {identifier} is absent from the pinned {collection} inventory")
        entry = entries[identifier]
        entry.update(status="published", python=path, title=title)

    for entry in entries.values():
        identifier = entry["id"]
        for parent in entry["prerequisites"]:
            if parent not in entries:
                raise ValueError(f"{identifier}: missing prerequisite {parent}")
            entries[parent]["followups"].append(identifier)

        if entry["collection"] == "tutorial":
            directory = "examples/step" + identifier.removeprefix("step-")
        else:
            directory = "examples/gallery/" + identifier
        options = local_options(directory, files, read)
        if entry["python"] is not None:
            entry.update(notebook_options(entry["python"], directory, options, files))
        else:
            entry["inputs"] = options.get("inputs", [])
    return {"schema_version": 1, "entries": list(entries.values())}


def example_files(repository):
    examples = repository / "examples"
    files = set()
    for path in examples.rglob("*"):
        relative = path.relative_to(repository)
        if any(part.startswith(".") or part == "__pycache__" for part in relative.parts):
            continue
        if path.is_file() and not path.is_symlink() and path.resolve() == path:
            files.add(relative.as_posix())
    return files


def read_catalog(repository=REPOSITORY):
    repository = Path(repository).resolve()
    inventory = json.loads((repository / CATALOG).read_bytes())
    return effective_catalog(inventory, example_files(repository),
                             lambda path: (repository / path).read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, default=REPOSITORY)
    args = parser.parse_args()
    try:
        print(json.dumps(read_catalog(args.repository), ensure_ascii=False))
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(1, f"{error}\n")
