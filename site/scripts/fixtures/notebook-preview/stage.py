"""Build small execution-contract fixtures without depending on the production executor."""

from importlib.metadata import version
from io import BytesIO
import json
from pathlib import Path
import platform
import shutil
import sys

import nbformat
from nbclient import NotebookClient
from PIL import Image

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[3]
sys.path.insert(0, str(REPOSITORY))
from scripts.tutorial_catalog import read_catalog
from scripts.generate_notebooks import GUIDES, build_bundle, bundle_path, catalog_entries, file_record, json_bytes, read_file
from scripts.guide_catalog import SCHEMA
from scripts.notebook_execution import execute_bundle, verify_bundle
from scripts import notebook_series, notebook_webm


def write(root, filename, data):
    target = root / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)


def execute(filename):
    notebook = nbformat.read(filename, as_version=4)
    NotebookClient(notebook, timeout=30, shutdown_kernel="immediate",
                   resources={"metadata": {"path": str(filename.parent)}}).execute()
    for cell in notebook.cells:
        cell.metadata.pop("execution", None)
    notebook.metadata.pop("widgets", None)
    nbformat.validate(notebook)
    return notebook


def add_series(bundle, manifest, notebook, profile):
    assets = {}
    frames = []
    stills = []
    relative = "series/source/"
    times = (0., .2, 1.3)
    for index, color in enumerate(((24, 99, 164), (122, 76, 182), (152, 74, 26))):
        image = Image.new("RGB", (640, 480), color)
        frames.append(image)
        with BytesIO() as stream:
            image.save(stream, format="PNG")
            target = f"series/media/state-{index:03d}.png"
            assets[target] = stream.getvalue()
        stills.append({"index": index, "path": target})
        assets[f"{relative}frame-{index}.vtu"] = (
            b'<VTKFile type="UnstructuredGrid"><UnstructuredGrid/></VTKFile>'
        )
    collection = f"{relative}fixture.pvd"
    assets[collection] = ('<VTKFile type="Collection"><Collection>' + ''.join(
        f'<DataSet timestep="{time}" file="frame-{index}.vtu"/>' for index, time in enumerate(times)
    ) + '</Collection></VTKFile>').encode()
    movie = "series/media/animation.webm"
    assets[movie] = notebook_webm.video(frames)
    series = {"cell": "geometry", "times": list(times), "stills": stills, "video": movie,
              "pvd": collection, "bounds": [0., 0., 0., 1., 1., 0.], "scalar_range": [0., 1.],
              "frame_milliseconds": 1000, "resolution": [640, 480],
              "files": [file_record(name, data) for name, data in sorted(assets.items())]}
    target = next(cell for cell in notebook.cells if cell.id == series["cell"])
    target.outputs.append(nbformat.v4.new_output(
        "display_data", data=notebook_series.notebook_output(series, assets, profile),
    ))
    manifest["time_series"] = series
    manifest["outputs"][-1]["kinds"].append("time_series")
    manifest["execution"]["settings"].update(time_series=notebook_series.settings(profile),
                                             time_series_renderer=notebook_series.renderer_digest())
    for filename, data in assets.items():
        write(bundle, filename, data)


def stage(root, *, published_fixture=False):
    catalog_path = Path("site/catalog/catalog.json")
    catalog = read_catalog(REPOSITORY)
    for entry in catalog["entries"]:
        if entry["id"] == "step-1":
            source, page = "examples/step1/step1.py", "docs/tutorials/step-1.md"
        elif entry["id"] == "MCMC-Laplace":
            source, page = "examples/gallery/MCMC-Laplace/driver.py", "docs/code-gallery/mcmc-laplace.md"
        else:
            entry.update(status="planned", python=None, page=None, assets=[], inputs=[],
                         run_profile=None, expected_outputs=[])
            continue
        asset = str(Path(page).parent / "assets/reference.svg")
        source_name = Path(source).name
        expected = 2.5
        entry.update(
            status="published", python=source, page=page, assets=[asset],
            inputs=[
                {"path": "examples/data/value.txt", "target": "data/value.txt", "attribution": "Synthetic fixture"},
                {"path": "examples/data/helper.py", "target": "helper.py", "attribution": "Synthetic fixture"},
                {"path": "examples/data/raw.svg", "target": "assets/raw.svg", "attribution": "Synthetic fixture"},
            ],
            run_profile={"command": f"python {source_name}"},
            expected_outputs=[
                {"cell": "measure", "kind": "text"},
                {"cell": "measure", "kind": "table"},
                {"cell": "measure", "kind": "image"},
                {"cell": "geometry", "kind": "image"},
            ],
        )
        contents = (HERE / "example.py").read_bytes()
        if published_fixture:
            # The Pages producer accepts a static asset in Markdown. Keep the
            # separate richer renderer fixture for untrusted HTML and SVG.
            contents = contents.split(b'# %% id="geometry"')[0]
            contents += b'# %% [markdown] id="geometry"\n# ![Reference area](assets/reference.svg)\n'
            entry["expected_outputs"].pop()
            entry["run_profile"]["execution"] = {"checks": [
                {"cell": "measure", "name": "integral", "expected": expected, "atol": 1e-12, "rtol": 0.0},
            ]}
        if not published_fixture and entry["id"] == "MCMC-Laplace":
            entry["run_profile"]["time_series"] = {
                "pvd": "fixture.pvd", "cell": "geometry", "scalar": "fixture", "association": "point",
                "title": "Moving fixture", "time_unit": "s",
            }
            for name in ("scripts/notebook_series.py", "scripts/notebook_webm.py"):
                write(root, name, (REPOSITORY / name).read_bytes())
        write(root, source, contents)
        write(root, page, b"# Fixture notes\n\nThe downloaded inputs are synthetic.\n")
        write(root, asset, (HERE / "reference.svg").read_bytes())
        write(root, "examples/data/raw.svg", (HERE / "reference.svg").read_bytes())
        write(root, "examples/data/value.txt", b"2.5\n")
        write(root, "examples/data/helper.py", b"def integral(value):\n    return value * 1.0\n")
        if published_fixture:
            continue
        bundle = root / "executed" / bundle_path(entry)
        for filename, data in build_bundle(entry, root).items():
            write(bundle, filename, data)

        manifest = json.loads((bundle / "manifest.json").read_bytes())
        notebook_name = manifest["notebook"]["path"]
        notebook = execute(bundle / notebook_name)
        measure = next(cell for cell in notebook.cells if cell.id == "measure")
        measured, = (output.data["application/json"]["integral"] for output in measure.outputs
                     if "application/json" in output.get("data", {}))
        assert measured == expected
        notebook_bytes = json_bytes(notebook)
        check = {"cell": "measure", "name": "integral", "expected": expected, "atol": 1e-12, "rtol": 0.0}
        manifest.update(
            stage="executed", notebook=file_record(notebook_name, notebook_bytes),
            execution={
                "profile": "short",
                "settings": {"args": [], "timeout_seconds": 30, "threads": 1, "memory_mib": 4096, "checks": [check]},
                "environment": {"python": platform.python_version(), "platform": sys.platform,
                                "machine": platform.machine(), "packages": {}},
                "tools": {"runner_sha256": file_record(HERE.name, Path(__file__).read_bytes())["sha256"],
                          **{tool: version(tool) for tool in ("nbformat", "nbclient", "ipykernel")}},
                "checks": [{**check, "actual": measured}],
            },
            outputs=[
                {"cell": "measure", "kinds": ["text", "table", "math", "image"]},
                {"cell": "geometry", "kinds": ["image"]},
            ],
        )
        if "time_series" in entry["run_profile"]:
            add_series(bundle, manifest, notebook, entry["run_profile"]["time_series"])
            notebook_bytes = json_bytes(notebook)
            manifest["notebook"] = file_record(notebook_name, notebook_bytes)
        write(bundle, notebook_name, notebook_bytes)
        write(bundle, "manifest.json", json_bytes(manifest))
    for entry in catalog["entries"]:
        for record in entry["inputs"]:
            filename = record["path"]
            if not (root / filename).is_file():
                write(root, filename, read_file(REPOSITORY, filename, "examples"))
    write(root, catalog_path, json_bytes(catalog))

    write(root, SCHEMA, (REPOSITORY / SCHEMA).read_bytes())
    standalone = json.loads((REPOSITORY / GUIDES).read_bytes())
    # Published tutorial targets are outside this reduced fixture.
    standalone["entries"] = [
        {**entry, "related": []} for entry in standalone["entries"] if entry["status"] == "static"
    ]
    if not published_fixture:
        directory = "examples/guides/measure-integral"
        guide = {"description": "A synthetic verified integral.", "order": 20,
                 "related": ["step-1#notebook-measure"],
                 "inputs": [
                     {"path": "examples/data/value.txt", "target": "data/value.txt", "attribution": "Synthetic"},
                     {"path": "examples/data/helper.py", "target": "helper.py", "attribution": "Synthetic"},
                     {"path": "examples/data/raw.svg", "target": "assets/reference.svg", "attribution": "Synthetic"},
                 ],
                 "run_profile": {"command": "python measure.py", "execution": {"checks": [
                     {"cell": "measure", "name": "integral", "expected": 2.5, "atol": 1e-12, "rtol": 0.0},
                 ]}},
                 "expected_outputs": [{"cell": "measure", "kind": kind} for kind in ("table", "image")]}
        percent = (HERE / "example.py").read_bytes().split(b'# %% id="geometry"')[0]
        percent += b'# %% [markdown] id="geometry"\n# ![Reference area](assets/reference.svg)\n'
        write(root, f"{directory}/measure.py", percent)
        write(root, f"{directory}/notebook.json", json_bytes(guide))
    write(root, GUIDES, json_bytes(standalone))
    if not published_fixture:
        entry, = [entry for entry in catalog_entries(root, {"published"}) if entry["collection"] == "guide"]
        converted = build_bundle(entry, root)
        files = execute_bundle(entry, converted, "short")
        verify_bundle(entry, converted, files, "short")
        for name, data in files.items():
            write(root / "executed" / bundle_path(entry), name, data)


def check(bundle):
    manifest = json.loads((bundle / "manifest.json").read_bytes())
    notebook_path = bundle / manifest["notebook"]["path"]
    saved = nbformat.read(notebook_path, as_version=4)
    nbformat.validate(saved)
    rerun = execute(notebook_path)
    for notebook in (saved, rerun):
        measure = next(cell for cell in notebook.cells if cell.id == "measure")
        numbers = [output.data["application/json"]["integral"] for output in measure.outputs
                   if "application/json" in output.get("data", {})]
        assert numbers == [2.5]
        assert any("image/png" in output.get("data", {}) for output in measure.outputs)


if __name__ == "__main__":
    action, location = sys.argv[1:]
    root = Path(location).resolve()
    if action == "prepare":
        stage(root, published_fixture=True)
    else:
        {"stage": stage, "check": check}[action](root)
