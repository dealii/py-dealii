"""Execute and validate catalog notebook bundles independently of conversion."""

import asyncio
import base64
import binascii
import hashlib
from html import escape
from html.parser import HTMLParser
from importlib.metadata import distributions, version
from io import BytesIO
import json
import math
import os
from pathlib import Path
import platform
import re
import sys
import tempfile

import nbformat


if __package__:
    from . import notebook_series
else:
    import notebook_series


HERE = Path(__file__).resolve().parent
LIMITS = {"timeout_seconds": 60, "threads": 1, "memory_mib": 4096}
CELL_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
CHECK_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]*")
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
PATHS = re.compile(r"(?<![\w/])(?:[A-Za-z]:[\\/]|/)(?:[^\s<>'\":/\\]+[/\\])+[^\s<>'\":,;)]+")
SECRETS = re.compile(
    r"(?i)\b((?:[\w-]*(?:token|password|secret|api[_-]?key)|authorization)"
    r"[\"']?\s*[:=]\s*[\"']?)(?:bearer\s+)?[^\s&\"'<>;,}]+"
)
URL_AUTH = re.compile(r"(https?://)[^\s/@]+@")
TOKEN = re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,})\b")
WIDGET = "application/vnd.jupyter.widget-view+json"
NUMERICAL = "application/json"
MIME_KINDS = {
    "text/plain": "text",
    "text/markdown": "text",
    "text/html": "table",
    "text/latex": "math",
    "image/png": "image",
}
IMAGE_SIZE = 4096
MAX_PNG = 16 * 1024**2


def effective_profile(entry, profile):
    run_profile = entry["run_profile"]
    if profile == "full" and "full" not in run_profile:
        raise ValueError(f"{entry['id']}: no full reference profile declared")
    declared = run_profile.get("execution" if profile == "short" else "full", {})
    if not isinstance(declared, dict) or set(declared) - {*LIMITS, "args", "checks"}:
        raise ValueError("invalid execution profile settings")
    settings = {**LIMITS, "args": [], "checks": [], **declared}
    if "mpi" in run_profile:
        if __package__:
            from .notebook_mpi import mpi_profile
        else:
            from notebook_mpi import mpi_profile
        settings["mpi"] = mpi_profile(run_profile)
    if "time_series" in run_profile:
        settings["time_series"] = notebook_series.settings(run_profile["time_series"])
        settings["time_series_renderer"] = notebook_series.renderer_digest()
    for key in LIMITS:
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    args = settings["args"]
    if not isinstance(args, list) or not all(isinstance(arg, str) and "\0" not in arg for arg in args):
        raise ValueError("profile args must be a list of strings without NUL characters")
    checks = settings["checks"]
    if not isinstance(checks, list):
        raise ValueError("profile checks must be a list")
    seen = set()
    for check in checks:
        if (not isinstance(check, dict) or set(check) != {"cell", "name", "expected", "atol", "rtol"}
                or not isinstance(check["cell"], str) or not CELL_ID.fullmatch(check["cell"])
                or not isinstance(check["name"], str) or not CHECK_NAME.fullmatch(check["name"])
                or not all(finite_number(check[key]) for key in ("expected", "atol", "rtol"))
                or min(check["atol"], check["rtol"]) < 0):
            raise ValueError(f"invalid numerical check declaration {check!r}")
        key = check["cell"], check["name"]
        if key in seen:
            raise ValueError(f"duplicate numerical check {key[1]} in cell {key[0]}")
        seen.add(key)
    return settings


def finite_number(value):
    return type(value) in (int, float) and abs(value) <= sys.float_info.max


def redact(text, private_paths=()):
    text = ANSI.sub("", text)
    text = URL_AUTH.sub(r"\1", text)
    text = SECRETS.sub(r"\1[redacted]", text)
    text = TOKEN.sub("[redacted]", text)
    for path in private_paths:
        text = text.replace(path, "[path]")
    return PATHS.sub("[path]", text)


class Tables(HTMLParser):
    """Keep table structure and text without scripts, styling or external references."""

    tags = {"table", "caption", "thead", "tbody", "tfoot", "tr", "th", "td", "strong", "em",
            "b", "i", "code", "sub", "sup", "br"}

    def __init__(self, value, private_paths):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.depth = 0
        self.private_paths = private_paths
        self.feed(value)
        self.close()

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.depth += 1
        if not self.depth or tag not in self.tags:
            return
        attrs = "".join(
            f' {key}="{value}"' for key, value in attrs
            if value and ((key in {"colspan", "rowspan"} and re.fullmatch(r"[1-9][0-9]{0,2}", value))
                          or (key == "scope" and value in {"row", "col", "rowgroup", "colgroup"}))
        )
        self.parts.append(f"<{tag}{attrs}>")

    def handle_endtag(self, tag):
        if self.depth and tag in self.tags and tag != "br":
            self.parts.append(f"</{tag}>")
            if tag == "table":
                self.depth -= 1

    def handle_data(self, data):
        if self.depth:
            self.parts.append(escape(redact(data, self.private_paths), quote=False))


def png_bytes(value):
    from PIL import Image, UnidentifiedImageError

    try:
        if not isinstance(value, str) or len(value) > 4 * (MAX_PNG // 3 + 1):
            raise ValueError("oversized or invalid inline PNG")
        binary = base64.b64decode(value, validate=True)
        with Image.open(BytesIO(binary), formats=["PNG"]) as image:
            if max(image.size) > IMAGE_SIZE or min(image.size) < 2 or image.n_frames != 1:
                raise ValueError("expected a static PNG between 2 and 4096 pixels per side")
            image.verify()
        return binary
    except (OSError, UnidentifiedImageError, binascii.Error, Image.DecompressionBombError) as error:
        raise ValueError("invalid inline PNG") from error


def clean_png(value):
    from PIL import Image

    # Re-encode the pixels so textual PNG metadata and EXIF never reach the bundle.
    with Image.open(BytesIO(png_bytes(value))) as image:
        pixels = image.convert("RGBA" if "A" in image.getbands() or "transparency" in image.info else "RGB")
        pixels.info.clear()
        if all(low == high for low, high in pixels.getextrema()):
            raise ValueError("blank inline PNG")
        result = BytesIO()
        pixels.save(result, format="PNG")
    return base64.b64encode(result.getvalue()).decode("ascii")


def clean_outputs(notebook, settings, private_paths):
    checks_by_cell = {}
    for check in settings["checks"]:
        checks_by_cell.setdefault(check["cell"], set()).add(check["name"])
    notebook.metadata.pop("widgets", None)
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        try:
            outputs = []
            widget = False
            for output in cell.outputs:
                if output.output_type == "stream":
                    output.text = redact(output.text, private_paths)
                    outputs.append(output)
                    continue
                if output.output_type == "error":
                    raise ValueError(output.ename)
                widget |= WIDGET in output.data
                data = {}
                for mime in MIME_KINDS.keys() & output.data.keys():
                    value = output.data[mime]
                    if mime == "image/png":
                        data[mime] = clean_png(value)
                    elif mime == "text/html":
                        table = Tables(value, private_paths)
                        if table.parts and not table.depth:
                            data[mime] = "".join(table.parts)
                    elif value.strip():
                        data[mime] = redact(value, private_paths)
                # Omit widget fallback representations such as "Plotter(...)".
                if WIDGET in output.data:
                    data.pop("text/plain", None)
                values = output.data.get(NUMERICAL)
                if isinstance(values, dict):
                    values = {name: values[name] for name in checks_by_cell.get(cell.id, ())
                              if name in values and finite_number(values[name])}
                    if values:
                        data[NUMERICAL] = values
                if data:
                    metadata = output.metadata.get("image/png", {})
                    output.metadata = {}
                    if "image/png" in data:
                        labels = {"alt": f"Figure from cell {cell.id}"}
                        if isinstance(metadata, dict):
                            labels.update({key: redact(metadata[key], private_paths)
                                           for key in ("alt", "caption")
                                           if isinstance(metadata.get(key), str) and metadata[key].strip()})
                        output.metadata["image/png"] = labels
                    output.data = data
                    outputs.append(output)
            if widget and not any("image/png" in output.get("data", {}) for output in outputs):
                raise ValueError("widget-only output requires a static inline PNG in the same cell")
            cell.outputs = outputs
        except (ValueError, OSError) as error:
            raise ValueError(f"cell {cell.id}: {error}") from error


def inspect_outputs(notebook, entry, settings):
    """Check that the saved notebook contains all declared results and measurements."""
    outputs = {}
    reported = {}
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        kinds = set()
        for output in cell.outputs:
            if output.output_type == "stream":
                if output.text.strip():
                    kinds.add("text")
                continue
            if output.output_type not in {"display_data", "execute_result"}:
                raise ValueError(f"cell {cell.id}: unexpected {output.output_type} output")
            data = output.data
            if notebook_series.OUTPUT_MIME in data:
                kinds.add("time_series")
                continue
            if data.keys() - {*MIME_KINDS, NUMERICAL}:
                raise ValueError(f"cell {cell.id}: unexpected output MIME type")
            kinds.update(MIME_KINDS[mime] for mime in MIME_KINDS.keys() & data.keys() if data[mime])
            if "image/png" in data:
                try:
                    png_bytes(data["image/png"])
                except ValueError as error:
                    raise ValueError(f"cell {cell.id}: {error}") from error
            for name, value in data.get(NUMERICAL, {}).items():
                key = cell.id, name
                if key in reported:
                    raise ValueError(f"cell {cell.id}: duplicate measurement {name}")
                reported[key] = value
        if kinds:
            outputs[cell.id] = kinds
    for expected in entry["expected_outputs"]:
        if expected["kind"] not in outputs.get(expected["cell"], ()):
            raise ValueError(f"cell {expected['cell']}: missing expected {expected['kind']} output")
    checks = []
    for check in settings["checks"]:
        cell, name = check["cell"], check["name"]
        actual = reported.pop((cell, name), None)
        if not finite_number(actual) or not math.isclose(actual, check["expected"],
                                                        abs_tol=check["atol"], rel_tol=check["rtol"]):
            raise ValueError(f"cell {cell}: numerical check {name} got {actual!r}, "
                             f"expected {check['expected']} (atol={check['atol']}, rtol={check['rtol']})")
        checks.append({**check, "actual": actual})
    if reported:
        raise ValueError("undeclared numerical measurements")
    if not outputs:
        raise ValueError("no visible notebook results")
    return [{"cell": cell, "kinds": sorted(kinds)} for cell, kinds in outputs.items()], checks


def tool_versions():
    digest = hashlib.sha256()
    for name in ("generate_notebooks.py", "notebook_execution.py", "notebook_kernel.py"):
        digest.update((HERE / name).read_bytes())
    return {"runner_sha256": digest.hexdigest(),
            **{name: version(name) for name in ("nbformat", "nbclient", "ipykernel")}}


def environment_record():
    return {
        "python": platform.python_version(),
        "platform": platform.system(),
        "machine": platform.machine(),
        "packages": dict(sorted((dist.metadata["Name"], dist.version) for dist in distributions())),
    }


def kernel_environment(scratch, script, settings):
    # These are process settings needed by the interpreter, native loader and JIT compiler.
    env = {key: os.environ[key] for key in ("PATH", "LD_LIBRARY_PATH", "LANG", "LC_ALL",
                                           "CXX", "CCACHE_DIR", "CCACHE_BASEDIR",
                                           "VTK_DEFAULT_OPENGL_WINDOW") if key in os.environ}
    for name in ("JUPYTER_CONFIG_DIR", "JUPYTER_RUNTIME_DIR", "JUPYTER_DATA_DIR", "IPYTHONDIR",
                 "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "MPLCONFIGDIR", "TMPDIR"):
        env[name] = str(scratch / name.lower())
        Path(env[name]).mkdir()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                 "VTK_SMP_MAX_THREADS", "DEAL_II_NUM_THREADS", "LP_NUM_THREADS"):
        env[name] = str(settings["threads"])
    env.setdefault("VTK_DEFAULT_OPENGL_WINDOW", "vtkOSOpenGLRenderWindow")
    env.update(PYVISTA_OFF_SCREEN="true", PYVISTA_JUPYTER_BACKEND="static",
               LIBGL_ALWAYS_SOFTWARE="true", MPLBACKEND="module://matplotlib_inline.backend_inline",
               PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
               PY_DEALII_NOTEBOOK_RUN=json.dumps([settings, script]))
    return env


def validate_mpi_provenance(record, profile):
    if profile is None and record is None:
        return
    if (profile is None or not isinstance(record, dict)
            or set(record) != {"mode", "ranks", "implementation", "version"}
            or record["mode"] != "mpiexec" or record["ranks"] != profile["ranks"]
            or any(not isinstance(record[key], str) or not record[key].strip()
                   for key in ("implementation", "version"))):
        raise ValueError("Invalid MPI execution provenance")


def run_kernel(notebook, converted, script, settings):
    from jupyter_client import AsyncKernelManager
    from jupyter_client.kernelspec import KernelSpecManager
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError, CellTimeoutError, DeadKernelError

    cell_id = "kernel startup"

    def mark_cell(cell, **_):
        nonlocal cell_id
        if cell.cell_type == "code" and cell.source.strip():
            cell_id = f"cell {cell.id}"

    # Unix sockets avoid opening ports. Keep socket paths short even with a long TMPDIR.
    with (tempfile.TemporaryDirectory(prefix="notebook-run-") as directory,
          tempfile.TemporaryDirectory(prefix="nb-ipc-", dir="/tmp") as ipc):
        root = Path(directory)
        work = root / "bundle"
        work.mkdir()
        scratch = root / "scratch"
        scratch.mkdir()
        for path, data in converted.items():
            if path in {"manifest.json", Path(script).with_suffix(".ipynb").name}:
                continue
            target = work / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        env = kernel_environment(scratch, script, settings)
        launch_record = scratch / "mpi-launch.json"
        timeout = settings["timeout_seconds"]
        if "mpi" in settings:
            env.update(PY_DEALII_MPI_NOTEBOOK_RECORD=str(launch_record),
                       PY_DEALII_MPI_NOTEBOOK_SETTINGS=json.dumps(settings))
            if "HOME" in os.environ:
                # Open MPI expects its invoking user's home in the environment.
                env["HOME"] = os.environ["HOME"]
            # The MPI launcher owns the deadline and needs time to stop workers.
            timeout += 10
        spec = scratch / "python3"
        spec.mkdir()
        (spec / "kernel.json").write_text(json.dumps({
            "argv": [sys.executable, "-s", str(HERE / "notebook_kernel.py"),
                     "-f", "{connection_file}"],
            "display_name": "Python 3", "language": "python",
        }), encoding="utf-8")
        manager = AsyncKernelManager(
            connection_file=str(scratch / "kernel.json"),
            transport="ipc", ip=str(Path(ipc) / "kernel"),
            kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(scratch)], ensure_native_kernel=False),
        )
        client = NotebookClient(notebook, km=manager, on_cell_start=mark_cell,
                                startup_timeout=timeout, timeout=timeout, shutdown_kernel="immediate",
                                store_widget_state=False, record_timing=False,
                                force_raise_errors=True, raise_on_iopub_timeout=True)

        async def execute():
            task = asyncio.create_task(client.async_execute(cwd=str(work), env=env, cleanup_kc=True))
            try:
                done, _ = await asyncio.wait({task}, timeout=timeout)
                if not done:
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
                    raise asyncio.TimeoutError
                task.result()
            finally:
                # The client normally cleans up, including on cell failure. If startup
                # was cancelled before it entered its context, the manager still owns the process.
                if manager.has_kernel:
                    await manager.shutdown_kernel(now=True)
                if client.kc is not None:
                    client.kc.stop_channels()

        private_paths = sorted({str(root), ipc, str(HERE.parent), str(Path.home()), sys.prefix},
                               key=len, reverse=True)
        try:
            asyncio.run(execute())
        except (asyncio.TimeoutError, CellTimeoutError):
            raise ValueError(f"{cell_id}: timeout after {settings['timeout_seconds']} s") from None
        except CellExecutionError as error:
            raise ValueError(f"{cell_id}: {redact(error.ename + ': ' + error.evalue, private_paths)}") from None
        except (DeadKernelError, RuntimeError) as error:
            raise ValueError(f"{cell_id}: {redact(str(error), private_paths)}") from None
        mpi = json.loads(launch_record.read_text(encoding="utf-8")) if launch_record.exists() else None
        validate_mpi_provenance(mpi, settings.get("mpi"))
        series = notebook_series.render(work, settings["time_series"]) if "time_series" in settings else None
        return private_paths, mpi, series


def validate_cells(notebook, converted):
    """Compare protected fields against the converted notebook."""
    for key in ("nbformat", "nbformat_minor", "metadata"):
        if notebook[key] != converted[key]:
            raise ValueError(f"changed notebook {key}")
    if len(notebook.cells) != len(converted.cells):
        raise ValueError("missing or extra notebook cells")
    count = 0
    for cell, clean in zip(notebook.cells, converted.cells):
        if {key: value for key, value in cell.items() if key not in {"outputs", "execution_count"}} != {
                key: value for key, value in clean.items() if key not in {"outputs", "execution_count"}}:
            raise ValueError(f"changed cell {clean.id}")
        if cell.cell_type != "code":
            continue
        if cell.source.strip():
            count += 1
            if cell.execution_count != count:
                raise ValueError(f"cell {cell.id}: incomplete execution count")
        elif cell.execution_count is not None or cell.outputs:
            raise ValueError(f"cell {cell.id}: unexpected output for empty cell")


def execute_bundle(entry, converted, profile):
    if __package__:
        from .generate_notebooks import file_record, json_bytes
    else:
        from generate_notebooks import file_record, json_bytes

    manifest = json.loads(converted["manifest.json"])
    settings = effective_profile(entry, profile)
    notebook_name = manifest["notebook"]["path"]
    original = nbformat.reads(converted[notebook_name].decode(), as_version=4)
    notebook = nbformat.reads(converted[notebook_name].decode(), as_version=4)
    private_paths, mpi, series = run_kernel(notebook, converted, manifest["source"]["path"], settings)
    notebook.metadata = original.metadata
    clean_outputs(notebook, settings, private_paths)
    assets = {}
    if series is not None:
        rendered, assets = series
        options = settings["time_series"]
        cells = [cell for cell in notebook.cells if cell.cell_type == "code" and cell.source.strip()]
        target = cells[-1] if cells else None
        if "cell" in options:
            target = next((cell for cell in cells if cell.id == options["cell"]), None)
        if target is None:
            raise ValueError("time-series target is not an executed code cell")
        manifest["time_series"] = {**rendered, "cell": target.id,
                                   "files": [file_record(name, data) for name, data in sorted(assets.items())]}
        target.outputs.append(nbformat.v4.new_output(
            "display_data", data=notebook_series.notebook_output(rendered, assets, options),
        ))
    validate_cells(notebook, original)
    nbformat.validate(notebook)
    outputs, checks = inspect_outputs(notebook, entry, settings)
    executed = json_bytes(notebook)
    manifest.update(stage="executed", notebook=file_record(notebook_name, executed), outputs=outputs,
                    execution={"profile": profile, "settings": settings, "environment": environment_record(),
                               "tools": tool_versions(), "checks": checks})
    if mpi is not None:
        manifest["execution"]["mpi"] = mpi
    return {**converted, **assets, notebook_name: executed, "manifest.json": json_bytes(manifest)}


def verify_bundle(entry, converted, existing, profile):
    if __package__:
        from .generate_notebooks import file_record
    else:
        from generate_notebooks import file_record

    clean = json.loads(converted["manifest.json"])
    saved = json.loads(existing["manifest.json"])
    notebook_name = clean["notebook"]["path"]
    for path in converted.keys() - {"manifest.json", notebook_name}:
        if converted[path] != existing[path]:
            raise ValueError(f"changed {path}")
    if saved.get("stage") != "executed":
        raise ValueError("expected an executed manifest")
    for key in clean.keys() - {"stage", "notebook"}:
        if clean[key] != saved.get(key):
            raise ValueError(f"stale manifest {key}")
    if file_record(notebook_name, existing[notebook_name]) != saved.get("notebook"):
        raise ValueError(f"changed {notebook_name} digest")
    execution = saved["execution"]
    settings = effective_profile(entry, profile)
    if execution["profile"] != profile or execution["settings"] != settings:
        raise ValueError("stale execution profile")
    validate_mpi_provenance(execution.get("mpi"), settings.get("mpi"))
    if execution["tools"] != tool_versions():
        raise ValueError("stale execution tools")
    if execution["environment"] != environment_record():
        raise ValueError("stale execution environment")
    notebook = nbformat.reads(existing[notebook_name].decode(), as_version=4)
    nbformat.validate(notebook)
    original = nbformat.reads(converted[notebook_name].decode(), as_version=4)
    validate_cells(notebook, original)
    verify_time_series(notebook, saved, settings, existing)
    outputs, checks = inspect_outputs(notebook, entry, settings)
    if outputs != saved["outputs"] or checks != execution["checks"]:
        raise ValueError("incomplete or stale recorded outputs or numerical checks")


def verify_time_series(notebook, manifest, settings, existing):
    outputs = [(cell.id, output.data) for cell in notebook.cells if cell.cell_type == "code"
               for output in cell.outputs if notebook_series.OUTPUT_MIME in output.get("data", {})]
    configured = settings.get("time_series")
    if configured is None:
        if outputs or "time_series" in manifest:
            raise ValueError("unexpected time-series output")
        return
    series = manifest["time_series"]
    assets = notebook_series.read_assets(manifest, existing.__getitem__)
    expected = notebook_series.notebook_output(series, assets, configured)
    if outputs != [(series["cell"], expected)] or configured.get("cell", series["cell"]) != series["cell"]:
        raise ValueError("missing or changed notebook time-series output")
