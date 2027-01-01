"""Launch one bundled tutorial as an MPI program from a notebook kernel."""

from importlib.util import find_spec
import json
import os
from pathlib import Path
import runpy
import shutil
import signal
import subprocess
import sys
import tempfile

MAX_RANKS = 8
MPI_CAPABILITIES = ("petsc",)
MAX_TEXT_BYTES = 1024**2
WORKER = "PY_DEALII_MPI_NOTEBOOK_WORKER"


def mpi_profile(run_profile):
    """Return a normalized MPI profile, or None for a serial chapter."""
    if "mpi" not in run_profile:
        return None
    declaration = run_profile["mpi"]
    if not isinstance(declaration, dict) or set(declaration) - {"ranks", "capabilities"}:
        raise ValueError("MPI profile must contain ranks and optional capabilities")
    ranks = declaration.get("ranks")
    if type(ranks) is not int or not 2 <= ranks <= MAX_RANKS:
        raise ValueError(f"MPI ranks must be an integer between 2 and {MAX_RANKS}")
    capabilities = declaration.get("capabilities", [])
    if not isinstance(capabilities, list) or any(
        capability not in MPI_CAPABILITIES for capability in capabilities
    ):
        raise ValueError("unsupported MPI profile capability")
    if len(set(capabilities)) != len(capabilities):
        raise ValueError("duplicate MPI profile capability")
    return {"ranks": ranks, "capabilities": sorted(capabilities)}


def _read_text(stream):
    stream.seek(0)
    return stream.read(MAX_TEXT_BYTES).decode("utf-8", errors="replace")


def launch(script, *, ranks, capabilities=(), args=(), timeout=60):
    """Return rank-zero text, PNGs and the observed communicator size."""
    if type(ranks) is not int or not 1 <= ranks <= MAX_RANKS:
        raise ValueError(f"MPI launch requires between 1 and {MAX_RANKS} ranks")
    if any(key in os.environ for key in (WORKER, "OMPI_COMM_WORLD_RANK", "PMI_RANK", "PMIX_RANK")):
        raise RuntimeError("The notebook launcher must run outside an MPI worker")
    executable = shutil.which("mpiexec")
    if executable is None:
        raise RuntimeError("MPI notebooks require mpiexec on PATH")
    script = Path(script).resolve(strict=True)
    with (tempfile.TemporaryDirectory(prefix="dealii-notebook-mpi-") as directory,
          tempfile.TemporaryFile() as stdout,
          tempfile.TemporaryFile() as stderr):
        output = Path(directory)
        settings = json.dumps([str(script), str(output), ranks, list(capabilities), list(args)])
        environment = {**os.environ, WORKER: "1", "MPLBACKEND": "Agg"}
        # Notebook jobs run on one host, including offline containers with loopback only.
        environment.update(OMPI_MCA_btl="self,tcp", OMPI_MCA_btl_tcp_if_include="lo")
        command = [executable, "--host", f"localhost:{ranks}", "-n", str(ranks),
                   sys.executable, "-s", __file__, settings]
        with subprocess.Popen(command, cwd=script.parent, env=environment, stdout=stdout,
                              stderr=stderr, start_new_session=True) as process:
            try:
                status = process.wait(timeout=timeout)
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
        if status:
            raise RuntimeError(f"MPI tutorial exited with status {status}: {_read_text(stderr)}")
        observed = json.loads((output / "world.json").read_text(encoding="utf-8"))
        if observed["ranks"] != ranks:
            raise RuntimeError(f"MPI tutorial expected {ranks} ranks, observed {observed['ranks']}")
        figures = [file.read_bytes() for file in sorted(output.glob("figure-*.png"))]
        return _read_text(stdout), figures, observed


def display_notebook(script, profile, *, args, timeout):
    """Run a downloaded bundle and relay the rank-zero result to Jupyter."""
    from IPython.display import Image, display

    record = os.environ.get("PY_DEALII_MPI_NOTEBOOK_RECORD")
    if record:
        settings = json.loads(os.environ["PY_DEALII_MPI_NOTEBOOK_SETTINGS"])
        args, timeout = settings["args"], settings["timeout_seconds"]
        ranks = profile["ranks"]
    else:
        ranks = int(os.environ.get("PY_DEALII_NOTEBOOK_RANKS", profile["ranks"]))
        if ranks not in (1, profile["ranks"]):
            raise ValueError("Choose one rank or the chapter's declared MPI rank count")
    text, figures, observed = launch(script, ranks=ranks, capabilities=profile["capabilities"],
                                     args=args, timeout=timeout)
    if text:
        print(text, end="")
    for figure in figures:
        display(Image(data=figure, format="png"))
    if record:
        Path(record).write_text(json.dumps(observed), encoding="utf-8")


def _run_worker(script, output, ranks, capabilities, args):
    from mpi4py import MPI

    rank = MPI.COMM_WORLD.Get_rank()
    observed = MPI.COMM_WORLD.Get_size()
    if observed != ranks:
        raise RuntimeError(f"MPI tutorial expected {ranks} ranks, observed {observed}")
    if "petsc" in capabilities:
        try:
            from dealii import PETScWrappers
        except ImportError as error:
            raise RuntimeError("This MPI chapter requires a PETSc-enabled py-dealii image") from error
        if not PETScWrappers.is_available():
            raise RuntimeError("This MPI chapter requires a PETSc-enabled py-dealii image")
    script = Path(script)
    sys.argv = [script.name, *args]
    sys.path[0] = str(script.parent)
    if rank != 0:
        with open(os.devnull, "w", encoding="utf-8") as quiet:
            os.dup2(quiet.fileno(), sys.stdout.fileno())
        runpy.run_path(str(script), run_name="__main__")
        return

    output = Path(output)
    if find_spec("matplotlib") is not None:
        from matplotlib import pyplot

        saved = {}

        def save_figures(*_args, **_kwargs):
            for number in pyplot.get_fignums():
                figure = pyplot.figure(number)
                index = saved.setdefault(figure, len(saved))
                figure.savefig(output / f"figure-{index:04}.png")

        pyplot.show = save_figures
        runpy.run_path(str(script), run_name="__main__")
        save_figures()
    else:
        runpy.run_path(str(script), run_name="__main__")
    implementation, version = MPI.get_vendor()
    provenance = {"mode": "mpiexec", "ranks": observed, "implementation": implementation,
                  "version": ".".join(map(str, version))}
    (output / "world.json").write_text(json.dumps(provenance), encoding="utf-8")


if __name__ == "__main__":
    _run_worker(*json.loads(sys.argv[1]))
