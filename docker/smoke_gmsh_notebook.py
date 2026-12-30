"""Run the Gmsh smoke checks in the installed Jupyter kernel."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from jupyter_client import KernelManager
from nbclient import NotebookClient
import nbformat


def main(smoke_script):
    for order in ("gmsh-first", "dealii-first"):
        code = (
            "import runpy, sys\n"
            f"assert sys.prefix == {sys.prefix!r}, sys.executable\n"
            f"runpy.run_path({str(smoke_script)!r})['smoke']({order!r})"
        )
        notebook = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(code)])
        with TemporaryDirectory() as work:
            manager = KernelManager(
                kernel_name="python3", transport="ipc", ip=str(Path(work) / "kernel"),
                connection_file=str(Path(work) / "connection.json"),
            )
            NotebookClient(notebook, km=manager, timeout=90).execute(cwd=work, cleanup_kc=True)
        streams = "".join(output.text for output in notebook.cells[0].outputs
                          if output.output_type == "stream")
        assert f"Gmsh/VTK smoke passed ({order})" in streams, streams
        print(streams, end="")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
