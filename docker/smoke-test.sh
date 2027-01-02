#!/usr/bin/env bash
set -euo pipefail

image=${1:?Pass the locally built notebook image}
repository=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
docker run --rm --network none --cpus=2 \
    --mount "type=bind,src=$repository,dst=/checkout,readonly" \
    -e PYTHONPATH=/checkout -e PYTHONDONTWRITEBYTECODE=1 \
    "$image" bash -ec '
        test "$(id -u)" -ne 0
        test -w . && test -w Start.ipynb && test -w Poisson.ipynb
        python /checkout/docker/smoke_notebooks.py /checkout
        python /checkout/docker/smoke_gmsh_notebook.py /checkout/.github/dependencies/gmsh-smoke.py
        python /checkout/docker/test_notebook_downloads.py -v
        command -v mpiexec
        python -c "from mpi4py import MPI"
        python -m unittest discover -s /checkout/scripts/tests -p test_notebook_mpi.py -v
        PY_DEALII_REQUIRE_PYVISTA=1 python -m pytest -q -p no:cacheprovider \
            /checkout/tests/discretization/test_function_plot.py
    '
docker run --rm -i --network none --cpus=2 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
    "$image" bash -se <<'CHECK'
python - <<'PY'
from importlib.metadata import distribution
from pathlib import Path
import dealii
import dealii._native
import dealii_ufl

for name, module in (("py-dealii", dealii), ("dealii-ufl", dealii_ufl)):
    dist = distribution(name)
    assert Path(module.__file__).is_relative_to(Path(dist.locate_file("")))
    print(f"Installed {name} {dist.version}: {module.__file__}")
assert Path(dealii._native.__file__).is_file()
assert not Path("/home/dealii/source").exists()
assert not Path("/home/dealii/build").exists()
PY
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export work
python - <<'PY'
import os
from pathlib import Path

import nbformat

work = Path(os.environ["work"])
start = nbformat.read("Start.ipynb", as_version=4)
start.cells.append(nbformat.v4.new_code_cell(
    '%matplotlib inline\n'
    'import dealii as d\n'
    'tria = d.Triangulation()\n'
    'd.GridGenerator.subdivided_hyper_rectangle(tria, [2, 1], (0., 0.), (2., 1.))\n'
    'ax = tria.plot()\n'
    'assert len(ax.collections[0].get_segments()) == 7',
    id="triangulation-plot-inline",
))
start.cells.append(nbformat.v4.new_code_cell(
    'from scipy.sparse import csr_array\n'
    'dh = d.DoFHandler(tria)\n'
    'dh.distribute_dofs(d.FE_Q(1))\n'
    'pattern = d.DoFTools.make_sparsity_pattern(dh)\n'
    'csr = pattern.to_csr()\n'
    'assert isinstance(csr, csr_array) and csr.dtype == bool\n'
    'assert csr.has_canonical_format and csr.nnz == pattern.n_nonzero_elements()',
    id="sparsity-scipy",
))
nbformat.write(start, work / "Start.ipynb")
poisson = nbformat.read("Poisson.ipynb", as_version=4)
for cell_id in ("inline-plot-code", "inline-plot-q2"):
    cell = next(cell for cell in poisson.cells if cell.id == cell_id)
    assert any(output.get("data", {}).get("image/png") for output in cell.outputs), cell_id
poisson.cells.append(nbformat.v4.new_code_cell(
    'u_q2.assign(np.zeros(u_q2.function_space.n_dofs))\n'
    'display(u_q2.plot(**preview), include=["image/png"])',
    id="inline-plot-reexecution",
))
nbformat.write(poisson, work / "Poisson.ipynb")
poisson.cells.insert(0, nbformat.v4.new_code_cell(
    'import pyvista\nimport vtkmodules.vtkRenderingOpenGL2',
    id="import-vtk-first",
))
nbformat.write(poisson, work / "Poisson-vtk-first.ipynb")
PY
for notebook in "$work/Start.ipynb" "$work/Poisson.ipynb" "$work/Poisson-vtk-first.ipynb"; do
    jupyter nbconvert --execute --to notebook --ExecutePreprocessor.timeout=180 \
        --output="$work/checked-${notebook##*/}" "$notebook"
done
python - <<'PY'
import base64
import io
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
import pyvista
# Import the backend to register its render window factory with VTK.
from vtkmodules import vtkRenderingOpenGL2
from vtkmodules.vtkRenderingCore import vtkRenderWindow


def decode_png(cell, expected_size=None):
    images = [
        "".join(output["data"]["image/png"])
        for output in cell["outputs"]
        if "image/png" in output.get("data", {})
    ]
    assert len(images) == 1, f"Expected a single inline PNG in {cell['id']}"
    with Image.open(io.BytesIO(base64.b64decode(images[0], validate=True))) as image:
        assert image.format == "PNG"
        if expected_size is not None:
            assert image.size == expected_size
        pixels = np.asarray(image.convert("RGB"))
    assert np.unique(pixels.reshape(-1, 3), axis=0).shape[0] > 16
    return pixels


work = Path(os.environ["work"])
renderer = vtkRenderWindow().GetClassName()
assert renderer == "vtkOSOpenGLRenderWindow", renderer
print(f"PyVista {pyvista.__version__}, VTK {pyvista.vtk_version_info}, renderer {renderer}")
for notebook in ("Start", "Poisson", "Poisson-vtk-first"):
    nb = json.loads((work / f"checked-{notebook}.ipynb").read_text())
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            assert cell["execution_count"] is not None
            for output in cell["outputs"]:
                assert output["output_type"] != "error"
                if output["output_type"] == "stream":
                    print("".join(output["text"]), end="")
    cells = {cell["id"]: cell for cell in nb["cells"]}
    if notebook == "Start":
        decode_png(cells["triangulation-plot-inline"])
    else:
        decode_png(cells["inline-plot-code"], (600, 440))
        solution = decode_png(cells["inline-plot-q2"], (600, 440))
        changed = decode_png(cells["inline-plot-reexecution"], (600, 440))
        assert not np.array_equal(solution, changed), "The PNG did not respond to changed DoF values"
PY
CHECK

container=$(docker run -d --rm --cpus=2 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
    -p 127.0.0.1::8888 "$image")
trap 'docker stop -t 3 "$container" >/dev/null || true' EXIT
port=$(docker port "$container" 8888/tcp | cut -d: -f2)
url=http://127.0.0.1:$port
# Docker can accept and reset a connection before Jupyter binds its port.
for attempt in {1..60}; do
    if curl -fs --max-time 2 "$url/login" >/dev/null; then
        break
    fi
    if [[ $attempt == 60 ]]; then
        echo "Jupyter did not become ready" >&2
        exit 1
    fi
    sleep 1
done
# Keep the server token out of CI logs.
token=$(docker exec "$container" python -c \
    'from jupyter_server.serverapp import list_running_servers
print(next(list_running_servers())["token"])')
test -n "$token"
test "$(curl -s -o /dev/null -w '%{http_code}' "$url/api/contents/Start.ipynb")" = 403
curl -fsS -H "Authorization: token $token" "$url/api/contents/Start.ipynb" |
    python3 -c 'import json, sys
assert json.load(sys.stdin)["type"] == "notebook"'
landing=$(curl -fsSL -H "Authorization: token $token" -o /dev/null -w '%{url_effective}' "$url/")
test "$landing" = "$url/notebooks/Start.ipynb"
docker exec -i "$container" python - <<'PY'
import json
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

from jupyter_client.session import Session
from jupyter_server.serverapp import list_running_servers
import nbformat
from websocket import create_connection

server = next(list_running_servers())
base = "127.0.0.1:8888"
auth = {"Authorization": f"token {server['token']}"}


def api(path, method, data=None):
    headers = {**auth, "Content-Type": "application/json"}
    request = Request(f"http://{base}/api/{path}", data=data, headers=headers, method=method)
    with urlopen(request, timeout=60) as response:
        return response.read()


notebook = nbformat.read("Poisson.ipynb", as_version=4)
cells = {cell.id: cell.source for cell in notebook.cells}
start = nbformat.read("Start.ipynb", as_version=4)
index = next(cell.source for cell in start.cells if cell.id == "catalog-index")
for file in sorted(Path("downloads").rglob("*")):
    if file.is_file():
        response = json.loads(api(f"contents/{quote(file.as_posix())}?content=0", "GET"))
        assert response["path"] == file.as_posix(), response
        if file.suffix == ".ipynb":
            assert response["type"] == "notebook", response
        if file.as_posix() == "downloads/tutorial/step-6/step6.ipynb":
            assert f"]({file.as_posix()})" in index
            opened_notebook = json.loads(api(f"contents/{quote(file.as_posix())}", "GET"))
            saved = {cell["id"]: cell for cell in opened_notebook["content"]["cells"]}
            intro = "".join(saved["intro"]["source"]).splitlines()
            assert "https://dealii.org/9.8.0/doxygen/deal.II/step_6.html" in intro[2]
            assert "https://github.com/dealii/dealii/tree/v9.8.0/examples/step-6" in intro[2]
            assert any(o.get("data", {}).get("image/png")
                       for o in saved["solution-and-indicator"]["outputs"])
payload = json.dumps({
    "path": "Poisson.ipynb", "type": "notebook", "kernel": {"name": "python3"},
}).encode()
opened = json.loads(api("sessions", "POST", payload))
try:
    session = Session()
    kernel = opened["kernel"]["id"]
    channels = create_connection(
        f"ws://{base}/api/kernels/{kernel}/channels?session_id={session.session}",
        header=auth,
        timeout=120,
    )
    try:
        code = "\n\n".join([
            "import os, tempfile\nassert os.geteuid() != 0\ntempfile.TemporaryFile(dir='.').close()",
            cells["poisson-01"],
            cells["poisson-06"],
            cells["inline-plot-code"],
        ])
        message = session.msg("execute_request", {
            "code": code, "silent": False, "store_history": True,
            "user_expressions": {}, "allow_stdin": False, "stop_on_error": True,
        })
        channels.send(session.pack({**message, "channel": "shell"}).decode())
        got_image = got_reply = idle = False
        while not (got_image and got_reply and idle):
            event = json.loads(channels.recv())
            if event["parent_header"].get("msg_id") != message["msg_id"]:
                continue
            kind, content = event["msg_type"], event["content"]
            if kind == "error":
                raise RuntimeError(f"{content['ename']}: {content['evalue']}")
            if kind == "execute_reply":
                assert content["status"] == "ok", content["status"]
                got_reply = True
            if kind == "status":
                idle = content["execution_state"] == "idle"
            if kind in ("display_data", "execute_result"):
                got_image |= bool(content.get("data", {}).get("image/png"))
            if got_reply and idle:
                assert got_image, "No inline PNG from the authenticated notebook session"
    finally:
        channels.close()
finally:
    api(f"sessions/{opened['id']}", "DELETE")
PY
echo "Notebook execution, authentication and HTTP checks passed."
