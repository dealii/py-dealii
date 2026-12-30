#!/usr/bin/env bash
set -euo pipefail
version=${1:?Pass the expected deal.II version}
test "$(id -u)" -ne 0
test -w "$CCACHE_DIR"
test -w "$XDG_CACHE_HOME"
test -w "$VIRTUAL_ENV"

# Check the baked environment before exposing any checkout files.
mkdir /tmp/empty
cd /tmp/empty
python - <<'PY'
from importlib.metadata import PackageNotFoundError, distribution
from importlib.util import find_spec
import sys

assert sys.version_info >= (3, 11)
for name, module in (("py-dealii", "dealii"), ("dealii-ufl", "dealii_ufl")):
    try:
        distribution(name)
    except PackageNotFoundError:
        pass
    else:
        raise AssertionError(f"Unexpected installed distribution {name}")
    assert find_spec(module) is None, module

if find_spec("PyDealII") is not None:
    import PyDealII.Release
PY
for path in source build wheels notebooks .cache/py-dealii; do
    test ! -e "/home/dealii/$path"
done
test -z "$(find /home/dealii \( -type d ! -executable -prune \) -o -name '*.whl' -print -quit)"

export CCACHE_BASEDIR=/tmp CCACHE_NOHASHDIR=true
export CXXFLAGS="-ffile-prefix-map=/tmp/source=/py-dealii/source -ffile-prefix-map=/tmp/build=/py-dealii/build"
export CMAKE_ARGS="-DBUILD_TESTING=OFF -DCMAKE_C_COMPILER=/usr/bin/cc -DCMAKE_CXX_COMPILER=/usr/bin/c++ -DCMAKE_C_COMPILER_LAUNCHER=/usr/bin/ccache -DCMAKE_CXX_COMPILER_LAUNCHER=/usr/bin/ccache"
export SKBUILD_BUILD_DIR=/tmp/build/runtime SKBUILD_BUILD_VERBOSE=true UV_OFFLINE=1
cmake -S /validation/probe -B /tmp/build/probe -G Ninja \
    "-DEXPECTED_DEAL_II_VERSION=$version"
uname -m
python --version
c++ --version
cmake --version
ninja --version
ccache --version
uv --version
dpkg-query -W ccache libosmesa6
ccache --show-config
ccache --show-stats
uv pip freeze

mkdir /tmp/source /tmp/wheels
tar -x -C /tmp/source
time uv build --wheel --no-build-isolation --out-dir /tmp/wheels /tmp/source/compiler
time uv build --wheel --no-build-isolation --out-dir /tmp/wheels /tmp/source/runtime
time uv pip install --strict /tmp/wheels/*.whl
ccache --show-stats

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
assert Path(dealii._native.__file__).is_relative_to(Path(dealii.__file__).parent)
PY
python -m pytest -q /tmp/source/tests/jit/test_ufl_kernel.py \
    /tmp/source/tests/integration/test_solve.py
python - <<'PY'
import numpy as np
import pyvista
from scipy.sparse import csr_array
from vtkmodules import vtkRenderingOpenGL2  # Register the render window backend.
from vtkmodules.vtkRenderingCore import vtkRenderWindow

pattern = csr_array(
    (np.array([True]), np.array([1]), np.array([0, 1, 1])), shape=(2, 2)
)
assert pattern.dtype == np.bool_ and pattern.has_canonical_format and pattern[0, 1]

renderer = vtkRenderWindow().GetClassName()
assert renderer == "vtkOSOpenGLRenderWindow", renderer
plotter = pyvista.Plotter(off_screen=True, window_size=(160, 120))
try:
    plotter.add_mesh(pyvista.Sphere())
    pixels = plotter.screenshot()
finally:
    plotter.close()
assert pixels.shape[:2] == (120, 160)
assert np.unique(pixels.reshape(-1, pixels.shape[-1]), axis=0).shape[0] > 16
print(f"PyVista {pyvista.__version__}, VTK {pyvista.vtk_version_info}, renderer {renderer}")
PY
