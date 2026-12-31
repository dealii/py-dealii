#!/usr/bin/env bash
set -euo pipefail

language=$1
workload=$2
workspace=$(mktemp -d)
cp -R /source/{compiler,runtime,tests,examples,docs,scripts,pytest.ini} "$workspace/"
cd "$workspace"

export UV_OFFLINE=1 CMAKE_BUILD_PARALLEL_LEVEL=2
export CXX=/usr/bin/c++ SKBUILD_BUILD_DIR="$workspace/build/runtime"
export CMAKE_ARGS="-DBUILD_TESTING=OFF"
if [[ "$language" == cpp ]]; then
  export CXXFLAGS="--coverage -fprofile-abs-path -fprofile-update=atomic"
  export CMAKE_ARGS="$CMAKE_ARGS -DCMAKE_CXX_FLAGS_RELEASE=-O0\ -DNDEBUG"
  export CMAKE_ARGS="$CMAKE_ARGS -DCMAKE_MODULE_LINKER_FLAGS=--coverage -DCMAKE_SHARED_LINKER_FLAGS=--coverage -DCMAKE_EXE_LINKER_FLAGS=--coverage"
fi

SECONDS=0
uv build --wheel --no-build-isolation --out-dir wheels ./compiler
uv build --wheel --no-build-isolation --out-dir wheels ./runtime
uv pip install --strict wheels/*.whl
build_seconds=$SECONDS
export PY_DEALII_REQUIRE_PYVISTA=1 PY_DEALII_REQUIRE_GMSH=1

if [[ "$workload" == full ]]; then
  selected=(tests examples/hyperelastic/test_acceptance.py)
else
  selected=(tests/assembly tests/discretization tests/output tests/forms)
  if [[ -s /coverage/selection.json ]]; then
    # Retain representative execution for both packages and the native extension.
    mapfile -t affected < <(python -c '
import json, re
from pathlib import Path
plan = json.loads(Path("/coverage/selection.json").read_text())
for item in plan["selectors"]:
    if re.fullmatch(r"tests/(?:[A-Za-z0-9_-]+/)*test_[A-Za-z0-9_-]+\.py|examples/hyperelastic/test_acceptance\.py", item):
        print(item)
')
    for test_file in "${affected[@]}"; do
      case "$test_file" in
        tests/assembly/*|tests/discretization/*|tests/output/*|tests/forms/*) ;;
        *) selected+=("$test_file") ;;
      esac
    done
  fi
fi

SECONDS=0
if [[ "$language" == python ]]; then
  uv pip install --strict /tools/coverage-*.whl
  export COVERAGE_FILE="$workspace/.coverage"
  export COVERAGE_RCFILE=/source/.github/coverage/python.ini
  python -m coverage run -m pytest -q "${selected[@]}"
  python -m coverage combine
  python -m coverage json -o "$workspace/python.json"
  input="$workspace/python.json"
  extra=()
else
  python -m pytest -q "${selected[@]}"
  find build/runtime -path '*/_native.dir/*' -name '*.gcda' -print > binding-counters.txt
  test -s binding-counters.txt
  test_seconds=$SECONDS
  SECONDS=0
  cmake -S runtime -B build/runtime -G Ninja -DBUILD_TESTING=ON \
    -DCMAKE_BUILD_TYPE=Release '-DCMAKE_CXX_FLAGS_RELEASE=-O0 -DNDEBUG' \
    "-DPython_EXECUTABLE=$VIRTUAL_ENV/bin/python" "-Dnanobind_DIR=$(python -m nanobind --cmake_dir)" \
    -DCMAKE_MODULE_LINKER_FLAGS=--coverage -DCMAKE_SHARED_LINKER_FLAGS=--coverage \
    -DCMAKE_EXE_LINKER_FLAGS=--coverage
  if [[ "$workload" == full ]]; then
    cmake --build build/runtime
    ctest_args=()
  else
    cmake --build build/runtime --target test_native_quadrature
    ctest_args=(-R '^native_quadrature$')
  fi
  build_seconds=$((build_seconds + SECONDS))
  SECONDS=0
  ctest --test-dir build/runtime --output-on-failure --no-tests=error "${ctest_args[@]}"
  SECONDS=$((SECONDS + test_seconds))
  input="$workspace/build"
  extra=(--checkout-copy "$workspace" --gcov "$("$CXX" -print-prog-name=gcov)")
fi

python scripts/code_coverage.py "$language" --manifest /coverage/manifest.json \
  --input "$input" --output /coverage/raw.json --build-seconds "$build_seconds" \
  --test-seconds "$SECONDS" "${extra[@]}"
