# Independent C++ reference for Step 7

The fixture records the full deal.II 9.8.0 Step-7 example at commit
`02c5025ef5e042381dbd5772a73691520a4b1aea`. The patch adds an
unrounded trace of cell counts, DoFs, error norms and active cell IDs.
The original solver and mesh refinement run as written. The example
writes its usual VTK and table files, so run it in a build directory.

From py-dealii, with `DEAL_II_SOURCE` pointing to a clone of deal.II and
`DEAL_II_DIR` to the chosen CMake package directory, reproduce the trace
with the commands below.

```sh
work="$PWD/build/step7-reference"
mkdir -p "$work/source" "$work/run"
git -C "$DEAL_II_SOURCE" show 02c5025ef5e042381dbd5772a73691520a4b1aea:examples/step-7/step-7.cc > "$work/step-7.original.cc"
cp "$work/step-7.original.cc" "$work/source/step-7.cc"
cp tests/reference/step7/CMakeLists.txt "$work/source/"
patch -d "$work/source" -p0 < tests/reference/step7/cpp-trace.patch
cmake -S "$work/source" -B "$work/native" -DCMAKE_BUILD_TYPE=Release \
  -Ddeal.II_DIR="$DEAL_II_DIR" -DCMAKE_CXX_COMPILER_LAUNCHER=ccache
cmake --build "$work/native" --parallel 1
(cd "$work/run" && ../native/step7_reference > cpp.log)
(cd "$work/run" && python ../../../tests/reference/step7/python_reference.py --full --json python.json)
python tests/reference/step7/compare.py --full --cpp-trace "$work/run/cpp.log" "$work/run/python.json"
```

For baseline review, use an SDK reporting 9.8.0 in the CMake configure
output. Write a new candidate and compare its four studies against the
approved fixture:

```sh
candidate_dir=$(mktemp -d)
python tests/reference/step7/compare.py --cpp-trace "$work/run/cpp.log" \
  --original-source "$work/step-7.original.cc" --deal-ii-version 9.8.0 \
  --write-reference "$candidate_dir/step7.json"
python tests/reference/step7/compare.py --cpp-trace "$work/run/cpp.log" \
  --original-source "$work/step-7.original.cc" --deal-ii-version 9.8.0 \
  --compare-approved
```

The candidate command checks the input, patch and build recipe digests.
It uses exclusive creation, so neither the approved fixture nor an
existing candidate can be overwritten. Review study and cycle diagnostics
and inspect the candidate diff before deliberately updating a baseline.
Use the normal live C++ comparison on other SDK versions and report those
results separately from baseline regeneration.

The committed fixture contains the four full sequences. Pytest uses the prefix
corresponding to the upstream three-global, six-adaptive regression.
The mesh ID hash uses sorted active CellIds, so equal counts alone cannot
pass for identical meshes.

Against both 9.8.0 and 9.9.0-pre (`5d7a2dad39c1a3b6afcf1d02d95af1e15dc9d657`),
all 28 meshes per build matched the C++ reference exactly. Across the four
studies the largest relative norm gap was `7.80e-8`, after rounding the
Python cell errors to float for the comparison. The largest same-grid
Python/UFL nodal difference was `6.34e-13`. The parity thresholds are
`2e-6` relative plus `1e-10` absolute for C++ norms and `1e-8` absolute
for same-grid Python/UFL nodal values. Adaptive ties may yield different
meshes across environments. In that case the check compares counts within
7% and errors within 18% at the same cycle, while the two Python assembly
paths always use exactly the same mesh.

| Study | Final cells | Final DoFs | L2 | H1 seminorm | Sampled Linfty |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q1 global | 16,384 | 16,641 | 7.660e-4 | 1.917e-1 | 5.554e-3 |
| Q1 adaptive | 14,203 | 14,870 | 3.140e-4 | 7.671e-2 | 7.181e-4 |
| Q2 global | 16,384 | 66,049 | 1.394e-5 | 6.915e-3 | 9.991e-5 |
| Q2 adaptive | 13,525 | 60,895 | 3.747e-6 | 2.123e-3 | 2.174e-5 |

The full uniform final log2 orders are (1.992, 0.996) and (2.989, 1.995),
in (L2, H1 seminorm) order.
