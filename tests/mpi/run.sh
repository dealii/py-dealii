#!/usr/bin/env bash
set -euo pipefail

command -v mpiexec >/dev/null || {
    echo 'Required MPI verification needs an mpiexec launcher' >&2
    exit 1
}
python -c 'from dealii import _native; assert _native._mpi_enabled, "the required lane needs an MPI-enabled deal.II"'
python -c 'import mpi4py; print("mpi4py", mpi4py.__version__)'
suite=$(dirname "$(realpath "$0")")
reference=${1:-}
if [[ -n "$reference" ]]; then
    [[ -x "$reference" ]] || { echo "Missing native MPI PETSc reference: $reference" >&2; exit 1; }
    python -c 'from dealii import PETScWrappers; assert PETScWrappers.is_available(), "the installed MPI+PETSc lane needs real double PETSc"'
    outputs=$(mktemp -d)
    trap 'rm -rf -- "$outputs"' EXIT
fi
for ranks in 1 2; do
    if [[ -n "$reference" ]]; then
        timeout --kill-after=5s 45s mpiexec -n "$ranks" "$reference" > "$outputs/reference-$ranks.txt"
    fi
    for import_order in dealii-first mpi4py-first; do
        printf 'MPI test: %s ranks, %s\n' "$ranks" "$import_order"
        PY_DEALII_MPI_TEST_RANKS="$ranks" timeout --kill-after=5s 45s \
            mpiexec -n "$ranks" "$(command -v python)" "$suite/communicators.py" "$import_order"
        if [[ -n "$reference" ]]; then
            printf 'PETSc test: %s ranks, %s\n' "$ranks" "$import_order"
            PY_DEALII_MPI_TEST_RANKS="$ranks" timeout --kill-after=5s 45s \
                mpiexec -n "$ranks" "$(command -v python)" "$suite/petsc_algebra.py" "$import_order" \
                "$outputs/reference-$ranks.txt"
        fi
    done
done
