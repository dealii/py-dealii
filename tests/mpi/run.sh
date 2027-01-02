#!/usr/bin/env bash
set -euo pipefail

command -v mpiexec >/dev/null || {
    echo 'Required MPI verification needs an mpiexec launcher' >&2
    exit 1
}
python -c 'from dealii import _native; assert _native._mpi_enabled, "the required lane needs an MPI-enabled deal.II"'
python -c 'import mpi4py; print("mpi4py", mpi4py.__version__)'
suite=$(dirname "$(realpath "$0")")
printf 'MPI test: Step-32 parameters, 2 ranks\n'
timeout --kill-after=5s 45s mpiexec -n 2 "$(command -v python)" "$suite/step32_parameters.py"
for ranks in 1 2; do
    for import_order in dealii-first mpi4py-first; do
        printf 'MPI test: %s ranks, %s\n' "$ranks" "$import_order"
        PY_DEALII_MPI_TEST_RANKS="$ranks" timeout --kill-after=5s 45s \
            mpiexec -n "$ranks" "$(command -v python)" "$suite/communicators.py" "$import_order"
    done
done
