#!/usr/bin/env bash
set -euo pipefail

image=${1:?Pass the locally built dependency image}
version=${2:?Pass the expected deal.II version}
arch=${3:?Pass the expected image architecture}
jobs=${BUILD_JOBS:-2}
[[ "$jobs" =~ ^[1-6]$ ]]
test "$(docker image inspect "$image" --format '{{.Architecture}}')" = "$arch"
case "$arch:$(uname -m)" in
    amd64:x86_64|arm64:aarch64) ;;
    *) echo "A native $arch host is required" >&2; exit 1 ;;
esac

cache=()
if [[ -n "${DEPENDENCY_CCACHE_DIR:-}" ]]; then
    cache+=(--mount "type=bind,src=$DEPENDENCY_CCACHE_DIR,dst=/shared-ccache"
            --group-add "$(stat -c %g "$DEPENDENCY_CCACHE_DIR")"
            -e CCACHE_DIR=/shared-ccache -e CCACHE_UMASK=002)
fi

# Archive the tested commit, excluding ignored host builds, wheels and JIT
# outputs. The bind mount supplies the validation script, never the project.
git archive HEAD compiler runtime tests/integration/test_solve.py tests/jit/test_ufl_kernel.py |
    docker run --rm -i --network none --cpus "$jobs" "${cache[@]}" \
        -e "CMAKE_BUILD_PARALLEL_LEVEL=$jobs" -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
        --mount "type=bind,src=$(realpath .github/dependencies),dst=/validation,readonly" \
        "$image" bash /validation/smoke-container.sh "$version"
