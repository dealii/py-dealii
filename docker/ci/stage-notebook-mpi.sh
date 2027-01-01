#!/usr/bin/env bash
set -euo pipefail

architecture=${1:?Pass amd64 or arm64}
destination=${2:?Pass a wheel staging directory}
case "$architecture" in
    amd64)
        platform=manylinux1_x86_64
        sha=ed3d9b619bf197a290f7fd67eb61b1c2a5c204afd9621651a50dc0b1c1280d45
        ;;
    arm64)
        platform=manylinux2014_aarch64
        sha=0699c194db5d95fc2085711e4e0013083bd7ae9a88438e1fd64ddb67e9b0cf9e
        ;;
    *)
        printf 'Unsupported notebook architecture: %s\n' "$architecture" >&2
        exit 1
        ;;
esac
mkdir -p "$destination"
python3 -m pip download --only-binary=:all: --no-deps --require-hashes \
    --platform "$platform" --python-version 3.12 --implementation cp --abi cp312 \
    --dest "$destination" -r <(printf 'mpi4py==4.1.1 --hash=sha256:%s\n' "$sha")
