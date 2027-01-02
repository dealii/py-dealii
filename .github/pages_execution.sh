#!/usr/bin/env bash
set -euo pipefail

work=$1
execute=${2:-true}
[[ "$execute" == true || "$execute" == false ]]
revision=$(git rev-parse HEAD)
base_image=$(sed -n 's/^ARG BASE_IMAGE=//p' docker/Dockerfile)
test -n "$base_image"
runtime_id=$(git ls-tree HEAD -- compiler runtime docker/Dockerfile | sha256sum | cut -d' ' -f1)

# Use the same native dependency and wheel build as notebook CI. Only the
# checkout and isolated work directory enter the execution container.
docker tag "$base_image" pages-notebook-dependencies:ci
build_options=(--target installed)
if [[ "$execute" == true ]]; then
  bash docker/ci/stage-notebook-mpi.sh amd64 "$work/mpi-wheels"
  build_options=(--target notebook-runtime --build-context "notebook-mpi-wheels=$work/mpi-wheels")
fi
time docker build --pull=false --file docker/Dockerfile "${build_options[@]}" \
  --build-arg BASE_IMAGE=pages-notebook-dependencies:ci --tag pages-notebook-runtime:ci .
time docker run --rm --pull never --network none \
  --mount "type=bind,src=$PWD,dst=/source,readonly" \
  --mount "type=bind,src=$work,dst=/work" \
  --workdir /source pages-notebook-runtime:ci \
  python scripts/generate_api_reference.py --package runtime --revision "$revision" --output /work/api

if [[ "$execute" == false ]]; then
  exit 0
fi

time docker run --rm --pull never --network none \
  --mount "type=bind,src=$PWD,dst=/source,readonly" \
  --mount "type=bind,src=$work,dst=/work" \
  --workdir /source pages-notebook-runtime:ci \
  python scripts/notebook_reuse.py --output /work/executions --seed /work/seed/executions \
    --runtime-id "$base_image/$runtime_id"
