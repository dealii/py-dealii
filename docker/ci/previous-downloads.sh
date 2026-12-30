#!/usr/bin/env bash
set -euo pipefail

arch=${1:?Pass the native image architecture}
seed=${2:?Pass a fresh seed directory}
previous=ghcr.io/dealii/py-dealii:latest
mkdir "$seed"

export DOCKER_CONFIG
DOCKER_CONFIG=$(mktemp -d)
container=
cleanup() {
    if [[ -n "$container" ]]; then
        docker rm "$container" >/dev/null
    fi
    rm -rf "$DOCKER_CONFIG"
}
trap cleanup EXIT

if printf '%s\n' "${GHCR_TOKEN:?Set the GitHub Actions token}" |
    docker login ghcr.io -u "${GITHUB_ACTOR:?Set the GitHub Actions actor}" --password-stdin &&
    docker pull --platform "linux/$arch" "$previous"; then
    container=$(docker create --platform "linux/$arch" "$previous")
    if docker cp "$container:/home/dealii/.notebook-runtime-id" "$seed/runtime-id" &&
        docker cp "$container:/home/dealii/notebooks/downloads" "$seed/downloads"; then
        echo "Prepared previously published notebook bundles for verification."
        exit 0
    fi
fi
echo "Previously published notebook bundles are unavailable. Building from the catalog."
