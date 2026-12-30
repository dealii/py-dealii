#!/usr/bin/env bash
set -euo pipefail

reference=${1:?Pass the digest-pinned dependency image}
arch=${2:?Pass the native architecture}
if [[ ! "$reference" =~ ^ghcr\.io/dealii/py-dealii-dependencies:[A-Za-z0-9_.-]+@sha256:[0-9a-f]{64}$ ]]; then
    echo "Expected a digest-pinned py-dealii-dependencies image on GHCR" >&2
    exit 1
fi
if [[ "$arch" != amd64 && "$arch" != arm64 ]]; then
    echo "Unsupported dependency image architecture: $arch" >&2
    exit 1
fi

export DOCKER_CONFIG
DOCKER_CONFIG=$(mktemp -d)
trap 'rm -rf "$DOCKER_CONFIG"' EXIT
printf '%s\n' "${GHCR_TOKEN:?Set the GitHub Actions token}" |
    docker login ghcr.io -u "${GITHUB_ACTOR:?Set the GitHub Actions actor}" --password-stdin
actual=$(docker buildx imagetools inspect --format '{{json .Manifest}}' "$reference" | jq -er .digest)
test "$actual" = "${reference##*@}"
time docker pull --platform "linux/$arch" "$reference"
test "$(docker image inspect "$reference" --format '{{.Os}}/{{.Architecture}}')" = "linux/$arch"
printf 'Authenticated pull verified for linux/%s from %s.\n' "$arch" "$reference" |
    tee -a "${GITHUB_STEP_SUMMARY:?Set the GitHub Actions summary path}"
