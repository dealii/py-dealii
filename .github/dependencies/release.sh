#!/usr/bin/env bash
# The requested output tag is independent of the upstream release.
set -euo pipefail
export LC_ALL=C

version=${DEALII_VERSION:?Set DEALII_VERSION}
tag=${IMAGE_TAG:?Set IMAGE_TAG}
case "$version" in
    9.8.0) base=dealii/dealii:v9.8.0-noble ;;
    *) echo "Unsupported deal.II release: $version" >&2; exit 1 ;;
esac
if [[ ! "$tag" =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,127}$ || "$tag" == ci-* ]]; then
    echo "Invalid output tag (ci-* is reserved): $tag" >&2
    exit 1
fi

case "${1:-}" in
    validate) ;;
    resolve)
        digest=$(docker buildx imagetools inspect --format '{{json .Manifest}}' "$base" | jq -er .digest)
        [[ "$digest" =~ ^sha256:[0-9a-f]{64}$ ]]
        reference="$base@$digest"
        if ! docker buildx imagetools inspect --raw "$reference" | jq -e '
            [.manifests[] | select(.platform.os == "linux") | .platform.architecture]
            | (map(select(. == "amd64")) | length == 1)
              and (map(select(. == "arm64")) | length == 1)
        ' >/dev/null; then
            echo "Expected exactly one linux/amd64 and one linux/arm64 manifest in $reference" >&2
            exit 1
        fi
        printf '%s\n' "$reference"
        ;;
    *) echo "Usage: bash $0 {validate|resolve}" >&2; exit 2 ;;
esac
