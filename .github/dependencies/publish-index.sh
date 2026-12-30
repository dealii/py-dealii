#!/usr/bin/env bash
set -euo pipefail

image=${IMAGE:?Set IMAGE to the dependency package}
tag=${IMAGE_TAG:?Set IMAGE_TAG to the validated output tag}
staging=${STAGING_TAG:?Set STAGING_TAG to the workflow staging tag}

declare -A digests
for arch in amd64 arm64; do
    digest=$(docker buildx imagetools inspect --format '{{json .Manifest}}' \
        "$image:$staging-$arch" | jq -er .digest)
    [[ "$digest" =~ ^sha256:[0-9a-f]{64}$ ]]
    layers=$(docker buildx imagetools inspect --raw "$image@$digest" | jq -er '[.layers[].size] | add')
    printf 'linux/%s %s (%s compressed layer bytes)\n' "$arch" "$digest" "$layers" |
        tee -a "$GITHUB_STEP_SUMMARY"
    digests[$arch]=$digest
done

sources=("$image@${digests[amd64]}" "$image@${digests[arm64]}")
# Docker pushes can use schema 2 media types. The source and revision labels
# live in each tested image config and work with either manifest list format.
docker buildx imagetools create --dry-run "${sources[@]}" |
    jq -e --arg amd64 "${digests[amd64]}" --arg arm64 "${digests[arm64]}" '
        [.manifests[] | [.platform.os, .platform.architecture, .digest]] | sort ==
        [["linux", "amd64", $amd64], ["linux", "arm64", $arm64]]
    ' >/dev/null

docker buildx imagetools create -t "$image:$tag" "${sources[@]}"
digest=$(docker buildx imagetools inspect --format '{{json .Manifest}}' "$image:$tag" | jq -er .digest)
[[ "$digest" =~ ^sha256:[0-9a-f]{64}$ ]]
printf 'digest=%s\n' "$digest" >> "$GITHUB_OUTPUT"
printf 'Published index %s:%s@%s\n' "$image" "$tag" "$digest" | tee -a "$GITHUB_STEP_SUMMARY"
