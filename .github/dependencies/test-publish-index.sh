#!/usr/bin/env bash
set -euo pipefail

publish=$(dirname "$0")/publish-index.sh
mock=$(mktemp -d)
trap 'rm -rf "$mock"' EXIT
export IMAGE=ghcr.io/dealii/py-dealii-dependencies IMAGE_TAG=9.8.0-r2 STAGING_TAG=ci-test
export GITHUB_OUTPUT="$mock/output" GITHUB_STEP_SUMMARY="$mock/summary" PUSH_LOG="$mock/push"
export AMD64_DIGEST="sha256:$(printf '%064d' 1)"
export ARM64_DIGEST="sha256:$(printf '%064d' 2)"
export INDEX_DIGEST="sha256:$(printf '%064d' 3)"

cat > "$mock/docker" <<'DOCKER'
#!/usr/bin/env bash
set -eu
test "$1 $2" = "buildx imagetools"
shift 2
case "$*" in
    "inspect --format {{json .Manifest}} $IMAGE:$STAGING_TAG-amd64")
        printf '{"digest":"%s"}\n' "$AMD64_DIGEST"
        ;;
    "inspect --format {{json .Manifest}} $IMAGE:$STAGING_TAG-arm64")
        printf '{"digest":"%s"}\n' "$ARM64_DIGEST"
        ;;
    "inspect --raw $IMAGE@$AMD64_DIGEST"|"inspect --raw $IMAGE@$ARM64_DIGEST")
        printf '{"layers":[{"size":21},{"size":9}]}\n'
        ;;
    "create --dry-run $IMAGE@$AMD64_DIGEST $IMAGE@$ARM64_DIGEST")
        jq -n --arg amd64 "$AMD64_DIGEST" --arg arm64 "${PLAN_ARM64_DIGEST:-$ARM64_DIGEST}" '{
          mediaType: "application/vnd.docker.distribution.manifest.list.v2+json",
          manifests: [
            {digest: $amd64, platform: {os: "linux", architecture: "amd64"}},
            {digest: $arm64, platform: {os: "linux", architecture: "arm64"}}
          ]
        }'
        ;;
    "create -t $IMAGE:$IMAGE_TAG $IMAGE@$AMD64_DIGEST $IMAGE@$ARM64_DIGEST")
        printf '%s\n' "$IMAGE:$IMAGE_TAG" > "$PUSH_LOG"
        ;;
    "inspect --format {{json .Manifest}} $IMAGE:$IMAGE_TAG")
        printf '{"digest":"%s"}\n' "$INDEX_DIGEST"
        ;;
    *) echo "Unexpected registry operation: $*" >&2; exit 1 ;;
esac
DOCKER
chmod +x "$mock/docker"
export PATH="$mock:$PATH"

if PLAN_ARM64_DIGEST="$AMD64_DIGEST" bash "$publish"; then
    echo "Accepted an index containing an untested ARM64 digest" >&2
    exit 1
fi
test ! -e "$PUSH_LOG"
: > "$GITHUB_STEP_SUMMARY"

bash "$publish"
test "$(cat "$PUSH_LOG")" = "$IMAGE:$IMAGE_TAG"
test "$(cat "$GITHUB_OUTPUT")" = "digest=$INDEX_DIGEST"
grep -Fxq "linux/amd64 $AMD64_DIGEST (30 compressed layer bytes)" "$GITHUB_STEP_SUMMARY"
grep -Fxq "linux/arm64 $ARM64_DIGEST (30 compressed layer bytes)" "$GITHUB_STEP_SUMMARY"
grep -Fxq "Published index $IMAGE:$IMAGE_TAG@$INDEX_DIGEST" "$GITHUB_STEP_SUMMARY"
