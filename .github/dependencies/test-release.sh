#!/usr/bin/env bash
set -euo pipefail

release=$(dirname "$0")/release.sh
for tag in 9.8.0 9.8.0-r2; do
    DEALII_VERSION=9.8.0 IMAGE_TAG="$tag" bash "$release" validate
done
reject() {
    if DEALII_VERSION="$1" IMAGE_TAG="$2" bash "$release" validate; then
        echo "Unexpected acceptance of version '$1' and tag '$2'" >&2
        exit 1
    fi
}
reject 9.7.1 9.8.0
reject '9.8.0@other' 9.8.0
reject 9.8.0 'bad:tag'
reject 9.8.0 '../tag'
reject 9.8.0 'ci-123-arm64'
reject 9.8.0 "$(printf '%0129d' 0)"

# Check the failure path without a private registry or any write access.
mock=$(mktemp -d)
trap 'rm -rf "$mock"' EXIT
cat > "$mock/docker" <<'DOCKER'
#!/usr/bin/env bash
set -eu
digest=sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef
test "$1 $2 $3" = "buildx imagetools inspect"
if [[ "$4" == --format ]]; then
    test "$6" = "dealii/dealii:v9.8.0-noble"
    printf '{"digest":"%s"}\n' "$digest"
else
    test "$4" = --raw
    test "$5" = "dealii/dealii:v9.8.0-noble@$digest"
    printf '%s\n' "$MOCK_INDEX"
fi
DOCKER
chmod +x "$mock/docker"
export PATH="$mock:$PATH" DEALII_VERSION=9.8.0 IMAGE_TAG=9.8.0-r2
MOCK_INDEX='{"manifests":[{"platform":{"os":"linux","architecture":"amd64"}}]}'
export MOCK_INDEX
if bash "$release" resolve; then
    echo "Resolved an index without linux/arm64" >&2
    exit 1
fi
MOCK_INDEX='{"manifests":[{"platform":{"os":"linux","architecture":"amd64"}},{"platform":{"os":"linux","architecture":"arm64"}}]}'
test "$(bash "$release" resolve)" = "dealii/dealii:v9.8.0-noble@sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
