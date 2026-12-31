"""Select installed API production and compare its checked-in inputs."""

from tutorial_changes import git


GENERATOR = "scripts/generate_api_reference.py"
DIMENSION_CAPABILITIES = "scripts/dimension_capabilities.json"
API_FILES = {
    GENERATOR,
    DIMENSION_CAPABILITIES,
    ".github/api_changes.py",
    ".github/pages_execution.sh",
    "docker/Dockerfile",
    "runtime/CMakeLists.txt",
    "runtime/pyproject.toml",
    "compiler/pyproject.toml",
    "site/src/content.config.ts",
    "site/scripts/api-reference.mjs",
    "site/scripts/page-render-cache.mjs",
}
API_ROOTS = ("docs/reference/", "runtime/python/", "runtime/cpp/", "compiler/src/")


def affects_api_reference(path):
    return path in API_FILES or path.startswith(API_ROOTS)


def api_snapshot(revision):
    """Record inputs, including package code that determines installed public exports."""
    result = {}
    for entry in git("ls-tree", "-r", "-z", revision, "--", *sorted(API_FILES), *API_ROOTS).split(b"\0"):
        if entry:
            info, raw_path = entry.split(b"\t", 1)
            path = raw_path.decode(errors="surrogateescape")
            if affects_api_reference(path):
                result[path] = info.decode()
    return result if GENERATOR in result else {}
