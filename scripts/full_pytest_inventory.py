"""Record collection separately from runtime JUnit results."""

import json
from pathlib import Path
import sys

from _pytest.junitxml import mangle_test_address
import pytest


class Inventory:
    def __init__(self, path):
        self.path = path

    def pytest_collection_finish(self, session):
        identifiers = [mangle_test_address(item.nodeid) for item in session.items]
        cases = {"::".join((".".join(parts[:-1]), parts[-1])) for parts in identifiers}
        if len(cases) != len(identifiers):
            raise ValueError("Duplicate runtime JUnit identities in the collected suite")
        self.path.write_text(json.dumps(sorted(cases)) + "\n")


if __name__ == "__main__":
    output, *targets = sys.argv[1:]
    raise SystemExit(pytest.main(["--collect-only", "-q", *targets], plugins=[Inventory(Path(output))]))
