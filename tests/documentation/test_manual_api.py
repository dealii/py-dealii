"""Check the manual against the installed packages in their usual CI jobs."""

import ast
import importlib
import inspect
from pathlib import Path
import re
import subprocess
import sys

import pytest


reference = Path(__file__).resolve().parents[2] / "docs" / "reference"


def signatures(chapter, module):
    """Read the public signatures displayed in a manual chapter."""
    text = (reference / chapter).read_text(encoding="utf-8")
    pattern = rf"^{re.escape(module)}\.([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)(\([^\n]*\))?$"
    entries = re.findall(pattern, text, flags=re.MULTILINE)
    assert entries, f"No signatures for {module} in {chapter}"
    assert len(entries) == len(dict(entries)), f"Repeated signatures in {chapter}"
    return dict(entries)


def check_signature(public, shown):
    actual = inspect.signature(public)
    parameters = [
        parameter.replace(annotation=inspect.Parameter.empty)
        for parameter in actual.parameters.values()
    ]
    signature = actual.replace(parameters=parameters, return_annotation=inspect.Signature.empty)

    def structure(text):
        return ast.dump(ast.parse(f"def signature{text}: pass").body[0].args)

    assert structure(shown) == structure(signature), f"{public.__name__}{signature}"


def test_runtime_reference():
    runtime = importlib.import_module("dealii")
    shown = signatures("python.md", "d")
    assert set(runtime.__all__) <= {name.split(".")[0] for name in shown}
    for path, signature in shown.items():
        name, _, method = path.partition(".")
        if name in runtime.__all__:
            public = getattr(runtime, name)
            check_signature(getattr(public, method) if method else public, signature)


def test_native_exports_are_lazy_and_documented():
    native = pytest.importorskip("dealii._native")
    runtime = importlib.import_module("dealii")
    documented = {name.split(".")[0] for name in signatures("python.md", "d")}
    names = sorted(documented - set(runtime.__all__))
    exposed = {
        name for name in dir(native)
        if not name.startswith("_")
        and callable(getattr(native, name))
        and getattr(runtime, name, None) is getattr(native, name)
    }
    assert names, "The manual should include the lazy native constructors"
    assert set(names) == exposed - set(runtime.__all__)

    # Start at a fresh import boundary, even when earlier tests used the extension.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import dealii, sys; "
            "assert 'dealii._native' not in sys.modules; "
            "assert all(callable(getattr(dealii, name)) for name in sys.argv[1:]); "
            "assert 'dealii._native' in sys.modules",
            *names,
        ],
        check=True,
    )


@pytest.mark.parametrize("module", ["dealii_ufl.forms", "dealii_ufl.jit"])
def test_compiler_reference(module):
    api = importlib.import_module(module)
    chapter = "ufl.md"
    shown = signatures(chapter, module)
    expected = {name for name in api.__all__ if inspect.isfunction(getattr(api, name))}
    assert shown.keys() == expected
    for name, signature in shown.items():
        check_signature(getattr(api, name), signature)

    prose = (reference / chapter).read_text(encoding="utf-8")
    for name in set(api.__all__) - expected:
        assert f"`{module}.{name}`" in prose
