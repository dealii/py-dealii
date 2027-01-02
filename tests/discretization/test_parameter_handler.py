"""Check the typed facade against pinned, native deal.II .prm input."""

from pathlib import Path

import pytest

import dealii as d

REFERENCE = Path(__file__).resolve().parents[1] / "reference"


def step28():
    prm = d.ParameterHandler()
    prm.declare("Finite element degree", 1, d.Patterns.Integer(1, 8), "Polynomial degree")
    prm.declare("Number of energy groups", 1, d.Patterns.Integer(1, 8))
    prm.declare("Power iteration tolerance", 1e-8, d.Patterns.Double(0.0, 1.0))
    prm.declare("Refinement cycles", 1, d.Patterns.Integer(0, 12))
    return prm


def test_step28_native_file_and_override(tmp_path):
    prm = step28()
    path = REFERENCE / "step28" / "project.prm"
    prm.parse(path)
    expected = {
        "Finite element degree": 2, "Number of energy groups": 2,
        "Power iteration tolerance": 1e-12, "Refinement cycles": 5,
    }
    assert prm.to_dict() == expected
    assert type(prm.get("Finite element degree")) is int
    assert type(prm.get("Power iteration tolerance")) is float
    prm.parse(path, overrides={"Refinement cycles": 6})
    assert prm.get("Refinement cycles") == 6
    assert "Polynomial degree" in prm.format()
    written = tmp_path / "roundtrip.prm"
    prm.write(written)
    fresh = step28()
    fresh.parse(written)
    assert fresh.to_dict() == {**expected, "Refinement cycles": 6}
    prm.parse(path)
    assert prm.to_dict() == expected


def test_step29_subsections_and_native_patterns():
    context = d.Dimensions(3)
    assert context.ParameterHandler is d.ParameterHandler
    assert context.Patterns is d.Patterns
    prm = context.ParameterHandler()
    with prm.subsection("Mesh & geometry parameters"):
        prm.declare("Focal distance", 0.1, d.Patterns.Double(0, 1))
        prm.declare("Number of refinements", 0, d.Patterns.Integer(0, 8))
        with pytest.raises(RuntimeError, match="leave both subcontexts"):
            with prm.subsection("nested"):
                raise RuntimeError("leave both subcontexts")
        assert prm.get("Focal distance") == 0.1
    with prm.subsection("Physical constants"):
        prm.declare("c", 1.0, d.Patterns.Double(0, 1e10))
        prm.declare("omega", 1.0, d.Patterns.Double(0, 1e10))
    with prm.subsection("Output parameters"):
        prm.declare("Output filename", "default")
        prm.declare("Output format", "vtk", d.Patterns.Selection(("vtk", "vtu")))
        prm.declare("Enabled", True, d.Patterns.Bool())
    prm.parse(REFERENCE / "step29" / "step-29.prm", overrides={
        "Output parameters": {"Enabled": False},
    })
    assert prm.to_dict() == {
        "Mesh & geometry parameters": {"Focal distance": 0.3, "Number of refinements": 5},
        "Physical constants": {"c": 1.5e5, "omega": 3.0e7},
        "Output parameters": {"Output filename": "solution", "Output format": "vtu", "Enabled": False},
    }


def test_invalid_updates_rollback_all_entries(tmp_path):
    prm = step28()
    expected = prm.to_dict()
    with pytest.raises(ValueError):
        prm.parse_text("set Finite element degree = 2\nset Number of energy groups = 100\n")
    with pytest.raises(ValueError):
        prm.parse_text("set Finite element degree = 2\nset Unknown key = 1\n")
    with pytest.raises(ValueError):
        prm.parse_text("set Finite element degree = 2\nnot a prm command\n")
    with pytest.raises(ValueError):
        prm.parse(REFERENCE / "step28" / "project.prm", overrides={"Refinement cycles": -1})
    with pytest.raises(KeyError):
        prm.update({"Refinement cycles": 4, "Unknown key": 1})
    with pytest.raises(FileNotFoundError):
        prm.parse(tmp_path / "missing.prm")
    with pytest.raises(TypeError):
        prm.set("Number of energy groups", True)
    with pytest.raises(ValueError, match="already exists"):
        prm.declare("Number of energy groups", 1, d.Patterns.Integer())
    assert prm.to_dict() == expected
