"""Validate API metadata against independent calls to the installed wheels."""

import hashlib
import importlib
import inspect
import json
from pathlib import Path
import re
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
GENERATOR = ROOT / "scripts" / "generate_api_reference.py"
REVISION = "0123456789abcdef0123456789abcdef01234567"
spec = importlib.util.spec_from_file_location("generate_api_reference", GENERATOR)
api = importlib.util.module_from_spec(spec)
spec.loader.exec_module(api)


def inventory(artifact):
    return {entry["name"]: entry for module in artifact["modules"] for entry in module["exports"]}


def members(record):
    return {entry["name"].rsplit(".", 1)[-1]: entry for entry in record["members"]}


def assert_metadata(kind, directory):
    subprocess.run([sys.executable, GENERATOR, "--package", kind, "--revision", REVISION,
                    "--output", directory], cwd=directory.parent, check=True)
    envelope = json.loads((directory / f"{kind}.json").read_bytes())
    document = envelope["document"]
    assert hashlib.sha256(document.encode()).hexdigest() == envelope["sha256"]
    assert str(directory.parent) not in document
    assert not re.search(r"\bat 0x[0-9a-fA-F]+\b", document)
    artifact = json.loads(document)
    assert artifact["revision"] == REVISION
    assert artifact["schema"] == 1
    assert artifact["kind"] == kind
    return artifact


def test_runtime_reference(tmp_path):
    runtime = importlib.import_module("dealii")
    native = importlib.import_module("dealii._native")
    artifact = assert_metadata("runtime", tmp_path / "first")
    assert_metadata("runtime", tmp_path / "second")
    assert (tmp_path / "first/runtime.json").read_bytes() == (tmp_path / "second/runtime.json").read_bytes()
    shown = inventory(artifact)
    lazy_native = {
        name for name in dir(native)
        if not name.startswith("_") and getattr(runtime, name, None) is getattr(native, name)
    }
    assert set(shown) == {f"dealii.{name}" for name in {*runtime.__all__, *lazy_native}}
    assert all(record["doc"] or record["signatures"] or record["members"] or "value" in record
               for record in shown.values())

    grid = runtime.GridIn
    assert inspect.signature(grid).parameters["triangulation"].default is None
    assert shown["dealii.GridIn"]["signatures"][0]["text"] == "dealii.GridIn(triangulation=None)"
    assert members(shown["dealii.GridIn"])["read_ucd"]["signatures"][0]["text"] == "dealii.GridIn.read_ucd(path)"
    assert runtime.FE_Q(2).degree == 2
    fe = shown["dealii.FE_Q"]
    assert [signature["text"] for signature in fe["signatures"]] == ["dealii.FE_Q(degree: int)"]
    native_degree = inspect.getattr_static(runtime.FE_Q, "degree")
    degree = members(fe)["degree"]
    assert isinstance(native_degree, property) and native_degree.fset is None
    assert degree["kind"] == "property" and degree["type"] == "int" and not degree["writable"]
    assert len(members(shown["dealii.SparseMatrix"])["add"]["signatures"]) == 2
    assert shown["dealii.SphericalManifold"]["signatures"][0]["text"].endswith("= [0.0, 0.0])")

    dimensions = shown["dealii.Dimensions"]
    assert "spacedim" in inspect.signature(runtime.Dimensions).parameters
    assert "spacedim" in members(dimensions)
    context_exports = members(dimensions)
    expected_context_exports = {
        "BoundForm", "CoefficientSnapshot", "InadmissibleStateError", "NewtonSolveError", "PreparedForm",
        "apply_constraints", "assemble_nonlinear_system", "assemble_residual", "assemble_tangent",
        "bind_form", "newton_solve", "prepare_constraints", "solve_nonlinear", "update_constraints",
    }
    assert expected_context_exports <= context_exports.keys()
    for name in expected_context_exports:
        value = getattr(runtime.Dimensions(2), name)
        record = context_exports[name]
        assert record["kind"] == ("class" if inspect.isclass(value) else "function")
        if inspect.isfunction(value):
            assert record["signatures"][0]["text"] == f"dealii.Dimensions.{name}{inspect.signature(value)}"
    default = next(context for context in artifact["contexts"] if (context["dim"], context["spacedim"]) == (2, 2))
    embedded = next(context for context in artifact["contexts"] if (context["dim"], context["spacedim"]) == (2, 3))
    assert {"FE_Q", "GridGenerator.hyper_cube", "DoFTools.make_flux_sparsity_pattern"} <= set(
        default["available"],
    )
    assert {"FE_Q", "assemble"} <= set(embedded["available"])
    assert "SystemAssembler" not in embedded["available"]

    solve = [signature["text"] for signature in shown["dealii.solve"]["signatures"]]
    assert len(solve) == 3
    assert "SparseMatrix" in solve[0] and "np.ndarray" in solve[0] and "bcs=" not in solve[0]
    assert "AssembledSystem" in solve[1] and "initial_guess=" in solve[1]
    assert "Equation" in solve[2] and "bcs=" in solve[2] and "J=None" in solve[2]
    parameters = inspect.signature(runtime.solve).parameters
    assert "backend" not in parameters
    assert all(name in parameters for name in ("solver", "linear_solver", "nonlinear_solver"))
    assert all(" solver=Ellipsis" in overload and " linear_solver=Ellipsis" in overload
               for overload in solve)
    assert " nonlinear_solver=Ellipsis" in solve[2]
    assert all("nonlinear_solver=" not in overload for overload in solve[:2])

    subprocess.run([sys.executable, "-c",
                    "import dealii, sys; assert 'dealii._native' not in sys.modules; "
                    "assert all(hasattr(dealii, name) for name in sys.argv[1:]); "
                    "assert 'dealii._native' in sys.modules", *sorted(lazy_native)], check=True)


def test_dimension_capabilities_match_generator_invocation_and_member_scopes():
    runtime = importlib.import_module("dealii")
    artifact = api.describe_runtime(runtime)
    available = {(row["dim"], row["spacedim"]): set(row["available"]) for row in artifact["contexts"]}
    dimension_members = inventory(artifact)["dealii.Dimensions"]["members"]
    communicator_fields = [record for record in dimension_members
                           if record["name"] == "dealii.Dimensions.comm"]
    assert len(communicator_fields) == 1
    assert communicator_fields[0]["kind"] == "attribute"
    assert all("comm" not in methods for methods in available.values())
    parallel_fields = [record for record in dimension_members
                       if record["name"] == "dealii.Dimensions.parallel"]
    assert len(parallel_fields) == 1
    assert parallel_fields[0]["kind"] == "property"
    assert callable(runtime.parallel.shared.Triangulation)
    capability = artifact["capabilities"]
    pairs = ((1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (3, 3))
    assert set(available) == set(pairs)
    operations = {row["name"]: dict(zip(capability["columns"], row["status"], strict=True))
                  for row in capability["operations"]}
    assert set().union(*available.values()) <= operations.keys()
    for pair in pairs:
        context = runtime.Dimensions(*pair)
        zero = (0.,) * pair[1]
        first_axis = (1.,) + zero[1:]
        generators = {
            "line_segment": ((zero, first_axis), {(1, 2), (1, 3)}),
            "parallelogram": (((0., 0., 0.), (1., 0., 1.), (0., 1., 0.)), {(2, 3)}),
            "hyper_sphere": ((), {(2, 3)}),
        }
        for name, (args, supported) in generators.items():
            tria = context.Triangulation()
            generate = getattr(context.GridGenerator, name)
            operation = f"GridGenerator.{name}"
            if pair in supported:
                generate(tria, *args)
                assert tria.n_active_cells() > 0
                assert operation in available[pair]
            else:
                with pytest.raises(NotImplementedError, match=re.escape(str(pair))):
                    generate(tria, *args)
                assert operation not in available[pair]
                assert tria.n_active_cells() == 0
            for label, status in operations[operation].items():
                if label.startswith(str(pair)):
                    assert status == ("Tested" if pair in supported else "Unsupported")
        assert context.FE_Q(1).n_dofs_per_cell() == 2 ** pair[0]

    volume = "(3, 3) hexahedron"
    surface = "(2, 3) quadrilateral"
    quad, triangle = "(2, 2) quadrilateral", "(2, 2) triangle"
    assert operations["Triangulation.active_cells"][volume] == "Tested"
    assert operations["TriangulationCell.faces"][volume] == "Unsupported"
    assert operations["Triangulation · local coarsening"][triangle] == "Unsupported"
    assert operations["SystemAssembler.add"][volume] == "Tested"
    assert operations["DoFTools.make_flux_sparsity_pattern"][quad] == "Tested"
    assert operations["DoFTools.make_flux_sparsity_pattern"][surface] == "Unsupported"
    assert operations["LocalAssembler.cell"][volume] == "Unsupported"
    assert operations["LocalAssembler.face"][triangle] == "Untested"
    assert operations["solve · linear system or equation"][surface] == "Tested"
    assert operations["solve · nonlinear equation"][surface] == "Unsupported"
    assert operations["VectorFunctionSpace"][quad] == "Tested"
    assert operations["VectorFunctionSpace"][triangle] == "Unsupported"
    assert operations["DataOut.write_vtu"][surface] == "Tested"
    assert operations["DataOut · cell data"][surface] == "Unsupported"


def test_runtime_reference_discovers_new_documented_method(monkeypatch):
    runtime = importlib.import_module("dealii")

    def read_tagged(self, path, *, scale=1.0):
        """Read a mesh and scale the vertices."""

    monkeypatch.setattr(runtime.GridIn, "read_tagged", read_tagged, raising=False)
    records = inventory(api.describe_runtime(runtime))
    method = members(records["dealii.GridIn"])["read_tagged"]
    assert method["doc"] == "Read a mesh and scale the vertices."
    assert method["signatures"][0]["text"] == "dealii.GridIn.read_tagged(path, *, scale=1.0)"
    assert "_read_vtk_path" not in members(records["dealii.GridIn"])


def test_runtime_reference_dimension_example():
    text = (ROOT / "docs/reference/api/dimensions.md").read_text(encoding="utf-8")
    (example,) = re.findall(r"```python\n(.*?)\n```", text, flags=re.DOTALL)
    exec(compile(example, "dimension reference example", "exec"), {})


def test_compiler_reference(tmp_path):
    artifact = assert_metadata("compiler", tmp_path / "first")
    assert_metadata("compiler", tmp_path / "second")
    assert (tmp_path / "first/compiler.json").read_bytes() == (tmp_path / "second/compiler.json").read_bytes()
    records = inventory(artifact)
    expected = {}
    for module_name in ("dealii_ufl.forms", "dealii_ufl.jit"):
        module = importlib.import_module(module_name)
        expected.update({f"{module_name}.{name}": getattr(module, name) for name in module.__all__})
    assert records.keys() == expected.keys()
    for name, value in expected.items():
        if inspect.isfunction(value):
            record = records[name]
            assert record["doc"]
            assert record["signatures"] == [{"text": name + str(inspect.signature(value)), "doc": ""}]
    assert '-> str' in records['dealii_ufl.jit.generate_header']['signatures'][0]['text']
    subprocess.run([sys.executable, "-c", "import dealii_ufl.forms, dealii_ufl.jit, sys; "
                    "assert 'dealii' not in sys.modules and 'dealii._native' not in sys.modules"], check=True)


def test_compiler_rejects_non_reproducible_default():
    def function(value=object()):
        """Fixture with a machine-specific default representation."""

    with pytest.raises(ValueError, match="No stable reference representation"):
        api.entry("example.function", function)
