"""Use independent polynomial samples to check physical slots on triangles."""

import json

import basix.ufl
import numpy as np
import pytest
import ufl

from dealii_ufl.forms import FormLoweringError, lower_form
from dealii_ufl.ir import Slot
from dealii_ufl.jit import compile_kernel, generate_header


def space(cell, degree, shape=(), *, geometric_dimension=2):
    domain = ufl.Mesh(basix.ufl.element("Lagrange", cell, 1, shape=(geometric_dimension,)))
    return domain, ufl.FunctionSpace(domain, basix.ufl.element("Lagrange", cell, degree, shape=shape))


@pytest.mark.parametrize("degree", [1, 2])
def test_triangle_energy_load_and_tangent(degree, tmp_path):
    mesh, V = space("triangle", degree)
    state, direction = ufl.Coefficient(V), ufl.Coefficient(V)
    trial, test = ufl.TrialFunction(V), ufl.TestFunction(V)
    x, y = ufl.SpatialCoordinate(mesh)
    scale = 1 + x + 2 * y
    source = 2 * x - y
    energy = (0.5 * (state**2 + scale * ufl.inner(ufl.grad(state), ufl.grad(state)))
              - source * state) * ufl.dx
    residual = ufl.derivative(energy, state, test)
    tangent = ufl.derivative(residual, state, trial)
    coordinates = [(0.2, 0.1), (0.4, 0.4), (0.05, 0.65)]
    quadratic = float(degree == 2)

    def samples(x, y):
        return {
            state: (1 + 2 * x - y + quadratic * x * y, 2 + quadratic * y, -1 + quadratic * x),
            direction: (2 - x + 3 * y + quadratic * y * y, -1, 3 + 2 * quadratic * y),
        }

    def reference_at(x, y):
        weight = 1 + x + 2 * y
        rhs = 2 * x - y
        fields = samples(x, y)
        value, dx, dy = fields[state]
        inc, dx_inc, dy_inc = fields[direction]
        return (
            [0.5 * (value**2 + weight * (dx**2 + dy**2)) - rhs * value],
            [rhs],
            [value - rhs, weight * dx, weight * dy],
            [1, 0, 0, 0, weight, 0, 0, 0, weight],
            [inc, weight * dx_inc, weight * dy_inc],
        )

    reference = [reference_at(*point) for point in coordinates]
    forms = (energy, source * test * ufl.dx, residual, tangent, ufl.action(tangent, direction))
    for index, form in enumerate(forms):
        lowered = lower_form(form)
        kernel = compile_kernel(lowered.pointwise, cache_dir=tmp_path)
        rows = []
        for point in coordinates:
            data = samples(*point)
            row = []
            for entry in lowered.pointwise.inputs:
                slot = entry.slot
                if entry.source == "coordinate":
                    row.append(point[slot.component[0]])
                else:
                    assert entry.source == "coefficient"
                    offset = 0 if slot.quantity == "value" else 1 + slot.axis
                    row.append(data[lowered.coefficients[entry.number]][offset])
            rows.append(row)

        expected = [result[index] for result in reference]
        np.testing.assert_allclose([kernel(row) for row in rows], expected, rtol=0, atol=1e-13)
        np.testing.assert_allclose(kernel.evaluate_batch(rows), expected, rtol=0, atol=1e-13)


def test_triangle_vector_slot_order(tmp_path):
    _, V = space("triangle", 2, shape=(2,))
    state, test = ufl.Coefficient(V), ufl.TestFunction(V)
    form = (3 * state[1] * test[0] + state[0].dx(1) * test[1].dx(0)) * ufl.dx
    pointwise = lower_form(form).pointwise
    assert pointwise.test_slots == (
        Slot("value", (0,)), Slot("value", (1,)),
        Slot("gradient", (0,), 0), Slot("gradient", (0,), 1),
        Slot("gradient", (1,), 0), Slot("gradient", (1,), 1),
    )
    samples = {Slot("value", (1,)): 4, Slot("gradient", (0,), 1): 5}
    kernel = compile_kernel(pointwise, cache_dir=tmp_path)
    assert kernel([samples[entry.slot] for entry in pointwise.inputs]) == (12, 0, 0, 0, 5, 0)


@pytest.mark.parametrize("degree", [1, 2])
def test_reference_cell_separates_equivalent_kernels(degree, tmp_path):
    def laplacian(cell):
        _, V = space(cell, degree)
        return lower_form(
            ufl.inner(ufl.grad(ufl.TrialFunction(V)), ufl.grad(ufl.TestFunction(V))) * ufl.dx
        ).pointwise

    quad, triangle = (laplacian(cell) for cell in ("quadrilateral", "triangle"))
    assert generate_header(quad) == generate_header(triangle)
    assert quad != triangle
    quad_kernel = compile_kernel(quad, cache_dir=tmp_path)
    tri_kernel = compile_kernel(triangle, cache_dir=tmp_path)
    assert quad_kernel.path != tri_kernel.path
    assert compile_kernel(triangle, cache_dir=tmp_path).path == tri_kernel.path
    assert quad_kernel(()) == tri_kernel(()) == (1, 0, 0, 1)
    for kernel, cell in [(quad_kernel, "quadrilateral"), (tri_kernel, "triangle")]:
        manifest = json.loads(kernel.manifest_path.read_text())
        assert manifest["reference_cell"] == cell


def test_triangle_does_not_lower_geometric_terminals_or_embeddings():
    mesh, V = space("triangle", 1)
    with pytest.raises(FormLoweringError, match="CellVolume"):
        lower_form(ufl.CellVolume(mesh) * ufl.TestFunction(V) * ufl.dx)
    _, surface = space("triangle", 1, geometric_dimension=3)
    with pytest.raises(FormLoweringError, match="full-dimensional"):
        lower_form(ufl.TestFunction(surface) * ufl.dx)
