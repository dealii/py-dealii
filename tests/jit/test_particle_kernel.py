"""Compile synthetic particle kernels without a deal.II runtime."""

import json

import basix.ufl
import ufl

from dealii_ufl.forms import ParticleMeasure, ParticleSamples, lower_form
from dealii_ufl.jit import compile_kernel


def test_particle_point_sum_and_cache(tmp_path):
    cell = "quadrilateral"
    mesh = ufl.Mesh(basix.ufl.element("Lagrange", cell, 1, shape=(2,)))
    scalar = ufl.FunctionSpace(mesh, basix.ufl.element("Lagrange", cell, 1))
    vector = ufl.FunctionSpace(mesh, basix.ufl.element("Lagrange", cell, 1, shape=(2,)))
    schema = {"charge": (), "force": (2,), "tensor": (3, 2)}

    def make_kernel(integrand, source=None):
        source = ParticleSamples(mesh, schema) if source is None else source
        (group,) = lower_form((integrand(source)) * ParticleMeasure(source)).groups
        return group.pointwise, compile_kernel(group.pointwise, cache_dir=tmp_path)

    def inputs(pointwise, values):
        return [
            values[pointwise.particle_properties[entry.number].name][entry.slot.component]
            if entry.source == "particle_property" else values[entry.source][entry.slot.component]
            for entry in pointwise.inputs
        ]

    functional, kernel = make_kernel(
        lambda source: source.coefficient("tensor")[2, 1]
        + source.coefficient("charge") * ufl.SpatialCoordinate(mesh)[1]
    )
    cells = (
        ({"charge": {(): 2.}, "tensor": {(2, 1): 3.}, "coordinate": {(1,): .5}},),
        (),
        ({"charge": {(): 4.}, "tensor": {(2, 1): -1.}, "coordinate": {(1,): 2.}},),
    )
    results = [kernel.evaluate_batch([inputs(functional, row) for row in cell]) for cell in cells]
    assert results == [((4.,),), (), ((7.,),)]
    assert sum(value for cell in results for (value,) in cell) == 11.

    field = ufl.Coefficient(scalar)
    load, load_kernel = make_kernel(
        lambda source: source.coefficient("charge") * field * ufl.TestFunction(scalar)
    )
    assert load_kernel(inputs(load, {"charge": {(): 3.}, "coefficient": {(): -2.}})) == (-6.,)

    def force(source):
        return ufl.inner(source.coefficient("force"), ufl.TestFunction(vector))

    pointwise, force_kernel = make_kernel(force)
    assert force_kernel(inputs(pointwise, {"force": {(0,): 2., (1,): -3.}})) == (2., -3.)
    assert make_kernel(force)[1].path == force_kernel.path
    manifest = json.loads(force_kernel.path.with_name("manifest.json").read_text())
    assert manifest["version"] == 8
    assert manifest["integral"] == "particle"
    assert manifest["particle_properties"] == [{"name": "force", "shape": [2]}]
    other = ParticleSamples(mesh, {"other_name": (2,)})
    assert make_kernel(
        lambda source: ufl.inner(source.coefficient("other_name"), ufl.TestFunction(vector)),
        other,
    )[1].path != force_kernel.path
