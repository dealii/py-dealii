import ctypes
import math
import os
from pathlib import Path
import subprocess
import sys

from basix.ufl import element
import numpy as np
import pytest
import ufl

from dealii_ufl.forms import FormLoweringError, lower_form
from dealii_ufl.ir import Input, Slot
from dealii_ufl.jit import compile_kernel


@pytest.fixture
def space():
    mesh = ufl.Mesh(element("Lagrange", "quadrilateral", 1, shape=(2,)))
    return ufl.FunctionSpace(mesh, element("Lagrange", "quadrilateral", 2))


@pytest.fixture
def compile_form(tmp_path):
    def compile_pointwise(form):
        lowered = lower_form(form)
        kernel = compile_kernel(lowered.pointwise, cache_dir=tmp_path,
                                compiler=os.environ.get("CXX", "c++"))
        return lowered, kernel
    return compile_pointwise


def test_step6_value_contraction_and_action(space, compile_form):
    mesh = space.ufl_domain()
    x = ufl.SpatialCoordinate(mesh)
    test, trial = ufl.TestFunction(space), ufl.TrialFunction(space)
    increment = ufl.Coefficient(space)
    scale = ufl.conditional(ufl.lt(ufl.dot(x, x), 0.25), 20.0, 1.0)
    stiffness = scale * ufl.inner(ufl.grad(test), ufl.grad(trial)) * ufl.dx
    scalar, scalar_kernel = compile_form(scale * ufl.dx)
    matrix, matrix_kernel = compile_form(stiffness)
    action, action_kernel = compile_form(ufl.action(stiffness, increment))
    coordinates = tuple(Input("coordinate", 0, Slot("value", (i,))) for i in range(2))
    assert set(scalar.pointwise.inputs) == set(coordinates)
    assert scalar.estimated_polynomial_degree is None

    positions = [
        (0.25, 0.1), (0.25, 0.6), (0.5, 0.0),
        (math.nextafter(0.5, 0.0), 0.0), (math.nextafter(0.5, 1.0), 0.0),
    ]
    weights = [20.0, 1.0, 1.0, 20.0, 1.0]
    h, g = np.array([3.0, -2.0]), np.array([-1.0, 4.0])
    gradients = tuple(Input("coefficient", 0, Slot("gradient", axis=i)) for i in range(2))

    def pack(lowered):
        samples = []
        for position in positions:
            data = dict(zip(coordinates + gradients, (*position, *h)))
            samples.append([data[slot] for slot in lowered.pointwise.inputs])
        return samples

    scalar_samples = pack(scalar)
    assert [scalar_kernel(point)[0] for point in scalar_samples] == weights
    assert scalar_kernel.evaluate_batch(scalar_samples) == tuple((k,) for k in weights)
    matrices = np.asarray(matrix_kernel.evaluate_batch(pack(matrix))).reshape(-1, 2, 2)
    actions = action_kernel.evaluate_batch(pack(action))
    for k, point_matrix, point_action in zip(weights, matrices, actions):
        np.testing.assert_array_equal(point_matrix, k * np.eye(2))
        assert g @ point_matrix @ h == k * np.dot(g, h)
        np.testing.assert_array_equal(point_action, k * h)


def test_comparison_at_interface_and_cache_reuse(space, compile_form):
    mesh = space.ufl_domain()
    left, right, value = (ufl.Constant(mesh) for _ in range(3))
    paths = set()
    for compare, expected in ((ufl.lt, (7, 0, 0)), (ufl.le, (7, 7, 0)),
                              (ufl.gt, (0, 0, 7)), (ufl.ge, (0, 7, 7))):
        form = ufl.conditional(compare(left, right), value, 0) * ufl.dx
        lowered, kernel = compile_form(form)
        assert lowered.constants == (left, right, value)
        assert kernel.evaluate_batch([(x, 1.0, 7.0) for x in (0.0, 1.0, 2.0)]) == tuple(
            (x,) for x in expected
        )
        stamp = kernel.path.stat().st_mtime_ns
        assert kernel((0.0 if expected[0] else 2.0, 1.0, -3.0)) == (-3.0,)
        _, cached = compile_form(form)
        assert cached.path == kernel.path and cached.path.stat().st_mtime_ns == stamp
        paths.add(kernel.path)
    assert len(paths) == 4


def test_nested_lazy_branches_and_failure_atomicity(space, compile_form):
    mesh = space.ufl_domain()
    x = ufl.SpatialCoordinate(mesh)
    test = ufl.TestFunction(space)
    positive = ufl.gt(x[0], 0)
    value = ufl.conditional(positive, ufl.ln(x[0]), 2)
    nested = ufl.conditional(ufl.lt(x[1], 0), 1 / x[1], ufl.ln(-x[0]))
    gradient = ufl.conditional(positive, 1 / x[1], nested)
    form, kernel = compile_form((value * test + gradient * test.dx(0)) * ufl.dx)

    def pack(x, y):
        point = (x, y)
        return [point[slot.slot.component[0]] for slot in form.pointwise.inputs]

    assert kernel(pack(math.e, 2)) == pytest.approx((1, 0.5, 0))
    assert kernel(pack(-math.e, 0)) == pytest.approx((2, 1, 0))
    assert kernel(pack(-1, -2)) == pytest.approx((2, -0.5, 0))
    points = [pack(-math.e, 0), pack(1, 0), pack(math.e, 2)]
    assert kernel.evaluate_batch(points, active=[True, False, True]) == (
        pytest.approx((2, 1, 0)), (0, 0, 0), pytest.approx((1, 0.5, 0))
    )
    with pytest.raises(FloatingPointError, match="lane 1"):
        kernel.evaluate_batch(points)
    with pytest.raises(FloatingPointError, match="invalid domain"):
        kernel(points[1])
    with pytest.raises(ValueError, match="Expected 2 inputs"):
        kernel([1])
    with pytest.raises(ValueError, match="mask or row width"):
        kernel.evaluate_batch([[1]])
    with pytest.raises(ValueError, match="mask or row width"):
        kernel.evaluate_batch(points, active=[True])
    out = (ctypes.c_double * 3)(123, 456, 789)
    assert kernel._point((ctypes.c_double * 2)(*points[1]), out) == 1
    assert tuple(out) == (123, 456, 789)


def test_branch_argument_slots(space, compile_form):
    x = ufl.SpatialCoordinate(space.ufl_domain())
    v = ufl.TestFunction(space)
    condition = ufl.lt(x[0], 0.5)
    _, different_slots = compile_form(ufl.conditional(condition, v.dx(0), v.dx(1)) * ufl.dx)
    assert different_slots([0.25]) == (1, 0)
    assert different_slots([0.5]) == (0, 1)
    _, zero_branch = compile_form(ufl.conditional(condition, v, 0) * ufl.dx)
    assert zero_branch([0.25]) == (1,)
    assert zero_branch([0.5]) == (0,)


def test_reject_unsupported_predicate_and_nonlinear_arguments(space):
    x = ufl.SpatialCoordinate(space.ufl_domain())
    v = ufl.TestFunction(space)
    with pytest.raises(FormLoweringError, match="Unsupported UFL conditional predicate EQ"):
        lower_form(ufl.conditional(ufl.eq(x[0], 0), v, 0) * ufl.dx)
    with pytest.raises(FormLoweringError, match="[Cc]ondition|nonlinear"):
        lower_form(ufl.conditional(ufl.lt(v, 0), x[0], 0) * ufl.dx)
    with pytest.raises(FormLoweringError, match="linear|arity|overlapping"):
        lower_form(ufl.conditional(ufl.lt(x[0], 0), v * v, 0) * ufl.dx)


def test_standalone_conditional_header(tmp_path):
    source = Path(__file__).with_name("native")
    subprocess.run([sys.executable, source / "generate.py", tmp_path / "kernel.hpp"], check=True)
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2",
                    "-I", str(tmp_path), source / "conditional_consumer.cc",
                    "-o", tmp_path / "consumer"], check=True)
    subprocess.run([tmp_path / "consumer"], check=True)
