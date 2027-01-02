"""Check the model with the native protocol and compiled handles when available."""

import gc
from types import SimpleNamespace
import weakref

import numpy as np
import pytest
import ufl

import dealii as d
from dealii.model import (
    Constant, DoFHandler, Function, FunctionSpace, GridGenerator, Triangulation,
    VectorFunctionSpace,
)
from dealii.model import objects


class _Triangulation:
    dim = spacedim = 2

    def __init__(self):
        self.generation = 0
        self._n_active = 0

    def subdivided_hyper_rectangle(self, counts, p1, p2, colorize):
        if self._n_active:
            raise ValueError("the triangulation must be empty")
        self.generation += 1
        self._n_active = counts[0] * counts[1]
        self._boundary_ids = [0, 1, 2, 3] if colorize else [0]

    def reference_cell(self):
        if not self._n_active:
            raise ValueError("the triangulation is empty; populate it with GridGenerator first")
        return "quadrilateral"

    def get_default_mapping(self):
        self.reference_cell()
        return _MappingQ1()

    def n_active_cells(self):
        return self._n_active

    def boundary_ids(self):
        return self._boundary_ids

    def refine_global(self, repeat):
        if repeat:
            self.generation += 1
            self._n_active *= 4**repeat


class _MappingQ1:
    dim = spacedim = 2


class _FE_Q:
    n_components = 1

    def __init__(self, degree):
        self.degree = degree


class _FESystem:
    is_discontinuous = False
    is_mixed = False

    def __init__(self, element, multiplicity):
        self.degree = element.degree
        self.n_components = multiplicity


class _DoFHandler:
    def __init__(self, triangulation):
        self.triangulation = triangulation
        self.layout_generation = 0
        self.finite_element = None

    def distribute_dofs(self, element):
        self.finite_element = element
        self.layout_generation += 1

    def n_dofs(self):
        # The fixture needs only a stable nonzero count.
        return 16 * self.finite_element.n_components


@pytest.fixture(params=["protocol", "native"])
def backend(request, monkeypatch):
    if request.param == "native":
        return pytest.importorskip("dealii._native")
    native = SimpleNamespace(
        Triangulation=_Triangulation, Mapping=_MappingQ1, FE_Q=_FE_Q,
        FESystem=_FESystem, DoFHandler=_DoFHandler
    )
    monkeypatch.setattr(objects, "_native", lambda: native)
    return native


def square(counts=(1, 1)):
    tria = Triangulation()
    GridGenerator.subdivided_hyper_rectangle(tria, counts, (0., 0.), (1., 1.))
    return tria


def test_reuse_native_objects_and_call_ufl_directly(backend):
    mesh = square((2, 1))
    element = backend.FE_Q(2)
    handler = DoFHandler(mesh)
    handler.distribute_dofs(element)
    space = FunctionSpace(mesh, element, handler)
    convenient = FunctionSpace(mesh, "Lagrange", 2)
    assert space.dof_handler is handler
    assert space.finite_element is element
    assert space.ufl_element() == convenient.ufl_element()
    assert hash(space.ufl_element()) == hash(convenient.ufl_element())
    assert space.n_dofs == convenient.n_dofs
    domain = mesh.ufl_domain()
    assert ufl.domain.extract_unique_domain(ufl.SpatialCoordinate(mesh)) is domain
    assert ufl.dx(domain=mesh).ufl_domain() is domain
    assert space.ufl_domain() is convenient.ufl_domain() is domain
    assert space.triangulation is handler.triangulation is mesh
    assert not hasattr(space, "mesh")
    p, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    stiffness = ufl.inner(ufl.grad(p), ufl.grad(v)) * ufl.dx
    assert len(stiffness.arguments()) == 2


def test_field_mutation_retains_symbolic_identity(backend):
    mesh = square()
    space = FunctionSpace(mesh, "Q", 1)
    u, update = Function(space), Function(space)
    test = ufl.TestFunction(space)
    residual = ufl.inner(ufl.grad(u), ufl.grad(test)) * ufl.dx
    signature = residual.signature()
    assert residual.coefficients()[0] is u

    update.assign(np.ones(space.n_dofs))
    u.assign(update)
    revision, values = u.snapshot()
    assert revision == 1
    np.testing.assert_array_equal(values, 1)
    values.fill(-1)
    np.testing.assert_array_equal(u.snapshot()[1], 1)

    with u.edit() as draft:
        draft.fill(2)
        with pytest.raises(RuntimeError, match="being edited"):
            u.snapshot()
    assert residual.signature() == signature
    assert residual.coefficients()[0] is u
    draft.fill(-7)
    np.testing.assert_array_equal(u.snapshot()[1], 2)
    with pytest.raises(ValueError, match="different|differ"):
        u.assign(Function(FunctionSpace(mesh, "Q", 1)))
    with pytest.raises(ValueError, match="shape"):
        u.assign([3.0])
    with pytest.raises(RuntimeError, match="rollback"):
        with u.edit() as draft:
            draft.fill(-2)
            raise RuntimeError("rollback")
    assert u.snapshot()[0] == 2
    np.testing.assert_array_equal(u.snapshot()[1], 2)


def test_native_mismatch_and_stale_layout(backend):
    mesh, other_mesh = square(), square()
    element = backend.FE_Q(1)
    handler = DoFHandler(mesh)
    handler.distribute_dofs(element)
    with pytest.raises(ValueError, match="different triangulation"):
        FunctionSpace(other_mesh, element, handler)
    with pytest.raises(ValueError, match="finite element"):
        FunctionSpace(mesh, backend.FE_Q(1), handler)
    space = FunctionSpace(mesh, element, handler)
    u = Function(space)
    handler.distribute_dofs(element)
    with pytest.raises(ValueError, match="redistribution"):
        u.snapshot()
    new_space = FunctionSpace(mesh, element, handler)
    u = Function(new_space)
    with pytest.raises(ValueError, match="triangulation change"):
        with u.edit() as draft:
            draft.fill(3)
            mesh.refine_global(1)
    with pytest.raises(ValueError, match="triangulation change"):
        u.snapshot()


def test_lifetimes_and_hyperelastic_derivatives(backend):
    mesh = square()
    domain = mesh.ufl_domain()
    space = VectorFunctionSpace(mesh, "Lagrange", 2)
    u = Function(space)
    assert u.ufl_shape == (2,)
    mesh_weak = weakref.ref(mesh)
    del mesh, space
    assert mesh_weak() is u.function_space.dof_handler.triangulation
    assert mesh_weak().ufl_domain() is domain

    mu, lam = Constant(mesh_weak(), 1.7), Constant(mesh_weak(), 2.4)
    V = u.function_space
    v, p = ufl.TestFunction(V), ufl.TrialFunction(V)
    F = ufl.Identity(2) + ufl.grad(u)
    logJ = ufl.ln(ufl.det(F))
    energy = (mu / 2 * (ufl.inner(F, F) - 2) - mu * logJ + lam / 2 * logJ**2) * ufl.dx
    residual = ufl.derivative(energy, u, v)
    tangent = ufl.derivative(residual, u, p)
    action = ufl.action(tangent, Function(V))
    assert tuple(len(f.arguments()) for f in (energy, residual, tangent, action)) == (0, 1, 2, 1)
    signature = energy.signature()
    mu.assign(2.1)
    assert mu.snapshot()[0] == 1
    assert mu.value == 2.1
    assert energy.signature() == signature
    with pytest.raises(ValueError, match="shape"):
        mu.assign([3.0, 4.0])


def test_triangulation_population_and_stable_symbolic_identity(backend):
    tria = Triangulation()
    assert not hasattr(d, "Mesh") and not hasattr(d, "UnitSquareMesh")
    assert tria.n_active_cells() == 0
    for symbolic in (tria.ufl_domain, tria.get_default_mapping,
                     lambda: ufl.SpatialCoordinate(tria), lambda: ufl.dx(domain=tria),
                     lambda: FunctionSpace(tria, "Q", 1), lambda: Constant(tria, 1)):
        with pytest.raises(ValueError, match="empty.*GridGenerator"):
            symbolic()
    for repetitions in ((0, 1), (1,), (1, 2, 3), (True, 1)):
        with pytest.raises(ValueError, match="positive integer"):
            GridGenerator.subdivided_hyper_rectangle(tria, repetitions, (0., 0.), (1., 1.))
    GridGenerator.subdivided_hyper_rectangle(tria, [2, 3], (2., 4.), (5., 8.), colorize=True)
    assert tria.n_active_cells() == 6 and tria.boundary_ids() == [0, 1, 2, 3]
    domain = tria.ufl_domain()
    assert domain.ufl_cell() == ufl.quadrilateral
    assert tria.ufl_domain() is domain
    assert isinstance(tria.get_default_mapping(), backend.Mapping)
    with pytest.raises(ValueError, match="Unsupported quadrilateral"):
        FunctionSpace(tria, "P", 1)
    generation = tria.generation
    with pytest.raises(ValueError, match="must be empty"):
        GridGenerator.subdivided_hyper_rectangle(tria, [1, 1], (0., 0.), (1., 1.))
    tria.refine_global(0)
    assert tria.generation == generation
    tria.refine_global(1)
    assert tria.n_active_cells() == 24 and tria.generation > generation
    assert tria.ufl_domain() is domain
    assert square().ufl_domain() is not square().ufl_domain()


def test_public_owners_are_collected_after_domain_and_handler_release(backend):
    tria = square()
    tria_ref = weakref.ref(tria)
    domain = tria.ufl_domain()
    domain_ref = weakref.ref(domain)
    handler = DoFHandler(tria)
    del tria
    gc.collect()
    assert tria_ref() is handler.triangulation
    del handler, domain
    gc.collect()
    assert tria_ref() is domain_ref() is None


def test_public_simplex_grid_and_explicit_elements():
    pytest.importorskip("dealii._native")
    tria = d.Triangulation()
    generate = d.GridGenerator.subdivided_hyper_rectangle_with_simplices
    with pytest.raises(ValueError, match="positive integer"):
        generate(tria, [True, 1], (0., 0.), (1., 1.))
    generate(tria, [2, 1], (0., 0.), (1., 1.), colorize=True)
    assert tria.n_active_cells() == 4
    assert tria.boundary_ids() == [0, 1, 2, 3]
    assert isinstance(tria.get_default_mapping(), d.Mapping)
    handler = d.DoFHandler(tria)
    for degree, expected_dofs in ((1, 6), (2, 15)):
        element = d.FE_SimplexP(degree)
        handler.distribute_dofs(element)
        assert handler.triangulation is tria
        assert handler.finite_element is element
        assert handler.n_dofs() == expected_dofs
