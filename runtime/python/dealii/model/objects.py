"""Python owners and UFL descriptions for native triangulations and fields."""

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from importlib import import_module
from math import prod
from numbers import Integral, Real
from threading import Lock

import numpy as np
import ufl

from .._communicator import _UNSPECIFIED_COMM, _resolve_communicator
from ..dimensions import _DEFAULT_PAIR, _check_dimensions, _current_dimensions


_DG_FAMILIES = ("DG", "DGQ", "Discontinuous Lagrange")


@dataclass(frozen=True)
class _NativeElement(ufl.AbstractFiniteElement):
    """Describe the symbolic element while deal.II owns the basis and DoF ordering."""

    degree: int
    _cell: ufl.Cell
    shape: tuple[int, ...] = ()

    @property
    def cell(self):
        return self._cell

    @property
    def embedded_subdegree(self):
        return self.degree

    @property
    def embedded_superdegree(self):
        return self.degree

    @property
    def reference_value_shape(self):
        return self.shape

    def __str__(self):
        return repr(self)

    def __ne__(self, other):
        # The dataclass equality returns NotImplemented for other element types.
        return not self == other


@dataclass(frozen=True)
class _LagrangeElement(_NativeElement):
    sobolev_space = ufl.H1
    pullback = ufl.identity_pullback

    @property
    def sub_elements(self):
        return (type(self)(self.degree, self.cell),) * prod(self.shape) if self.shape else ()


@dataclass(frozen=True)
class _DiscontinuousLagrangeElement(_LagrangeElement):
    """Describe scalar and blocked discontinuous Lagrange elements."""

    sobolev_space = ufl.L2

    def __hash__(self):
        return hash((type(self), self.degree, self.cell, self.shape))


@dataclass(frozen=True)
class _RaviartThomasElement(_NativeElement):
    sobolev_space = ufl.HDiv
    pullback = ufl.contravariant_piola

    @property
    def embedded_subdegree(self):
        return self.degree - 1

    @property
    def sub_elements(self):
        return ()

    def __hash__(self):
        return hash((type(self), self.degree, self.cell, self.shape))


def _native():
    native = import_module("dealii._native")
    pair = _current_dimensions()
    return native if pair == _DEFAULT_PAIR else native._for_dimensions(*pair)


def _native_operation(handle, name):
    operation = getattr(handle, name, None)
    if operation is None:
        pair = handle.dim, handle.spacedim
        raise NotImplementedError(f"{name} is unavailable for dimensions {pair}")
    return operation


class _Domain(ufl.Mesh):
    """The symbolic domain keeps the numeric owner alive, even for rank zero."""

    def __init__(self, triangulation, coordinate_element):
        self._triangulation = triangulation
        super().__init__(coordinate_element)


class Triangulation:
    """Own a serial native grid with an optional borrowed MPI communicator."""

    def __init__(self, *, comm=_UNSPECIFIED_COMM):
        comm = _resolve_communicator(comm)
        self._initialize_handle(_native().Triangulation(), comm)

    def _initialize_handle(self, handle, comm):
        self._comm = comm
        self._handle = handle
        self._domain = None
        self._domain_lock = Lock()

    @property
    def comm(self):
        """Borrowed communicator, or None for a serial context."""
        return self._comm

    @property
    def dim(self):
        return self._handle.dim

    @property
    def spacedim(self):
        return self._handle.spacedim

    @property
    def generation(self):
        """Revision of the grid geometry and connectivity."""
        return self._handle.generation

    def ufl_domain(self):
        """Return the symbolic domain of this populated triangulation."""
        with self._domain_lock:
            if self._domain is None:
                cell = ufl.Cell(self._handle.reference_cell())
                self._domain = _Domain(self, _LagrangeElement(1, cell, (self.spacedim,)))
            return self._domain

    def get_default_mapping(self):
        """Return the deal.II default linear mapping for the populated grid."""
        return self._handle.get_default_mapping()

    def copy_triangulation(self, source):
        """Populate this empty planar grid with an independent native copy."""
        if not isinstance(source, Triangulation):
            raise TypeError("Expected a dealii Triangulation")
        _check_dimensions("Triangulation.copy_triangulation", source,
                          expected=(self.dim, self.spacedim))
        _resolve_communicator(self._comm, owners=(source,))
        _native_operation(self._handle, "copy_triangulation")(source._handle)

    def copy(self):
        """Return a new triangulation with this grid's native geometry and hierarchy."""
        comm = _resolve_communicator(self._comm)
        handle = _native_operation(self._handle, "copy")()
        result = Triangulation.__new__(Triangulation)
        result._initialize_handle(handle, comm)
        return result

    def n_active_cells(self):
        return self._handle.n_active_cells()

    def n_levels(self):
        """Return the number of refinement levels in the mesh."""
        return self._handle.n_levels()

    def boundary_ids(self):
        return self._handle.boundary_ids()

    def mark_boundary(self, predicate, *, boundary_id):
        """Set the ID of each boundary face whose physical center matches, at every level."""
        _native_operation(self._handle, "mark_boundary")(predicate, boundary_id=boundary_id)

    def set_manifold(self, manifold_id, manifold):
        """Store a native copy for entities carrying this manifold ID."""
        _check_dimensions("Triangulation.set_manifold", manifold, expected=(self.dim, self.spacedim))
        operation = _native_operation(self._handle, "set_manifold")
        operation(self._integer_manifold_id(manifold_id), manifold)

    def set_all_manifold_ids_on_boundary(self, manifold_id):
        """Tag active boundary faces without changing their boundary IDs."""
        operation = _native_operation(self._handle, "set_all_manifold_ids_on_boundary")
        operation(self._integer_manifold_id(manifold_id))

    @staticmethod
    def _integer_manifold_id(manifold_id):
        if isinstance(manifold_id, bool) or not isinstance(manifold_id, Integral):
            raise TypeError("manifold_id must be an integer")
        return int(manifold_id)

    def active_cells(self):
        """Return a restartable traversal of active geometric cells."""
        return _native_operation(self._handle, "active_cells")()

    def active_cells_on_level(self, level):
        """Return a restartable traversal of active geometric cells at one level."""
        if isinstance(level, bool) or not isinstance(level, Integral):
            raise TypeError("level must be an integer")
        if not 0 <= level < self.n_levels():
            raise IndexError("active cell level is out of range")
        return _native_operation(self._handle, "active_cells_on_level")(int(level))

    def cell_diameters(self):
        """Return deal.II cell diameters in active-cell index order."""
        from ..cell_data import CellData

        return CellData(self, self._handle.cell_diameters())

    @property
    def hmin(self):
        """Return the smallest active cell diameter with the default mapping."""
        from ..dimensions import Dimensions

        return Dimensions(self.dim, self.spacedim).GridTools.minimal_cell_diameter(self)

    @property
    def hmax(self):
        """Return the largest active cell diameter with the default mapping."""
        from ..dimensions import Dimensions

        return Dimensions(self.dim, self.spacedim).GridTools.maximal_cell_diameter(self)

    def cells(self):
        """Return a restartable traversal including inactive parent cells."""
        return _native_operation(self._handle, "cells")()

    @property
    def geometry_generation(self):
        """Return the revision of the vertex coordinates and manifold metadata."""
        from .._mesh_motion import _motion_backend

        return _motion_backend(self)._geometry_generation(self._handle)

    def edit_vertices(self):
        """Edit a NumPy copy of the used vertices in ascending native vertex index.

        Values commit on successful exit after validating the linear cell
        Jacobians at the reference vertices and at the two-point tensor Gauss
        rule for quadrilaterals and hexahedra. Unused vertices are left alone.
        The working array does not alias the mesh after the edit. Reinitialize
        FEValues and MappingQCache and rebuild explicit DataOut patches to
        sample the new geometry. Previously returned arrays and built patches
        remain snapshots of the old geometry.
        """
        from .._mesh_motion import _edit_vertices

        return _edit_vertices(self)

    def plot(self, ax=None, *, mapping=None):
        """Draw active edges and return axes, optionally sampling a planar quadrilateral map."""
        from .._plotting import plot_triangulation

        return plot_triangulation(self, ax, mapping=mapping)

    def refine_global(self, steps):
        self._handle.refine_global(steps)

    def prepare_coarsening_and_refinement(self):
        """Adjust refinement and coarsening flags. Return whether flags changed."""
        return _native_operation(self._handle, "prepare_coarsening_and_refinement")()

    def execute_coarsening_and_refinement(self):
        """Apply the current flags, invalidating all existing DoF layouts."""
        _native_operation(self._handle, "execute_coarsening_and_refinement")()


class GridGenerator:
    """Populate an empty triangulation with a deal.II grid."""

    @staticmethod
    def subdivided_hyper_rectangle(tria, repetitions, p1, p2, *, colorize=False):
        """Generate a tensor-cell grid between opposite corners p1 and p2."""
        _check_dimensions("GridGenerator.subdivided_hyper_rectangle", tria)
        counts = GridGenerator._subdivision_counts(tria, repetitions)
        tria._handle.subdivided_hyper_rectangle(counts, p1, p2, colorize)

    @staticmethod
    def subdivided_hyper_rectangle_with_simplices(tria, repetitions, p1, p2, *, colorize=False):
        """Split each rectangle in a structured grid into two triangles."""
        _check_dimensions("GridGenerator.subdivided_hyper_rectangle_with_simplices", tria)
        counts = GridGenerator._subdivision_counts(tria, repetitions)
        tria._handle.subdivided_hyper_rectangle_with_simplices(counts, p1, p2, colorize)

    @staticmethod
    def _subdivision_counts(tria, repetitions):
        if not isinstance(tria, Triangulation):
            raise TypeError("Expected a dealii Triangulation")
        repetitions = tuple(repetitions)
        if len(repetitions) != tria.dim or any(
            isinstance(n, bool) or not isinstance(n, Integral) or n < 1 for n in repetitions
        ):
            raise ValueError(f"Expected {tria.dim} positive integer subdivision counts")
        return tuple(map(int, repetitions))

    @staticmethod
    def hyper_ball(tria, center=(0.0, 0.0), radius=1.0):
        """Generate a quadrilateral disk with a spherical boundary manifold."""
        _check_dimensions("GridGenerator.hyper_ball", tria)
        if not isinstance(tria, Triangulation):
            raise TypeError("Expected a dealii Triangulation")
        tria._handle.hyper_ball(center, radius)

    @staticmethod
    def hyper_cube(tria, left=0.0, right=1.0, *, colorize=False):
        """Generate a single tensor cell with the given bounds along each axis."""
        _check_dimensions("GridGenerator.hyper_cube", tria)
        if not isinstance(tria, Triangulation):
            raise TypeError("Expected a dealii Triangulation")
        tria._handle.hyper_cube(_real_scalar(left, "left"), _real_scalar(right, "right"),
                                colorize=colorize)

    @staticmethod
    def hyper_L(tria, left=-1.0, right=1.0, *, colorize=False):
        """Generate the three-cell planar L with the upper-right quadrant removed."""
        _check_dimensions("GridGenerator.hyper_L", tria)
        if not isinstance(tria, Triangulation):
            raise TypeError("Expected a dealii Triangulation")
        _native_operation(tria._handle, "hyper_L")(
            _real_scalar(left, "left"), _real_scalar(right, "right"), colorize=colorize,
        )

    @staticmethod
    def parallelogram(tria, origin, edge_u, edge_v):
        """Generate one surface quadrilateral from an origin and two edge vectors."""
        _check_dimensions("GridGenerator.parallelogram", tria)
        if not isinstance(tria, Triangulation):
            raise TypeError("Expected a dealii Triangulation")
        _native_operation(tria._handle, "parallelogram")(origin, edge_u, edge_v)

    @staticmethod
    def line_segment(tria, start, end):
        """Generate one embedded interval with boundary IDs 0 at start and 1 at end."""
        _check_dimensions("GridGenerator.line_segment", tria)
        if not isinstance(tria, Triangulation):
            raise TypeError("Expected a dealii Triangulation")
        _native_operation(tria._handle, "line_segment")(start, end)

    @staticmethod
    def hyper_sphere(tria, center=(0.0, 0.0, 0.0), radius=1.0):
        """Generate the closed quadrilateral surface of a sphere with spherical refinement."""
        _check_dimensions("GridGenerator.hyper_sphere", tria)
        if not isinstance(tria, Triangulation):
            raise TypeError("Expected a dealii Triangulation")
        _native_operation(tria._handle, "hyper_sphere")(center, _real_scalar(radius, "radius"))

    @staticmethod
    def create_triangulation_with_removed_cells(source, cells_to_remove, destination):
        """Fill an empty planar triangulation with the unselected active source cells."""
        _check_dimensions("GridGenerator.create_triangulation_with_removed_cells", source, destination)
        if not isinstance(source, Triangulation) or not isinstance(destination, Triangulation):
            raise TypeError("Expected dealii Triangulation objects for source and destination")
        operation = _native_operation(destination._handle, "create_triangulation_with_removed_cells")
        operation(source._handle, tuple(cells_to_remove))

    @staticmethod
    def hyper_shell(tria, center, inner_radius, outer_radius, n_cells=0, *, colorize=False):
        """Generate a quadrilateral annulus and attach its spherical manifold."""
        _check_dimensions("GridGenerator.hyper_shell", tria)
        if not isinstance(tria, Triangulation):
            raise TypeError("Expected a dealii Triangulation")
        coordinates = np.asarray(center)
        if coordinates.shape != (tria.spacedim,):
            raise ValueError(f"center must be a point of length {tria.spacedim}")
        point = tuple(_real_scalar(value, "center coordinate") for value in coordinates)
        if isinstance(n_cells, bool) or not isinstance(n_cells, Integral):
            raise TypeError("n_cells must be an integer")
        if not 0 <= n_cells <= np.iinfo(np.uintc).max:
            raise ValueError("n_cells is outside the native unsigned integer range")
        tria._handle.hyper_shell(
            point, _real_scalar(inner_radius, "inner_radius"),
            _real_scalar(outer_radius, "outer_radius"), int(n_cells), colorize=colorize,
        )


def _real_scalar(value, name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    return float(value)


class DoFHandler:
    """Own a native DoF layout on a public Triangulation."""

    def __init__(self, triangulation):
        _check_dimensions("DoFHandler", triangulation)
        if not isinstance(triangulation, Triangulation):
            raise TypeError("Expected a dealii Triangulation")
        self._triangulation = triangulation
        self._handle = _native().DoFHandler(triangulation._handle)

    @property
    def triangulation(self):
        return self._triangulation

    @property
    def finite_element(self):
        return self._handle.finite_element

    @property
    def layout_generation(self):
        return self._handle.layout_generation

    def distribute_dofs(self, element):
        _check_dimensions(
            "DoFHandler.distribute_dofs", element,
            expected=(self.triangulation.dim, self.triangulation.spacedim),
        )
        self._handle.distribute_dofs(element)

    def distribute_mg_dofs(self):
        """Distribute an independent Q1 DoF numbering on each mesh level."""
        return _native_operation(self._handle, "distribute_mg_dofs")()

    def n_dofs(self, level=None):
        """Return the active layout size or the DoF count on a mesh level."""
        if level is None:
            return self._handle.n_dofs()
        self._validate_mg_level(level)
        return self._handle.n_dofs(int(level))

    def _validate_mg_level(self, level):
        if isinstance(level, bool) or not isinstance(level, Integral):
            raise TypeError("Expected an integer multigrid level")
        _native_operation(self._handle, "_mg_generation")()
        if not 0 <= level < self.triangulation.n_levels():
            raise IndexError("Multigrid level is out of range")

    def active_cells(self):
        """Return a restartable traversal of active cells in the current layout."""
        return _native_operation(self._handle, "active_cells")()

    def cells(self, level=None):
        """Traverse all cells, or traverse one level using its local numbering."""
        cells = _native_operation(self._handle, "cells")
        if level is None:
            return cells()
        self._validate_mg_level(level)
        return cells(int(level))

    def plot(self, ax=None):
        """Label the current global DoFs on the mesh and return its Matplotlib axes."""
        from .._plotting import plot_dofs

        return plot_dofs(self, ax)


def _scalar_element(cell, family, degree):
    if family in _DG_FAMILIES:
        if isinstance(degree, bool) or not isinstance(degree, Integral) or degree < 0:
            raise ValueError("Expected a nonnegative integer discontinuous Lagrange degree")
        if cell == ufl.triangle and family != "DGQ":
            return _native().FE_SimplexDGP(int(degree))
        if cell not in (ufl.interval, ufl.quadrilateral, ufl.hexahedron):
            raise ValueError(f"{family} requires a tensor-product reference cell")
        return _native().FE_DGQ(int(degree))

    expected = "P" if cell == ufl.triangle else "Q"
    if family not in (expected, "Lagrange"):
        raise ValueError(f"Unsupported {cell} finite element family {family!r} for this reference cell")
    if isinstance(degree, bool) or not isinstance(degree, Integral) or degree < 1:
        raise ValueError("Expected a positive integer Lagrange degree")
    if cell == ufl.triangle and degree > 2:
        raise ValueError("Expected a Lagrange element of degree 1 or 2 on triangles")
    native = _native()
    constructor = native.FE_SimplexP if cell == ufl.triangle else native.FE_Q
    return constructor(int(degree))


class FunctionSpace(ufl.FunctionSpace):
    """Use a native element and distributed DoF handler directly in UFL.

    `"RT"` selects Raviart–Thomas on planar quadrilaterals and takes the
    native order, which is one less than the UFL polynomial degree.

    Supply a family string and degree for convenience, or supply an existing
    element and a DoF handler already distributed with that element.
    The scalar discontinuous family accepts `"DG"` and
    `"Discontinuous Lagrange"` on tensor-product cells and triangles.
    The explicit `"DGQ"` spelling selects tensor-product cells.
    """

    def __init__(self, triangulation, element, degree_or_handler=None):
        self._initialize(triangulation, element, degree_or_handler)

    def _initialize(self, triangulation, element, degree_or_handler, *, vector=False,
                    shape=None, ordering="block_wise"):
        _check_dimensions("FunctionSpace", triangulation, element, degree_or_handler)
        if not isinstance(triangulation, Triangulation):
            raise TypeError("Expected a dealii Triangulation")
        domain = triangulation.ufl_domain()
        cell = domain.ufl_cell()
        if isinstance(element, str):
            if element == "RT":
                if (triangulation.dim, triangulation.spacedim) != (2, 2):
                    raise NotImplementedError("RT requires dimensions (2, 2)")
                if cell != ufl.quadrilateral:
                    raise ValueError("RT requires a quadrilateral reference cell")
                element = _native().FE_RaviartThomas(degree_or_handler)
            else:
                element = _scalar_element(cell, element, degree_or_handler)
            handler = DoFHandler(triangulation)
            handler.distribute_dofs(element)
        else:
            handler = degree_or_handler

        native = _native()
        mixed = None
        if isinstance(element, native.FESystem) and element.is_mixed:
            if (triangulation.dim, triangulation.spacedim) != (2, 2):
                raise NotImplementedError("mixed spaces are available for planar quadrilaterals")
            from .mixed_spaces import _describe_mixed_element

            mixed = _describe_mixed_element(element, cell)
        if handler is None and mixed is not None:
            handler = DoFHandler(triangulation)
            handler.distribute_dofs(element)
            if ordering == "block_wise":
                handler._handle._block_wise()
        if not isinstance(handler, DoFHandler):
            raise TypeError("Expected a dealii DoFHandler")

        if handler.triangulation is not triangulation:
            raise ValueError("The DoF handler belongs to a different triangulation")
        if handler.finite_element is not element:
            raise ValueError("The DoF handler was not distributed with the supplied finite element")
        discontinuous = (
            isinstance(element, getattr(native, "FE_DGQ", ()))
            or isinstance(element, getattr(native, "FE_SimplexDGP", ()))
            or (isinstance(element, native.FESystem) and element.is_discontinuous)
        )
        if mixed is None and not discontinuous and (
            element.degree < 1 or not 1 <= element.n_components <= triangulation.spacedim
        ):
            raise ValueError(
                f"Expected a positive degree element with up to {triangulation.spacedim} components"
            )
        if cell == ufl.triangle and not discontinuous and element.degree > 2:
            raise ValueError("Expected a Lagrange element of degree 1 or 2 on triangles")
        if cell == ufl.triangle and element.n_components != 1:
            raise NotImplementedError("Triangle spaces currently support scalar elements")

        self._triangulation = triangulation
        self._finite_element = element
        self._dof_handler = handler
        self._triangulation_generation = triangulation.generation
        self._layout_generation = handler.layout_generation
        self._n_dofs = handler.n_dofs()
        if shape is None:
            shape = (element.n_components,) if vector or element.n_components > 1 else ()
        if isinstance(element, getattr(native, "FE_RaviartThomas", ())):
            symbolic_type = _RaviartThomasElement
        else:
            symbolic_type = _DiscontinuousLagrangeElement if discontinuous else _LagrangeElement
        if mixed is not None:
            self._mixed_field_indices = tuple(
                tuple(indices) for indices in handler._handle._system_field_indices()
            )
            super().__init__(domain, mixed)
        else:
            super().__init__(domain, symbolic_type(element.degree, cell, shape))

    def __mul__(self, other):
        if not isinstance(other, FunctionSpace):
            return NotImplemented
        from .mixed_spaces import MixedFunctionSpace

        return MixedFunctionSpace((self, other))

    def sub(self, index):
        """Select a checked field of a mixed parent."""
        self.validate_layout()
        from .mixed_spaces import MixedSubspace

        fields = getattr(self, "_mixed_field_indices", None)
        if fields is None:
            raise TypeError("sub requires a mixed FunctionSpace")
        if isinstance(index, bool) or not isinstance(index, Integral):
            raise TypeError("the mixed field index must be an integer")
        if not 0 <= index < len(fields):
            raise IndexError("mixed field index out of range")
        return MixedSubspace(self, int(index))

    @property
    def triangulation(self):
        return self._triangulation

    @property
    def finite_element(self):
        return self._finite_element

    @property
    def dof_handler(self):
        return self._dof_handler

    @property
    def n_dofs(self):
        self.validate_layout()
        return self._n_dofs

    def active_cells(self):
        """Return the DoF handler's active cells for this space's current layout."""
        self.validate_layout()
        return self.dof_handler.active_cells()

    def levels(self):
        """Return restartable views of each numbered multigrid level."""
        self.validate_layout()
        generation = _native_operation(self.dof_handler._handle, "_mg_generation")()
        return tuple(_FunctionSpaceLevel(self, level, generation)
                     for level in range(self.triangulation.n_levels()))

    def interior_faces(self):
        """Iterate physical interior faces and subfaces once on the current layout.

        On conforming faces the smaller active cell index is plus. At hanging
        interfaces the coarse cell is plus and has a subface number. None
        denotes a whole face. Repeating the traversal starts a fresh iterator.
        """
        self.validate_layout()
        return _native_operation(self.dof_handler._handle, "interior_faces")()

    def validate_layout(self):
        """Reject reads and writes after mesh changes or DoF layout changes."""
        if self.triangulation.generation != self._triangulation_generation:
            raise ValueError("The function space is stale after a triangulation change")
        if self.dof_handler.layout_generation != self._layout_generation:
            raise ValueError("The function space is stale after DoF redistribution or renumbering")


class _FunctionSpaceLevel:
    def __init__(self, space, level, generation):
        self._space = space
        self._level = level
        self._generation = generation

    def _validated_handler(self):
        self._space.validate_layout()
        handler = self._space.dof_handler
        if handler._handle._mg_generation() != self._generation:
            raise ValueError("The function space level is stale after multigrid redistribution")
        return handler

    @property
    def level(self):
        self._validated_handler()
        return self._level

    def n_dofs(self):
        return self._validated_handler().n_dofs(self._level)

    def cells(self):
        return self._validated_handler().cells(self._level)


def VectorFunctionSpace(triangulation, family, degree, *, components=None):
    """Construct a vector Q or DGQ space, with spacedim components by default."""
    _check_dimensions("VectorFunctionSpace", triangulation)
    if not isinstance(triangulation, Triangulation):
        raise TypeError("Expected a dealii Triangulation")
    if components is None:
        components = triangulation.spacedim
    if isinstance(components, bool) or not isinstance(components, Integral):
        raise TypeError("VectorFunctionSpace components must be an integer")
    components = int(components)
    if components < 1:
        raise ValueError("VectorFunctionSpace components must be positive")
    if components > triangulation.spacedim and family not in _DG_FAMILIES:
        pair = triangulation.dim, triangulation.spacedim
        raise NotImplementedError(
            f"VectorFunctionSpace with {components} components is unavailable for dimensions {pair}"
        )
    cell = triangulation.ufl_domain().ufl_cell()
    if cell == ufl.triangle:
        raise NotImplementedError("Triangle spaces currently support scalar elements")
    return _blocked_space(triangulation, _scalar_element(cell, family, degree), (components,))


def TensorFunctionSpace(triangulation, family, degree, *, shape=None):
    """Construct a rank-two discontinuous Lagrange space in row-major component order."""
    _check_dimensions("TensorFunctionSpace", triangulation)
    if not isinstance(triangulation, Triangulation):
        raise TypeError("Expected a dealii Triangulation")
    if family not in _DG_FAMILIES:
        raise ValueError("TensorFunctionSpace requires a discontinuous Lagrange element")
    if shape is None:
        shape = (triangulation.spacedim,) * 2
    shape = tuple(shape)
    if len(shape) != 2 or any(isinstance(n, bool) or not isinstance(n, Integral) or n < 1
                              for n in shape):
        raise ValueError("TensorFunctionSpace requires two positive integer extents")
    cell = triangulation.ufl_domain().ufl_cell()
    if cell == ufl.triangle:
        raise NotImplementedError("Triangle spaces currently support scalar elements")
    element = _scalar_element(cell, family, degree)
    return _blocked_space(triangulation, element, tuple(map(int, shape)))


def _blocked_space(triangulation, base, shape):
    element = _native().FESystem(base, prod(shape))
    handler = DoFHandler(triangulation)
    handler.distribute_dofs(element)
    space = FunctionSpace.__new__(FunctionSpace)
    space._initialize(triangulation, element, handler, shape=shape)
    return space


class Function(ufl.Coefficient):
    """A discrete field with stable symbolic identity across value updates.

    Coefficient storage is a Python-owned contiguous double array. Native
    consumers can sample a copy with `snapshot()`, together with its revision.
    """

    def __init__(self, space):
        _check_dimensions("Function", space)
        super().__init__(space)
        self._values = np.zeros(space.n_dofs)
        self._generation = 0
        self._lock = Lock()
        self._editing = False

    @property
    def function_space(self):
        return self.ufl_function_space()

    def plot(self, *, show_edges=False, cmap="viridis", clim=None, title="solution",
             window_size=(600, 440), component=None, mode=None, scale=None, mapping=None):
        """Return a Pillow image of a scalar, vector magnitude, component, warp, or glyphs.

        Use `mapping=d.MappingQ(3)` to sample both the field and the curved
        geometry. Without a mapping, the preview uses the mesh's linear geometry.
        """
        from .._plotting import plot_function

        return plot_function(self, show_edges=show_edges, cmap=cmap, clim=clim,
                             title=title, window_size=window_size,
                             component=component, mode=mode, scale=scale, mapping=mapping)

    def at(self, point, *, mapping=None, cell=None, traces=None):
        """Sample this field at physical points, optionally selecting interface traces.

        See VectorTools.point_value for trace ordering and batch shapes.
        """
        from ..dimensions import Dimensions

        tria = self.function_space.triangulation
        return Dimensions(tria.dim, tria.spacedim).VectorTools.point_value(
            self, point, mapping=mapping, cell=cell, traces=traces,
        )

    def gradient_at(self, point, *, mapping=None, cell=None, traces=None):
        """Return physical gradients with the field axes before the derivative axis."""
        return self._derivative_at(point, 1, mapping, cell, traces)

    def hessian_at(self, point, *, mapping=None, cell=None, traces=None):
        """Return physical Hessians with two trailing derivative axes."""
        return self._derivative_at(point, 2, mapping, cell, traces)

    def _derivative_at(self, point, order, mapping, cell, traces):
        from ..dimensions import _in_dimensions
        from ..point_evaluation import _evaluate_field

        tria = self.function_space.triangulation
        return _in_dimensions(_evaluate_field, (tria.dim, tria.spacedim))(
            self, point, mapping=mapping, cell=cell, traces=traces, order=order,
        )

    def snapshot(self):
        """Return the revision and an independent copy of the current values."""
        with self._lock:
            self.function_space.validate_layout()
            if self._editing:
                raise RuntimeError("The coefficient is being edited")
            return self._generation, self._values.copy()

    def _assembly_revision(self):
        """Check that the field is readable and return its revision without copying."""
        with self._lock:
            self.function_space.validate_layout()
            if self._editing:
                raise RuntimeError("The coefficient is being edited")
            return self._generation

    def _gather_dof_values(self, native_handler, indices):
        """Read only the requested DoFs under the field's edit lock."""
        with self._lock:
            space = self.function_space
            space.validate_layout()
            if space.dof_handler._handle is not native_handler:
                raise ValueError("The function and cell belong to different DoF handlers")
            if self._editing:
                raise RuntimeError("The coefficient is being edited")
            return self._values[indices]

    def interpolate(self, expression, *, mapping=None):
        """Interpolate a scalar UFL expression at this field's nodal points in place."""
        from ..interpolation import _interpolation_values

        return self.assign(_interpolation_values(self.function_space, expression, mapping))

    def assign(self, source):
        """Copy values from a field in the same space or from a real array."""
        if isinstance(source, Function):
            owner = self.function_space.triangulation
            _check_dimensions("Function.assign", source, expected=(owner.dim, owner.spacedim))
            if source.function_space is not self.function_space:
                raise ValueError("The source and destination spaces differ")
            _, source = source.snapshot()
        with self.edit() as values:
            data = _real_array(source)
            if data.shape != values.shape:
                raise ValueError(f"Expected coefficient values of shape {values.shape}")
            values[:] = data
        return self

    def swap(self, other):
        """Exchange owned values with a Function on the same live DoF layout."""
        if type(self) is not Function or type(other) is not Function:
            raise TypeError("Function.swap requires two owned serial Functions")
        first, second = (self, other) if id(self) <= id(other) else (other, self)
        with first._lock, (second._lock if second is not first else nullcontext()):
            space, other_space = self.function_space, other.function_space
            space.validate_layout()
            other_space.validate_layout()
            if (space.dof_handler is not other_space.dof_handler
                    or self.ufl_shape != other.ufl_shape):
                raise ValueError("Function.swap requires the same DoF layout and field shape")
            shape = (space.n_dofs,)
            for field in (self, other):
                if field._editing:
                    raise RuntimeError("The coefficient is being edited")
                values = field._values
                if (type(values) is not np.ndarray or values.dtype != np.float64
                        or values.shape != shape or not values.flags.owndata
                        or not values.flags.c_contiguous or not values.flags.writeable):
                    raise TypeError("Function.swap requires owned contiguous real coefficient buffers")
            if self is not other:
                self._values, other._values = other._values, self._values
                self._generation += 1
                other._generation += 1

    def edit(self):
        """Edit a temporary array and commit it on successful exit."""
        return self._edit()

    @contextmanager
    def _edit(self, finalize=None):
        with self._lock:
            self.function_space.validate_layout()
            if self._editing:
                raise RuntimeError("The coefficient is already being edited")
            values = self._values.copy()
            self._editing = True
        try:
            yield values
            with self._lock:
                self.function_space.validate_layout()
                if values.shape != self._values.shape:
                    raise ValueError(f"Expected coefficient values of shape {self._values.shape}")
                updated = _real_array(values)
                generation = self._generation + 1
                if finalize is not None and not finalize(updated):
                    return
                self._values = updated
                self._generation = generation
        finally:
            with self._lock:
                self._editing = False


def _real_array(value):
    array = np.asarray(value)
    if array.dtype.kind not in "biuf":
        raise ValueError("Expected real numerical values")
    return np.array(array, dtype=np.float64, order="C", copy=True)


class Constant(ufl.Constant):
    """A symbolic constant with assignable real values of fixed shape."""

    def __init__(self, triangulation, value):
        _check_dimensions("Constant", triangulation)
        if not isinstance(triangulation, Triangulation):
            raise TypeError("Expected a dealii Triangulation")
        self._value = _real_array(value)
        self._generation = 0
        self._lock = Lock()
        super().__init__(triangulation.ufl_domain(), shape=self._value.shape)

    @property
    def value(self):
        return self.snapshot()[1]

    def snapshot(self):
        """Return the revision and an independent copy of the current values."""
        with self._lock:
            return self._generation, self._value.copy()

    def _assembly_revision(self):
        with self._lock:
            return self._generation

    def assign(self, value):
        array = _real_array(value)
        if array.shape != self.ufl_shape:
            raise ValueError(f"Expected constant values of shape {self.ufl_shape}")
        with self._lock:
            self._value = array
            self._generation += 1
        return self
