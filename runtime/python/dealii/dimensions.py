"""Pair selection for the public numerical runtime."""

from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps
from importlib import import_module
from numbers import Integral

import ufl
from ufl.corealg.traversal import traverse_unique_terminals
from ufl.domain import AbstractDomain
from ufl.equation import Equation

from ._communicator import _ACTIVE_COMM, _UNSPECIFIED_COMM, _validate_communicator


_DEFAULT_PAIR = (2, 2)
_ACTIVE_PAIR = ContextVar("dealii_dimensions", default=_DEFAULT_PAIR)
_NATIVE_EXPORTS = {
    "AffineConstraints", "MergeConflictBehavior", "DiscreteTime",
    "SphericalManifold", "FE_RaviartThomas",
    "Mapping", "MappingQ", "MappingQCache", "MappingQ1", "FE_Q", "FE_SimplexP", "FESystem",
    "TriangulationCell", "TriangulationFace", "DoFCell", "DoFLevelCell", "InteriorFace",
    "DynamicSparsityPattern", "SparsityPattern",
    "SparseMatrix",
    "FE_DGQ", "FE_SimplexDGP", "FE_Nothing",
}

_SHARED_EXPORTS = {
    "ParameterHandler": "parameter_handler",
    "Patterns": "parameter_handler",
    "ComponentMask": "kelly_estimator",
    "DiscreteTime": "_native",
    "IndexSet": "index_set",
    "MergeConflictBehavior": "_native",
    "ConvergenceTable": "convergence_table",
    "TableHandler": "convergence_table",
    "DynamicSparsityPattern": "_native",
    "SparsityPattern": "_native",
    "PreconditionBlockSSOR": "linear",
    "QGauss": "quadrature",
    "QGaussLobatto": "quadrature",
    "QIterated": "quadrature",
    "QMidpoint": "quadrature",
    "QSimpson": "quadrature",
    "QTrapezoid": "quadrature",
    "Quadrature": "quadrature",
    "update_values": "fe_values",
    "update_gradients": "fe_values",
    "update_quadrature_points": "fe_values",
    "update_JxW_values": "fe_values",
    "update_hessians": "fe_values",
    "update_normal_vectors": "fe_values",
    "AssembledSystem": "assembly",
    "LinearSolveError": "linear",
    "AlgebraicMatrix": "linear_protocol",
    "LinearPreconditioner": "linear_protocol",
    "LinearSolver": "linear_protocol",
    "LinearSolverResult": "linear_protocol",
    "SolveReport": "nonlinear",
    "solver_additional_data": "linear",
    "NewtonSolveError": "nonlinear",
    "InadmissibleStateError": "nonlinear",
    "newton_solve": "nonlinear",
    "BoundForm": "binding",
    "PreparedForm": "binding",
    "CoefficientSnapshot": "binding",
}

_SUBMODULE_OPERATIONS = {
    "bind_form": "binding",
    "rebind": "binding.rebind",
    "prepare_constraints": "assembly",
    "apply_constraints": "assembly",
    "update_constraints": "assembly",
    "assemble_residual": "assembly",
    "assemble_tangent": "assembly",
    "assemble_nonlinear_system": "assembly",
    "solve_nonlinear": "nonlinear.variational",
    "cell_max": "quadrature_extrema",
    "cell_min": "quadrature_extrema",
    "quadrature_max": "quadrature_extrema",
    "quadrature_min": "quadrature_extrema",
}

_LINEAR_OPERATIONS = {
    "Triangulation", "DoFHandler", "FunctionSpace", "VectorFunctionSpace", "Function",
    "Constant", "DirichletBC", "bind_form", "assemble", "assemble_system",
    "rebind",
    "prepare_constraints", "apply_constraints", "update_constraints", "solve", "BlockFunctionSpace",
}

_COMMUNICATOR_OPERATIONS = {"Triangulation", "assemble", "assemble_system"}

_PLANNED_OPERATIONS = {
    "SystemAssembler", "LocalAssembler", "CellData",
}

_NAMESPACES = {
    "FETools": {"interpolate", "interpolation_difference"},
    "DoFRenumbering": {"Cuthill_McKee", "component_wise", "block_wise", "subdomain_wise"},
    "DoFTools": {
        "count_dofs_per_fe_component",
        "count_dofs_per_fe_block",
        "extract_dofs",
        "extract_boundary_dofs",
        "make_flux_sparsity_pattern",
        "make_hanging_node_constraints",
        "locally_owned_dofs_per_subdomain",
        "make_sparsity_pattern",
        "map_dofs_to_support_points",
    },
    "VectorTools": {
        "interpolate_boundary_values", "integrate_difference", "compute_global_error",
        "point_value", "create_point_source_vector",
    },
    "MatrixTools": {"apply_boundary_values"},
    "GridGenerator": {
        "hyper_L",
        "subdivided_hyper_rectangle", "subdivided_hyper_rectangle_with_simplices",
        "hyper_ball", "hyper_cube", "hyper_shell", "hyper_sphere", "parallelogram",
        "line_segment", "create_triangulation_with_removed_cells",
    },
    "GridTools": {
        "minimal_cell_diameter", "maximal_cell_diameter", "move",
        "available_partitioners", "partition_triangulation", "partition_triangulation_zorder",
        "get_subdomain_association", "count_cells_with_subdomain_association",
    },
    "GridRefinement": {
        "refine_and_coarsen_fixed_number", "refine_and_coarsen_fixed_fraction",
    },
    "DerivativeApproximation": {"approximate_gradient"},
    "KellyErrorEstimator": {"estimate"},
}


def _dimension_pairs(operand):
    """Read pair metadata without invoking numerical work or importing native types."""
    if isinstance(operand, AbstractDomain):
        yield operand.topological_dimension, operand.geometric_dimension
    elif isinstance(operand, ufl.Form):
        for integral in operand.integrals():
            yield from _dimension_pairs(integral.ufl_domain())
            for terminal in traverse_unique_terminals(integral.integrand()):
                for domain in terminal.ufl_domains():
                    yield from _dimension_pairs(domain)
    elif isinstance(operand, Equation):
        yield from _dimension_pairs(operand.lhs)
        yield from _dimension_pairs(operand.rhs)
    elif isinstance(operand, (ufl.FunctionSpace, ufl.Coefficient, ufl.Constant)):
        for domain in operand.ufl_domains():
            yield from _dimension_pairs(domain)
    elif isinstance(operand, (list, tuple)):
        for entry in operand:
            yield from _dimension_pairs(entry)
    else:
        dim = getattr(operand, "dim", None)
        spacedim = getattr(operand, "spacedim", None)
        if isinstance(dim, Integral) and isinstance(spacedim, Integral):
            yield int(dim), int(spacedim)
            return
        # Layouts and bound forms carry their grid, and boundary conditions
        # and coefficient snapshots carry their space.
        for owner_name in ("triangulation", "space"):
            owner = getattr(operand, owner_name, None)
            if owner is not None:
                yield from _dimension_pairs(owner)
                return


def _current_dimensions():
    return _ACTIVE_PAIR.get()


def _check_dimensions(operation, *operands, expected=None):
    if expected is None:
        expected = _current_dimensions()
    for operand in operands:
        for actual in _dimension_pairs(operand):
            if actual != expected:
                raise ValueError(f"{operation} expects dimensions {expected}, got {actual}")


def _native_backend(pair):
    """Look up an installed native pair when an operation needs it."""
    try:
        native = import_module("._native", __package__)
    except ModuleNotFoundError as error:
        if error.name != f"{__package__}._native":
            raise
        return None
    return native._for_dimensions(*pair)


def _in_dimensions(operation, pair, comm=_UNSPECIFIED_COMM):
    @wraps(operation)
    def call(*args, **kwargs):
        token = _ACTIVE_PAIR.set(pair)
        comm_token = _ACTIVE_COMM.set(comm) if comm is not _UNSPECIFIED_COMM else None
        try:
            return operation(*args, **kwargs)
        finally:
            if comm_token is not None:
                _ACTIVE_COMM.reset(comm_token)
            _ACTIVE_PAIR.reset(token)

    return call


def _python_operation(name):
    submodule = _SUBMODULE_OPERATIONS.get(name)
    module = import_module(f".{submodule}", __package__) if submodule else import_module(
        __package__
    )
    return getattr(module, name, None)


def _lookup_operation(pair, name):
    """Resolve operations implemented by the context's installed runtime."""
    if pair == _DEFAULT_PAIR:
        return _python_operation(name)
    if name in _NATIVE_EXPORTS:
        return getattr(_native_backend(pair), name, None)
    if name in _LINEAR_OPERATIONS and _native_backend(pair) is not None:
        return _in_dimensions(_python_operation(name), pair)
    if name in {"assemble_residual", "assemble_tangent", "assemble_nonlinear_system",
                "solve_nonlinear"} and hasattr(_native_backend(pair), "assemble_residual"):
        return _in_dimensions(_python_operation(name), pair)
    if name in {"FEValues", "FEInterfaceValues", "SystemAssembler"} and hasattr(_native_backend(pair), f"_{name}"):
        return _in_dimensions(_python_operation(name), pair)
    if name == "QuadratureData" and hasattr(_native_backend(pair), "_quadrature_data_layout"):
        return _in_dimensions(_python_operation(name), pair)
    if name == "evaluate" and hasattr(_native_backend(pair), "_point_geometry_offsets"):
        return _in_dimensions(_python_operation(name), pair)
    if name == "interpolate" and hasattr(_native_backend(pair), "_interpolate_field"):
        return _in_dimensions(_python_operation(name), pair)
    if name in {"DataOut", "write_vtu"} and hasattr(
        _native_backend(pair), "_build_data_out_patches"
    ):
        return _in_dimensions(_python_operation(name), pair)
    return None


def _lookup_namespace_member(pair, namespace_name, operation):
    namespace = _python_operation(namespace_name)
    if pair == _DEFAULT_PAIR:
        return getattr(namespace, operation, None)
    if namespace_name == "GridGenerator":
        backend = _native_backend(pair)
        native_type = getattr(backend, "Triangulation", None)
        if hasattr(native_type, operation):
            return _in_dimensions(getattr(namespace, operation), pair)
    elif namespace_name == "GridTools":
        backend = _native_backend(pair)
        if operation in {"minimal_cell_diameter", "maximal_cell_diameter"}:
            if hasattr(getattr(backend, "Triangulation", None), f"_{operation}"):
                return _in_dimensions(getattr(namespace, operation), pair)
            return None
        native_name = "_displaced_vertices" if operation == "move" else "_partition_triangulation"
        if hasattr(backend, native_name):
            return _in_dimensions(getattr(namespace, operation), pair)
    elif namespace_name == "DoFTools" and hasattr(_native_backend(pair), f"_{operation}"):
        return _in_dimensions(getattr(namespace, operation), pair)
    elif namespace_name == "DoFRenumbering" and operation in {"component_wise", "block_wise"}:
        handler = getattr(_native_backend(pair), "DoFHandler", None)
        if hasattr(handler, f"_{operation}"):
            return _in_dimensions(getattr(namespace, operation), pair)
    elif namespace_name == "DoFRenumbering" and operation == "subdomain_wise":
        if hasattr(_native_backend(pair), "_subdomain_wise"):
            return _in_dimensions(getattr(namespace, operation), pair)
    elif namespace_name == "VectorTools":
        native_name = {
            "point_value": "_point_values",
            "create_point_source_vector": "_create_point_source_vector",
            "interpolate_boundary_values": "_interpolate_coordinate_boundary_values",
        }.get(operation)
        if native_name is not None and hasattr(_native_backend(pair), native_name):
            return _in_dimensions(getattr(namespace, operation), pair)
    elif namespace_name == "FETools" and hasattr(_native_backend(pair), "_interpolate_field"):
        return _in_dimensions(getattr(namespace, operation), pair)
    elif namespace_name == "MatrixTools" and operation == "apply_boundary_values":
        if hasattr(_native_backend(pair), "_apply_boundary_values"):
            return _in_dimensions(getattr(namespace, operation), pair)
    return None


def _unavailable(pair, operation):
    def call(*args, **kwargs):
        _check_dimensions(operation, *args, *kwargs.values(), expected=pair)
        raise NotImplementedError(f"{operation} is unavailable for dimensions {pair}")

    return call


@dataclass(frozen=True, slots=True)
class _OperationNamespace:
    pair: tuple[int, int]
    name: str

    def __dir__(self):
        return sorted(set(object.__dir__(self)) | _NAMESPACES[self.name])

    def __getattr__(self, name):
        if not name.startswith("_"):
            operation = _lookup_namespace_member(self.pair, self.name, name)
            if operation is not None:
                return operation
        if name in _NAMESPACES[self.name]:
            return _unavailable(self.pair, f"{self.name}.{name}")
        raise AttributeError(f"{self.name} has no operation {name!r}")


@dataclass(frozen=True, slots=True)
class Dimensions:
    """Select a runtime pair and an optional default MPI communicator.

    The module-level shorthand uses (2, 2) and a serial context.
    """

    dim: int
    spacedim: int | None = None
    comm: object = field(default=None, kw_only=True, hash=False)

    @property
    def SpatialFunction(self):
        """Base class for Python spatial functions in this pair."""
        from .spatial_function import _SPATIAL_FUNCTION_TYPES

        return _SPATIAL_FUNCTION_TYPES[self.dim, self.spacedim]

    def vectorized(self, callback):
        """Adapt a callback that accepts a batch of physical points."""
        from .spatial_function import _Vectorized

        return _Vectorized(callback, (self.dim, self.spacedim))

    def __post_init__(self):
        spacedim = self.dim if self.spacedim is None else self.spacedim
        for name, value in (("dim", self.dim), ("spacedim", spacedim)):
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise TypeError(f"Dimensions {name} must be an integer")
        pair = int(self.dim), int(spacedim)
        if not 1 <= pair[0] <= pair[1] <= 3:
            raise ValueError(f"Dimensions got {pair}, expected 1 <= dim <= spacedim <= 3")
        object.__setattr__(self, "dim", pair[0])
        object.__setattr__(self, "spacedim", pair[1])
        _validate_communicator(self.comm)

    def __getattr__(self, name):
        if name in _SHARED_EXPORTS:
            return getattr(import_module(f".{_SHARED_EXPORTS[name]}", __package__), name)
        pair = self.dim, self.spacedim
        if name in _NAMESPACES:
            return _OperationNamespace(pair, name)
        module_exports = import_module(__package__).__all__
        if name != "Dimensions" and (
            name in module_exports or name in _NATIVE_EXPORTS
            or name in _SUBMODULE_OPERATIONS or name in _PLANNED_OPERATIONS
        ):
            operation = _lookup_operation(pair, name)
            if operation is None:
                return _unavailable(pair, name)
            if self.comm is not None and name in _COMMUNICATOR_OPERATIONS:
                return _in_dimensions(operation, pair, self.comm)
            return operation
        raise AttributeError(f"Dimensions has no operation {name!r}")

    def __dir__(self):
        names = set(import_module(__package__).__all__) - {"Dimensions"}
        names.update(_SHARED_EXPORTS, _NATIVE_EXPORTS, _SUBMODULE_OPERATIONS,
                     _PLANNED_OPERATIONS, _NAMESPACES)
        return sorted(set(object.__dir__(self)) | names)
