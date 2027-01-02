"""Serial geometric multigrid constraints, assembly and solvers."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np

from .dimensions import _check_dimensions
from .dof_tools import _boundary_ids
from .index_set import IndexSet
from .model.objects import DoFHandler, FunctionSpace, _native, _real_array


def _check_handler(dh, operation):
    if not isinstance(dh, DoFHandler):
        raise TypeError("Expected a dealii DoFHandler")
    _check_dimensions(operation, dh)


class MGConstrainedDoFs:
    """Track boundary and refinement-edge DoFs in a scalar planar MG layout."""

    def __init__(self):
        self._handle = _native()._MGConstrainedDoFs()
        self._owner = None

    def initialize(self, dh):
        """Collect refinement-edge indices after distributing multigrid DoFs."""
        _check_handler(dh, "MGConstrainedDoFs.initialize")
        self._handle.initialize(dh._handle)
        self._owner = dh

    def _snapshot_for(self, dh):
        result = MGConstrainedDoFs.__new__(MGConstrainedDoFs)
        result._handle = self._handle._snapshot(dh._handle)
        result._owner = dh
        return result

    def clear(self):
        """Discard the current handler and the boundary and interface sets."""
        self._handle.clear()
        self._owner = None

    def make_zero_boundary_constraints(self, dh, boundary_ids):
        """Mark selected boundary IDs for homogeneous multigrid corrections."""
        _check_handler(dh, "MGConstrainedDoFs.make_zero_boundary_constraints")
        self._handle.make_zero_boundary_constraints(dh._handle, set(_boundary_ids(boundary_ids)))

    def _level(self, level):
        if self._owner is None:
            raise ValueError("initialize multigrid constraints first")
        self._owner._validate_mg_level(level)
        return int(level)

    def get_refinement_edge_indices(self, level):
        """Return an immutable level-numbered snapshot of refinement-edge DoFs."""
        level = self._level(level)
        return IndexSet._from_layout(
            self._handle.get_refinement_edge_indices(level), self._owner, level=level
        )

    def get_boundary_indices(self, level):
        """Return an immutable level-numbered snapshot of the selected boundary DoFs."""
        level = self._level(level)
        return IndexSet._from_layout(
            self._handle.get_boundary_indices(level), self._owner, level=level
        )

    def is_interface_matrix_entry(self, level, i, j):
        """Check deal.II's directed edge-row to interior-column interface predicate."""
        level = self._level(level)
        if any(isinstance(n, bool) or not isinstance(n, Integral) for n in (i, j)):
            raise TypeError("Expected integer multigrid DoF indices")
        if not 0 <= i < self._owner.n_dofs(level) or not 0 <= j < self._owner.n_dofs(level):
            raise IndexError("multigrid DoF index is out of range")
        return self._handle.is_interface_matrix_entry(level, int(i), int(j))

    def level_constraints(self, level):
        """Build closed homogeneous constraints for the union of boundary and edge DoFs."""
        return self._handle.level_constraints(self._level(level))


class MGTools:
    """Fill caller-owned dynamic patterns in geometric multigrid numbering."""

    @staticmethod
    def make_sparsity_pattern(dh, pattern, level):
        """Replace the square level pattern with deal.II's cell couplings."""
        _check_handler(dh, "MGTools.make_sparsity_pattern")
        dh._validate_mg_level(level)
        _native()._make_mg_sparsity_pattern(dh._handle, None, pattern, int(level))

    @staticmethod
    def make_interface_sparsity_pattern(dh, mg_constraints, pattern, level):
        """Replace the square level pattern with deal.II's directed edge couplings."""
        _check_handler(dh, "MGTools.make_interface_sparsity_pattern")
        dh._validate_mg_level(level)
        if not isinstance(mg_constraints, MGConstrainedDoFs):
            raise TypeError("Expected a dealii MGConstrainedDoFs")
        _native()._make_mg_sparsity_pattern(
            dh._handle, mg_constraints._handle, pattern, int(level)
        )


def _integer(value, name, minimum):
    if (isinstance(value, bool) or not isinstance(value, Integral)
            or not minimum <= value < 2**31):
        raise ValueError(f"{name} must be an integer in [{minimum}, {2**31 - 1}]")
    return int(value)


def _coefficients(value):
    vector = _real_array(value)
    if vector.ndim != 1:
        raise ValueError("expected a one-dimensional coefficient vector")
    return vector.tolist()


def _level_matrices(matrices):
    if isinstance(matrices, Mapping):
        indexed = sorted((_integer(level, "level", 0), matrix)
                         for level, matrix in matrices.items())
        if not indexed:
            raise ValueError("at least one level matrix is required")
        first = indexed[0][0]
        if any(level != first + offset for offset, (level, _) in enumerate(indexed)):
            raise ValueError("level matrix indices must be contiguous")
        return first, [matrix for _, matrix in indexed]
    if isinstance(matrices, Sequence) and not isinstance(matrices, (str, bytes)):
        if len(matrices) == 0:
            raise ValueError("at least one level matrix is required")
        return 0, list(matrices)
    raise TypeError("expected a sequence or a mapping of level matrices")


class _SORDataType:
    def __get__(self, instance, owner):
        return _native()._MGSORAdditionalData

    def __set__(self, instance, value):
        raise AttributeError("The native SOR data type is read-only")


class MGCoarseGridHouseholder:
    """Snapshot the coarsest sparse matrix and factor the dense copy."""

    def __init__(self, matrix=None):
        self._handle = _native()._MGCoarseGridHouseholder()
        if matrix is not None:
            self.initialize(matrix)

    def initialize(self, matrix):
        """Replace the factorization using a snapshot of the current entries."""
        self._handle.initialize(matrix)

    def solve(self, rhs, *, level=0):
        """Return the coarse solution in an independent NumPy array."""
        return np.asarray(self._handle.solve(_integer(level, "level", 0), _coefficients(rhs)))


class MGSmootherRelaxation:
    """Apply deal.II's SOR relaxation to a contiguous range of live sparse matrices.

    Pass a sequence for levels starting at zero or a mapping keyed by level.
    Initialization retains the matrix owners and copies the native SOR settings.
    Later matrix edits are visible, and matrices with stale DoF layouts are
    rejected. Reinitialize to change the levels or SOR parameters.
    """

    AdditionalData: type = _SORDataType()

    def __init__(self, matrices=None, *, smoother="sor", steps=1, symmetric=False,
                 transpose=False, additional_data=None):
        if not isinstance(smoother, str) or smoother != "sor":
            raise ValueError('smoother must be "sor"')
        if not isinstance(symmetric, bool) or not isinstance(transpose, bool):
            raise TypeError("symmetric and transpose must be Boolean")
        self._handle = _native()._MGSmootherRelaxation(
            _integer(steps, "steps", 1), symmetric, transpose,
        )
        if matrices is not None:
            self.initialize(matrices, additional_data=additional_data)
        elif additional_data is not None:
            raise ValueError("additional_data requires level matrices")

    def initialize(self, matrices, *, additional_data=None):
        """Set the level range and snapshot the optional native SOR parameters."""
        first, owners = _level_matrices(matrices)
        if additional_data is None:
            additional_data = self.AdditionalData()
        if not isinstance(additional_data, self.AdditionalData):
            raise TypeError("additional_data must be MGSmootherRelaxation.AdditionalData")
        self._handle.initialize(first, owners, additional_data)

    @property
    def min_level(self):
        """Return the lowest initialized level."""
        return self._handle.min_level

    @property
    def max_level(self):
        """Return the highest initialized level."""
        return self._handle.max_level

    @property
    def steps(self):
        """Number of relaxation steps per application."""
        return self._handle.steps

    @steps.setter
    def steps(self, value):
        self._handle.steps = _integer(value, "steps", 1)

    @property
    def symmetric(self):
        """Whether to use deal.II's alternating transpose schedule."""
        return self._handle.symmetric

    @symmetric.setter
    def symmetric(self, value):
        if not isinstance(value, bool):
            raise TypeError("symmetric must be Boolean")
        self._handle.symmetric = value

    @property
    def transpose(self):
        """Whether to start with a transpose sweep when the schedule permits."""
        return self._handle.transpose

    @transpose.setter
    def transpose(self, value):
        if not isinstance(value, bool):
            raise TypeError("transpose must be Boolean")
        self._handle.transpose = value

    @property
    def additional_data(self):
        """Return a fresh copy of the effective native SOR settings."""
        return self._handle.additional_data

    def apply(self, level, rhs):
        """Start from zero and return the smoothed coefficients."""
        return np.asarray(self._handle.apply(_integer(level, "level", 0), _coefficients(rhs)))

    def smooth(self, level, solution, rhs):
        """Smooth a copy of the supplied iterate and return the new coefficients."""
        return np.asarray(self._handle.smooth(
            _integer(level, "level", 0), _coefficients(solution), _coefficients(rhs),
        ))


class _LevelObjects(Sequence):
    def __init__(self, views, values):
        self._views = views
        self._values = tuple(values)

    def __len__(self):
        self._views[0]._validated_handler()
        return len(self._values)

    def __getitem__(self, level):
        size = len(self)
        if isinstance(level, slice):
            return self._values[level]
        if isinstance(level, bool) or not isinstance(level, Integral):
            raise TypeError("Expected an integer multigrid level")
        if not 0 <= level < size:
            raise IndexError("multigrid level is out of range")
        return self._values[level]


@dataclass(frozen=True)
class _MGMatrixHierarchy:
    """The level-numbered storage and constraints retained by MG assembly."""

    patterns: _LevelObjects
    matrices: _LevelObjects
    interface_patterns: _LevelObjects
    interface_matrices: _LevelObjects
    level_constraints: _LevelObjects
    _constraints: MGConstrainedDoFs

    @property
    def levels(self):
        """The stable range of multigrid levels."""
        return range(len(self.matrices))

    @property
    def constraints(self):
        """Return an independent snapshot of boundary and refinement-edge selection."""
        return self._constraints._snapshot_for(self._constraints._owner)


def _compressed_level_matrix(dh, level, mg_constraints=None):
    size = dh.n_dofs(level)
    native = _native()
    dynamic = native.DynamicSparsityPattern(size, size)
    if mg_constraints is None:
        MGTools.make_sparsity_pattern(dh, dynamic, level)
    else:
        MGTools.make_interface_sparsity_pattern(dh, mg_constraints, dynamic, level)
    pattern = native.SparsityPattern()
    pattern.copy_from(dynamic)
    return pattern, native.SparseMatrix(pattern, backend="dealii")


def _homogeneous_mg_constraints(space, conditions):
    from .assembly import DirichletBC

    dh = space.dof_handler
    boundaries = set()
    for condition in conditions:
        if not isinstance(condition, DirichletBC) or condition.space.dof_handler is not dh:
            raise ValueError("Multigrid boundary conditions must use the builder's DoF handler")
        condition.space.validate_layout()
        if not isinstance(condition.value, Real) or condition.value != 0:
            raise ValueError("Multigrid assembly requires homogeneous scalar boundary values")
        if condition.boundary == "on_boundary":
            boundaries.update(space.triangulation.boundary_ids())
        else:
            boundaries.add(condition.boundary)
    result = MGConstrainedDoFs()
    result.initialize(dh)
    if boundaries:
        result.make_zero_boundary_constraints(dh, boundaries)
    return result


class MGMatrixBuilder:
    """Assemble user-supplied cell blocks into a planar scalar multigrid hierarchy.

    Distribute multigrid DoFs before construction. Pass homogeneous scalar
    Dirichlet conditions or an initialized MGConstrainedDoFs snapshot for the
    same handler. Each call to add uses a DoFLevelCell and its local basis
    ordering. Finalize to obtain the level and directed interface matrices
    with their native sparsity and constraints.
    """

    def __init__(self, space, *, bcs=(), constraints=None):
        if not isinstance(space, FunctionSpace):
            raise TypeError("Expected a dealii FunctionSpace")
        _check_dimensions("MGMatrixBuilder", space)
        views = space.levels()
        if not views:
            raise ValueError("Multigrid assembly requires a populated level layout")
        conditions = tuple(bcs)
        if constraints is not None:
            if conditions:
                raise ValueError("Choose bcs or explicit multigrid constraints")
            if not isinstance(constraints, MGConstrainedDoFs):
                raise TypeError("Expected a dealii MGConstrainedDoFs")
            mg = constraints._snapshot_for(space.dof_handler)
        else:
            mg = _homogeneous_mg_constraints(space, conditions)

        levels = range(len(views))
        patterns, matrices = zip(*(
            _compressed_level_matrix(space.dof_handler, level) for level in levels
        ))
        interface_patterns, interface_matrices = zip(*(
            _compressed_level_matrix(space.dof_handler, level, mg) for level in levels
        ))
        self._result = _MGMatrixHierarchy(
            _LevelObjects(views, patterns),
            _LevelObjects(views, matrices),
            _LevelObjects(views, interface_patterns),
            _LevelObjects(views, interface_matrices),
            _LevelObjects(views, (mg.level_constraints(level) for level in levels)),
            mg,
        )
        self._finalized = False

    def _open(self):
        if self._finalized:
            raise ValueError("The multigrid matrix builder is already finalized")
        return self._result

    def add(self, cell, local_matrix):
        """Accumulate one level cell and its original directed interface entries."""
        result = self._open()
        native = _native()
        if not isinstance(cell, native.DoFLevelCell):
            raise TypeError("Expected a dealii DoFLevelCell")
        level = cell.level
        native._scatter_mg_level_cell(
            result.level_constraints[level], result._constraints._handle,
            cell, np.asarray(local_matrix), result.matrices[level],
            result.interface_matrices[level],
        )

    def finalize(self):
        """Finish assembly and return the owned multigrid matrix hierarchy."""
        result = self._open()
        len(result.matrices)
        self._finalized = True
        return result
