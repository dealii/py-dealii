"""Apply prescribed DoF values to raw sparse systems."""

import numpy as np

from .dimensions import _check_dimensions
from .model.objects import Function, _native
from .vector_tools import _BoundaryValues


class MatrixTools:
    """Operations on a sparse matrix and its matching DoF layout."""

    @staticmethod
    def apply_boundary_values(values, matrix, solution, rhs):
        """Eliminate rows and columns, updating the solution and float64 RHS in place."""
        _check_dimensions("MatrixTools.apply_boundary_values", matrix, solution)
        native = _native()
        if not isinstance(values, _BoundaryValues):
            raise TypeError("Expected values from VectorTools.interpolate_boundary_values")
        if not isinstance(matrix, native.SparseMatrix) or not isinstance(solution, Function):
            raise TypeError("Expected a dealii SparseMatrix and solution Function")
        if not isinstance(rhs, np.ndarray) or rhs.dtype != np.dtype(np.float64):
            raise TypeError("The right-hand side must be a float64 NumPy array")
        if not (rhs.flags.writeable and rhs.flags.c_contiguous and rhs.flags.aligned):
            raise ValueError("The right-hand side must be writable, aligned and C-contiguous")

        space = solution.function_space
        space._require_real_dtype("MatrixTools.apply_boundary_values")
        n = space.n_dofs
        if rhs.shape != (n,):
            raise ValueError(f"Expected right-hand side shape ({n},)")
        handler = space.dof_handler
        values._validate_layout(handler)
        prescribed = dict(values)

        def eliminate(updated):
            values._validate_layout(handler)
            return native._apply_boundary_values(prescribed, matrix, handler._handle, updated, rhs)

        with solution._edit(eliminate):
            pass
