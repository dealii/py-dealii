"""A Python interface to variational problems with deal.II and UFL."""

from importlib import import_module as _import_module

from .assembly import AssembledSystem, DirichletBC, assemble, assemble_system
from .action import apply
from .binding.rebind import rebind
from .block_function_space import BlockFunctionSpace
from .cell_data import CellData, GridRefinement
from .data_out import DataOut, write_vtu
from .derivative_approximation import DerivativeApproximation
from .dimensions import Dimensions, _NATIVE_EXPORTS
from .dof_renumbering import DoFRenumbering
from .dof_tools import DoFTools
from .fe_interface_values import FEInterfaceValues
from .fe_tools import FETools, interpolate
from .face_data import FaceData
from .fe_point_evaluation import FEPointEvaluation
from .fe_values import FEFaceValues, FESubfaceValues, FEValues, _UPDATE_FLAGS
from .grid_in import GridIn
from .grid_out import GridOut
from .grid_tools import GridTools
from .parameter_handler import ParameterHandler, Patterns
from .index_set import IndexSet
from .kelly_estimator import ComponentMask, KellyErrorEstimator
from .linear import LinearSolveError, solve
from .linear_protocol import AlgebraicMatrix, LinearPreconditioner, LinearSolver, LinearSolverResult
from .local_assembly import LocalAssembler
from .matrix_tools import MatrixTools
from .multigrid import (
    MGCoarseGridHouseholder, MGConstrainedDoFs, MGSmootherRelaxation, MGTools,
)
from .nonlinear import SolveReport
from .point_evaluation import PointEvaluation
from .system_assembler import SystemAssembler
from .model import (
    Constant, DoFHandler, Function, FunctionSpace, GridGenerator, TensorFunctionSpace, Triangulation,
    VectorFunctionSpace,
)
from .model.mixed_spaces import MixedFunctionSpace
from .point_evaluation import evaluate
from .vector_tools import VectorTools, errornorm, errornorms
from .quadrature_extrema import cell_max, cell_min, quadrature_max, quadrature_min
from .quadrature_data import QuadratureData
from .quadrature import QGauss, QGaussLobatto, QIterated, QMidpoint, QSimpson, QTrapezoid, Quadrature
from .solution_transfer import SolutionTransfer, adapt
from .spatial_function import SpatialFunction, vectorized
from .linear import (
    IterationNumberControl, PreconditionBlockSSOR, PreconditionJacobi, ReductionControl, SolverCG, SolverControl,
    SolverGMRES, SparseDirectUMFPACK,
    solver_additional_data,
)

__all__ = [
    "AlgebraicMatrix",
    "AssembledSystem",
    "BlockFunctionSpace",
    "CellData",
    "Constant",
    "ConvergenceTable",
    "DataOut",
    "DerivativeApproximation",
    "Dimensions",
    "DirichletBC",
    "DiscreteTime",
    "DoFHandler",
    "DoFRenumbering",
    "DoFTools",
    "FEFaceValues",
    "FEInterfaceValues",
    "FEPointEvaluation",
    "FESubfaceValues",
    "FETools",
    "FaceData",
    "FEValues",
    "Function",
    "FunctionSpace",
    "GridGenerator",
    "GridIn",
    "GridOut",
    "GridTools",
    "GridRefinement",
    "IndexSet",
    "ComponentMask",
    "KellyErrorEstimator",
    "ParameterHandler",
    "Patterns",
    "LinearPreconditioner",
    "LinearSolveError",
    "LinearSolver",
    "LinearSolverResult",
    "LocalAssembler",
    "MatrixTools",
    "MGCoarseGridHouseholder",
    "MGConstrainedDoFs",
    "MGSmootherRelaxation",
    "MGTools",
    "MixedFunctionSpace",
    "PointEvaluation",
    "PreconditionBlockSSOR",
    "PreconditionJacobi",
    "QGauss",
    "QGaussLobatto",
    "QIterated",
    "QMidpoint",
    "QSimpson",
    "QTrapezoid",
    "Quadrature",
    "QuadratureData",
    "SolveReport",
    "SolverCG",
    "SolverControl",
    "ReductionControl",
    "IterationNumberControl",
    "SolverGMRES",
    "SparseDirectUMFPACK",
    "SystemAssembler",
    "TableHandler",
    "TensorFunctionSpace",
    "Triangulation",
    "VectorFunctionSpace",
    "VectorTools",
    "SolutionTransfer",
    "adapt",
    "assemble",
    "apply",
    "rebind",
    "cell_max",
    "cell_min",
    "quadrature_max",
    "quadrature_min",
    "assemble_system",
    "errornorm",
    "errornorms",
    "evaluate",
    "interpolate",
    "solve",
    "solver_additional_data",
    "SpatialFunction",
    "vectorized",
    "write_vtu",
]


def __getattr__(name):
    """Expose native construction handles when the extension is needed."""
    if name in {"ConvergenceTable", "TableHandler"}:
        return getattr(_import_module(".convergence_table", __package__), name)
    if name in _NATIVE_EXPORTS or name in _UPDATE_FLAGS:
        return getattr(_import_module("._native", __package__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
