"""Transfer a serial scalar field across one prepared local mesh change."""

from .assembly import apply_constraints, prepare_constraints
from .dimensions import _check_dimensions
from .model import Function, FunctionSpace
from .model.objects import _native


class SolutionTransfer:
    """Interpolate a scalar Q1/Q2 or P1/P2 field after adapting its original triangulation."""

    def __init__(self, source):
        if not isinstance(source, Function):
            raise TypeError("SolutionTransfer expects a dealii Function")
        _check_dimensions("SolutionTransfer", source)
        space = source.function_space
        space.validate_layout()
        self._handle = _native()._SolutionTransfer(space.dof_handler._handle)
        self._source = source

    def prepare(self):
        """Snapshot the current field after triangulation preparation."""
        if self._source is None:
            raise ValueError("SolutionTransfer can only be prepared once")
        _, values = self._source.snapshot()
        self._handle.prepare(values.tolist())
        self._source = None

    def interpolate(self, space, *, bcs=()):
        """Return a new field after one adaptation and one DoF redistribution."""
        if not isinstance(space, FunctionSpace):
            raise TypeError("SolutionTransfer expects a dealii FunctionSpace")
        _check_dimensions("SolutionTransfer.interpolate", space)
        layout = space.dof_handler._handle
        self._handle.validate_destination(layout)
        space.validate_layout()
        # Use the same hanging-node and Dirichlet reconstruction as assembly.
        # Validate boundary data before consuming the native transfer.
        constraints = prepare_constraints(space, bcs)
        values = self._handle.interpolate(layout)
        return Function(space).assign(apply_constraints(constraints, values))
