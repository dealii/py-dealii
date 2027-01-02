"""Transfer a serial scalar field across one prepared local mesh change."""

from .assembly import apply_constraints, prepare_constraints
from .dimensions import _check_dimensions
from .model import Function, FunctionSpace
from .model.objects import _native


class SolutionTransfer:
    """Interpolate a scalar FE_Q or P1/P2 field after adapting its original triangulation."""

    def __init__(self, source):
        if not isinstance(source, Function):
            raise TypeError("SolutionTransfer expects a dealii Function")
        _check_dimensions("SolutionTransfer", source)
        space = source.function_space
        space.validate_layout()
        space._require_real_dtype("SolutionTransfer")
        self._handle = _native()._SolutionTransfer(space.dof_handler._handle)
        self._source = source

    def prepare(self):
        """Snapshot the current field after triangulation preparation."""
        if self._source is None:
            raise ValueError("SolutionTransfer can only be prepared once")
        _, values = self._source.snapshot()
        self._prepare_values(values)

    def _prepare_values(self, values):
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
        return self._interpolate_with_constraints(space, constraints)

    def _interpolate_with_constraints(self, space, constraints):
        values = self._handle.interpolate(space.dof_handler._handle)
        return Function(space).assign(apply_constraints(constraints, values))


def adapt(*fields, bcs=None):
    """Transfer fields sharing a serial scalar FE_Q layout through the current flags."""
    if not fields or any(not isinstance(field, Function) for field in fields):
        raise TypeError("adapt requires one or more dealii Functions")
    if bcs is not None and not callable(bcs):
        raise TypeError("adapt bcs= expects a function returning conditions on the destination space")
    _check_dimensions("adapt", *fields)
    space = fields[0].function_space
    mesh, handler, element = space.triangulation, space.dof_handler, space.finite_element
    native = _native()
    if not hasattr(native, "_SolutionTransfer"):
        raise NotImplementedError("adapt is unavailable for this dimension pair")
    if not isinstance(element, native.FE_Q):
        raise ValueError("adapt requires a scalar FE_Q space")
    if any(field.function_space.dof_handler is not handler for field in fields):
        raise ValueError("adapt requires fields sharing one DoF handler and triangulation")
    snapshots = tuple(field.snapshot()[1] for field in fields)

    if any(cell.refine_flag or cell.coarsen_flag for cell in mesh.active_cells()):
        transfers = tuple(SolutionTransfer(field) for field in fields)
        mesh.prepare_coarsening_and_refinement()
        for transfer, values in zip(transfers, snapshots, strict=True):
            transfer._prepare_values(values)
        try:
            mesh.execute_coarsening_and_refinement()
        except Exception as error:
            raise RuntimeError("adapt did not complete mesh execution") from error
        try:
            handler.distribute_dofs(element)
            destination = FunctionSpace(mesh, element, handler)
            constraints = prepare_constraints(destination, () if bcs is None else bcs(destination))
            result = tuple(
                transfer._interpolate_with_constraints(destination, constraints) for transfer in transfers
            )
        except Exception as error:
            raise RuntimeError("adapt executed the mesh change but could not transfer the fields") from error
    else:
        if bcs is not None:
            constraints = prepare_constraints(space, bcs(space))
            snapshots = tuple(apply_constraints(constraints, values) for values in snapshots)
        result = tuple(Function(space).assign(values) for values in snapshots)
    return result[0] if len(result) == 1 else result
