"""Transfer serial finite element fields across one prepared local mesh change."""

from .assembly import apply_constraints, prepare_constraints
from .dimensions import _check_dimensions
from .model import Function, FunctionSpace
from .model.objects import _native


class SolutionTransfer:
    """Interpolate a continuous scalar or vector field on its adapted triangulation."""

    def __init__(self, source):
        if not isinstance(source, Function):
            raise TypeError("SolutionTransfer expects a dealii Function")
        _check_dimensions("SolutionTransfer", source)
        space = source.function_space
        space.validate_layout()
        self._handle = _native()._SolutionTransfer(space.dof_handler._handle)
        self._source = source
        self._value_shape = space.ufl_element().reference_value_shape

    def prepare(self):
        """Snapshot the current field after triangulation preparation."""
        if self._source is None:
            raise ValueError("SolutionTransfer can only be prepared once")
        _, values = self._source.snapshot()
        self._prepare_values(values)

    def _prepare_values(self, values):
        self._handle.prepare(values.tolist())
        self._source = None

    def _prepare_many_values(self, values):
        self._handle._prepare_many([field.tolist() for field in values])
        self._source = None

    def interpolate(self, space, *, bcs=()):
        """Return a new field after one adaptation and one DoF redistribution."""
        if not isinstance(space, FunctionSpace):
            raise TypeError("SolutionTransfer expects a dealii FunctionSpace")
        _check_dimensions("SolutionTransfer.interpolate", space)
        layout = space.dof_handler._handle
        self._handle.validate_destination(layout)
        space.validate_layout()
        if space.ufl_element().reference_value_shape != self._value_shape:
            raise ValueError("SolutionTransfer requires the original field value shape")
        # Use the same hanging-node and Dirichlet reconstruction as assembly.
        # Validate boundary data before consuming the native transfer.
        constraints = prepare_constraints(space, bcs)
        return self._interpolate_with_constraints(space, constraints)

    def _interpolate_with_constraints(self, space, constraints):
        values = self._handle.interpolate(space.dof_handler._handle)
        return Function(space).assign(apply_constraints(constraints, values))


def _boundary_factories(bcs, count):
    if bcs is None or callable(bcs):
        return (bcs,) * count
    try:
        factories = tuple(bcs)
    except TypeError:
        factories = ()
    if len(factories) != count or any(
        factory is not None and not callable(factory) for factory in factories
    ):
        raise TypeError(
            "adapt bcs= expects a function returning conditions on the destination space "
            "or one such function or None per field"
        )
    return factories


def _destination_constraints(spaces, factories, *, include_hanging):
    constraints = {}
    result = []
    for space, factory in zip(spaces, factories, strict=True):
        if factory is None and not include_hanging:
            result.append(None)
            continue
        key = (id(space), id(factory))
        if key not in constraints:
            constraints[key] = prepare_constraints(space, () if factory is None else factory(space))
        result.append(constraints[key])
    return result


def _rebuild_spaces(spaces, groups):
    for handler, positions in groups.items():
        handler.distribute_dofs(spaces[positions[0]].finite_element)
    destinations = {}
    result = []
    for source in spaces:
        handler = source.dof_handler
        shape = source.ufl_element().reference_value_shape
        key = (handler, shape)
        if key not in destinations:
            space = FunctionSpace.__new__(FunctionSpace)
            space._initialize(source.triangulation, source.finite_element, handler, vector=bool(shape))
            destinations[key] = space
        result.append(destinations[key])
    return result


def adapt(*fields, bcs=None):
    """Transfer continuous scalar and vector FE_Q fields through one mesh change.

    All fields must use the same serial triangulation. The result follows
    the input order, including fields sharing a handler. A single bcs
    factory supplies conditions for each destination space. A sequence of
    factories and None entries selects conditions separately per field.
    """
    if not fields or any(not isinstance(field, Function) for field in fields):
        raise TypeError("adapt requires one or more dealii Functions")
    factories = _boundary_factories(bcs, len(fields))
    _check_dimensions("adapt", *fields)
    spaces = tuple(field.function_space for field in fields)
    mesh = spaces[0].triangulation
    native = _native()
    if not hasattr(native, "_SolutionTransfer"):
        raise NotImplementedError("adapt is unavailable for this dimension pair")
    groups = {}
    for position, space in enumerate(spaces):
        if space.triangulation is not mesh:
            raise ValueError("adapt requires fields on the same triangulation")
        if not isinstance(space.finite_element, (native.FE_Q, native.FESystem)):
            raise ValueError("adapt requires a continuous scalar or vector FE_Q space")
        groups.setdefault(space.dof_handler, []).append(position)
    snapshots = tuple(field.snapshot()[1] for field in fields)
    transfers = tuple(
        (handler, positions, SolutionTransfer(fields[positions[0]]))
        for handler, positions in groups.items()
    )

    if any(cell.refine_flag or cell.coarsen_flag for cell in mesh.active_cells()):
        mesh.prepare_coarsening_and_refinement()
        for _, positions, transfer in transfers:
            transfer._prepare_many_values([snapshots[position] for position in positions])
        try:
            mesh.execute_coarsening_and_refinement()
        except Exception as error:
            raise RuntimeError("adapt did not complete mesh execution") from error
        try:
            destinations = _rebuild_spaces(spaces, groups)
            constraints = _destination_constraints(destinations, factories, include_hanging=True)
            result = [None] * len(fields)
            for handler, positions, transfer in transfers:
                values = transfer._handle._interpolate_many(handler._handle)
                for position, field_values in zip(positions, values, strict=True):
                    result[position] = Function(destinations[position]).assign(
                        apply_constraints(constraints[position], field_values)
                    )
        except Exception as error:
            raise RuntimeError("adapt executed the mesh change but could not transfer the fields") from error
    else:
        constraints = _destination_constraints(spaces, factories, include_hanging=False)
        result = [
            Function(space).assign(values if state is None else apply_constraints(state, values))
            for space, values, state in zip(spaces, snapshots, constraints, strict=True)
        ]
    return result[0] if len(result) == 1 else tuple(result)
