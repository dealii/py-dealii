"""Write finite element, derived and active-cell fields with deal.II's DataOut."""

import os
import re
from numbers import Integral
from pathlib import Path
from tempfile import TemporaryDirectory

from ufl import classes

from dealii_ufl.forms import FormLoweringError

from .binding.output import OutputExpression, bind_output_expression
from .cell_data import CellData
from .dimensions import _check_dimensions, _current_dimensions, _native_backend
from .model.objects import DoFHandler, Function


_FIELD_NAME = re.compile(r"[A-Za-z0-9_]+")


class DataOut:
    """Collect Functions, pointwise UFL expressions and CellData on one mesh."""

    def __init__(self, **fields):
        self._pair = _current_dimensions()
        self._handler = None
        self._layout = None
        self._fields = {}
        self._cell_fields = {}
        self._built = None
        for name, field in fields.items():
            self.add_data_vector(field, name)

    def attach_dof_handler(self, dh):
        """Attach a distributed DoF handler for this output."""
        if not isinstance(dh, DoFHandler):
            raise TypeError("DataOut expects a dealii DoFHandler")
        _check_dimensions("DataOut.attach_dof_handler", dh, expected=self._pair)
        if self._handler is not None:
            if dh is not self._handler:
                raise ValueError("DataOut already uses a different DoF handler")
            self._validate_layout()
            return
        dh.n_dofs()
        for field in self._cell_fields.values():
            field._handle.validate_for(dh.triangulation._handle)
        self._handler = dh
        self._layout = self._layout_stamp()

    def add_data_vector(self, field, name):
        """Register a named Function, CellData or UFL expression without a measure."""
        if not isinstance(name, str) or not _FIELD_NAME.fullmatch(name):
            raise ValueError("DataOut field names must contain only ASCII letters, digits or _")
        if name in self._fields or name in self._cell_fields:
            raise ValueError(f"DataOut field name {name!r} is already registered")
        if self._handler is not None:
            self._validate_layout()
        if isinstance(field, Function):
            _check_dimensions("DataOut.add_data_vector", field, expected=self._pair)
            field._assembly_revision()
            handler = field.function_space.dof_handler
            if self._handler is not None and handler is not self._handler:
                raise ValueError(f"DataOut field {name!r} belongs to a different DoF handler")
        elif isinstance(field, CellData):
            _check_dimensions("DataOut.add_data_vector", field.triangulation, expected=self._pair)
            if field.value_shape:
                raise ValueError("DataOut requires scalar CellData; select a component first")
            if self._handler is None:
                # Cell fields can precede the point field that determines the layout.
                len(field)
            else:
                field._handle.validate_for(self._handler.triangulation._handle)
            self._cell_fields[name] = field
            self._built = None
            return
        elif isinstance(field, classes.BaseForm):
            raise FormLoweringError(f"DataOut field {name!r} must be a UFL expression without a measure")
        elif isinstance(field, classes.Expr):
            try:
                field, handler = bind_output_expression(field, self._handler, self._pair)
            except FormLoweringError as error:
                raise FormLoweringError(f"DataOut field {name!r}: {error}") from error
        else:
            raise TypeError("DataOut expects a dealii Function, CellData or a pointwise UFL expression")
        self.attach_dof_handler(handler)
        self._fields[name] = field
        self._built = None

    def _layout_stamp(self):
        return self._handler.triangulation.generation, self._handler.layout_generation

    def _validate_layout(self):
        if self._layout != self._layout_stamp():
            raise ValueError("DataOut has a stale DoF layout; create a new DataOut with current fields")

    @staticmethod
    def _operands(fields):
        for name, field in fields:
            for operand in field.operands if isinstance(field, OutputExpression) else (field,):
                yield name, operand

    def build_patches(self, n_subdivisions=None, *, mapping=None, invalid="raise"):
        """Capture current values and geometry under the requested invalid-sample policy.

        A curved MappingQ uses the greater of its degree and the field degree
        by default. An explicit subdivision count can change that sampling
        order, with the greater of one and the field degree as its lower
        bound. A constant DG field is sampled at the output cell's points.
        """
        patches = self._build_patches(n_subdivisions, mapping, invalid)
        self._built = (invalid, patches, n_subdivisions, mapping)

    def _build_patches(self, n_subdivisions, mapping, invalid):
        if not isinstance(invalid, str) or invalid not in ("raise", "mask"):
            raise ValueError("DataOut invalid must be 'raise' or 'mask'")
        if not self._fields:
            raise ValueError("DataOut needs at least one Function or pointwise UFL expression")
        self._validate_layout()
        if invalid == "mask":
            for name, field in self._fields.items():
                if isinstance(field, OutputExpression):
                    mask = f"{name}_valid"
                    if mask in self._fields or mask in self._cell_fields:
                        raise ValueError(f"DataOut validity mask {mask!r} conflicts with a registered field")
        handler = self._handler
        if n_subdivisions is None:
            n_subdivisions = 0  # Native code chooses the field and geometry sampling order.
        elif isinstance(n_subdivisions, bool) or not isinstance(n_subdivisions, Integral):
            raise TypeError("DataOut n_subdivisions must be an integer")
        elif n_subdivisions < 1:
            raise ValueError("DataOut n_subdivisions must be positive")

        if mapping is None:
            mapping = handler.triangulation.get_default_mapping()
        _check_dimensions("DataOut.build_patches", mapping, expected=self._pair)
        backend = _native_backend(self._pair)
        if not isinstance(mapping, backend.Mapping):
            raise TypeError("DataOut mapping must be a dealii Mapping")

        # Recheck revisions after taking the copies, so all fields come from
        # a coherent snapshot even if a copy allows another thread to run.
        fields = tuple(self._fields.items())
        operands = {id(operand): (name, operand) for name, operand in self._operands(fields)}
        snapshots = {key: operand.snapshot() for key, (_, operand) in operands.items()}
        native_fields = [
            (name, field.native_data(snapshots) if isinstance(field, OutputExpression)
             else snapshots[id(field)][1])
            for name, field in fields
        ]
        for key, (name, operand) in operands.items():
            if operand._assembly_revision() != snapshots[key][0]:
                raise RuntimeError(f"DataOut field {name!r} changed during sampling; retry the build")
        self._validate_layout()
        patches = backend._build_data_out_patches(
            handler._handle, mapping, native_fields, int(n_subdivisions), invalid == "mask",
        )
        if self._cell_fields:
            patches._set_cell_fields(
                [(name, field._handle) for name, field in self._cell_fields.items()]
            )
        return patches

    def _patches_for_output(self, invalid):
        if self._built is None:
            return self._build_patches(None, None, invalid)
        built_policy, patches, subdivisions, mapping = self._built
        if not isinstance(invalid, str) or invalid != built_policy:
            return self._build_patches(subdivisions, mapping, invalid)
        self._validate_layout()
        for _, operand in self._operands(self._fields.items()):
            operand._assembly_revision()
        return patches

    def write_vtu(self, path, *, invalid="raise"):
        """Write native patches, replacing the destination after a successful write."""
        destination = Path(path)
        patches = self._patches_for_output(invalid)
        with TemporaryDirectory(prefix=".py-dealii-vtu-", dir=destination.parent) as temp:
            temporary = Path(temp) / "output.vtu"
            try:
                patches.write_vtu(temporary)
            except (OSError, RuntimeError) as error:
                raise OSError(f"Could not write VTU output to {destination}") from error
            os.replace(temporary, destination)

    def to_pyvista(self, *, invalid="raise"):
        """Return an independent PyVista UnstructuredGrid from the native patches."""
        try:
            import pyvista
        except ImportError as error:
            raise ImportError(
                "DataOut.to_pyvista() requires PyVista. Install it with pip install pyvista."
            ) from error

        patches = self._patches_for_output(invalid)
        cells, cell_types, points, point_data = patches.vtk_arrays()
        grid = pyvista.UnstructuredGrid(cells, cell_types, points)
        grid.point_data.update(point_data)
        grid.cell_data.update(patches.cell_arrays())
        return grid


def write_vtu(path, **fields):
    """Write named Functions, pointwise expressions and CellData on one mesh."""
    DataOut(**fields).write_vtu(path)
