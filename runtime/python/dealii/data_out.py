"""Write finite element, derived and active-cell fields with deal.II's DataOut."""

import math
import os
import re
from numbers import Integral, Real
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import NamedTuple
from uuid import uuid4

from ufl import classes

from dealii_ufl.forms import FormLoweringError

from .binding.output import OutputExpression, bind_output_expression
from .cell_data import CellData
from .dimensions import _check_dimensions, _current_dimensions, _in_dimensions, _native_backend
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
        patches = self._patches_for_output(invalid)
        _write_vtu_atomically(path, patches.write_vtu)

    def time_series(self, path, *, n_subdivisions=None, mapping=None, invalid="raise"):
        """Create a PVD context manager on this dimension pair.

        Supply the named fields to each append. A successful exit publishes
        the collection and its numbered VTUs together.
        """
        return _TimeSeries(self._pair, path, n_subdivisions, mapping, invalid)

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


class _Frame(NamedTuple):
    time: float
    path: str


class _TimeSeries:
    def __init__(self, pair, path, n_subdivisions, mapping, invalid):
        self._pair = pair
        self._path = Path(path).absolute()
        if self._path.suffix.lower() != ".pvd":
            raise ValueError("a DataOut time series needs a .pvd path")
        self._options = dict(n_subdivisions=n_subdivisions, mapping=mapping, invalid=invalid)
        self._directory = f"frames-{uuid4().hex}"
        self._work = None
        self._used = False
        self._published = False
        self._schema = None
        self._records = []
        self._lock = Lock()

    @property
    def frames(self):
        """Return immutable (time, relative POSIX path) records after publication."""
        with self._lock:
            return tuple(self._records) if self._published else ()

    def __enter__(self):
        with self._lock:
            if self._used:
                raise RuntimeError("a DataOut time series may only be entered once")
            self._work = TemporaryDirectory(prefix=".py-dealii-series-", dir=self._path.parent)
            self._used = True
            return self

    def append(self, time, /, **fields):
        """Write one frame's current field values at a strictly increasing time."""
        with self._lock:
            if self._work is None:
                raise RuntimeError("append must be called inside a DataOut time series context")
            if isinstance(time, bool) or not isinstance(time, Real):
                raise TypeError("frame time must be a real number")
            try:
                time = float(time)
            except OverflowError as error:
                raise ValueError("frame time must be finite") from error
            if not math.isfinite(time):
                raise ValueError("frame time must be finite")
            if self._records and time <= self._records[-1].time:
                raise ValueError("frame times must be strictly increasing")

            output = _in_dimensions(DataOut, self._pair)(**fields)
            schema = self._field_schema(output)
            if self._schema is not None and schema != self._schema:
                raise ValueError("frame field names, associations and shapes must match the first frame")
            output.build_patches(**self._options)
            relative = f"{self._directory}/frame-{len(self._records):06d}.vtu"
            destination = Path(self._work.name) / relative
            destination.parent.mkdir(exist_ok=True)
            try:
                output.write_vtu(destination, invalid=self._options["invalid"])
            except OSError:
                destination.unlink(missing_ok=True)
                raise
            self._records.append(_Frame(time, relative))
            self._schema = schema

    def _field_schema(self, output):
        names = {name: ("cell", (), False) for name in output._cell_fields}
        for name, value in output._fields.items():
            if isinstance(value, Function):
                components = value.function_space.finite_element.n_components
                names[name] = ("point", () if components == 1 else (components,), False)
            else:
                shape = value.lowered.pointwise.output_shape
                names[name] = ("point", shape, self._options["invalid"] == "mask")
        return names

    def __exit__(self, exc_type, exc_value, traceback):
        with self._lock:
            try:
                if exc_type is None:
                    self._publish()
            finally:
                self._work.cleanup()
                self._work = None

    def _publish(self):
        if not self._records:
            raise ValueError("a DataOut time series needs at least one frame")
        work = Path(self._work.name)
        collection = work / "collection.pvd"
        try:
            _native_backend(self._pair)._write_pvd_record(collection, self._records)
        except (OSError, RuntimeError) as error:
            raise OSError(f"Could not write PVD collection to {self._path}") from error
        assets = self._path.parent / self._directory
        os.replace(work / self._directory, assets)
        try:
            os.replace(collection, self._path)
        except OSError:
            os.replace(assets, work / self._directory)
            raise
        self._published = True


def _write_vtu_atomically(path, writer):
    destination = Path(path)
    with TemporaryDirectory(prefix=".py-dealii-vtu-", dir=destination.parent) as temp:
        temporary = Path(temp) / "output.vtu"
        try:
            writer(temporary)
        except (OSError, RuntimeError) as error:
            raise OSError(f"Could not write VTU output to {destination}") from error
        os.replace(temporary, destination)


def write_vtu(path, **fields):
    """Write named Functions, pointwise expressions and CellData on one mesh."""
    DataOut(**fields).write_vtu(path)
