"""Write finite element Functions with deal.II's native DataOut."""

import os
import re
from numbers import Integral
from pathlib import Path
from tempfile import TemporaryDirectory

from .dimensions import _check_dimensions, _current_dimensions, _native_backend
from .model.objects import DoFHandler, Function


_FIELD_NAME = re.compile(r"[A-Za-z0-9_]+")


class DataOut:
    """Collect Functions on one current DoF layout and sample them for output."""

    def __init__(self, **fields):
        self._pair = _current_dimensions()
        self._handler = None
        self._layout = None
        self._fields = {}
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
        self._handler = dh
        self._layout = self._layout_stamp()

    def add_data_vector(self, field, name):
        """Register a named Function, taking its values at the next patch build."""
        if not isinstance(name, str) or not _FIELD_NAME.fullmatch(name):
            raise ValueError("DataOut field names must contain only ASCII letters, digits or _")
        if name in self._fields:
            raise ValueError(f"DataOut field name {name!r} is already registered")
        if not isinstance(field, Function):
            raise TypeError("DataOut expects a dealii Function")
        _check_dimensions("DataOut.add_data_vector", field, expected=self._pair)
        space = field.function_space
        field._assembly_revision()
        if self._handler is None:
            self.attach_dof_handler(space.dof_handler)
        self._validate_layout()
        if space.dof_handler is not self._handler:
            raise ValueError(f"DataOut field {name!r} belongs to a different DoF handler")
        self._fields[name] = field
        self._built = None

    def _layout_stamp(self):
        return self._handler.triangulation.generation, self._handler.layout_generation

    def _validate_layout(self):
        if self._layout != self._layout_stamp():
            raise ValueError("DataOut has a stale DoF layout; create a new DataOut with current fields")

    def build_patches(self, n_subdivisions=None, *, mapping=None):
        """Capture current values and geometry. Call again after updating fields."""
        self._built = self._build_patches(n_subdivisions, mapping)

    def _build_patches(self, n_subdivisions, mapping):
        if not self._fields:
            raise ValueError("DataOut needs at least one Function")
        self._validate_layout()
        handler = self._handler
        if n_subdivisions is None:
            n_subdivisions = handler.finite_element.degree
        elif isinstance(n_subdivisions, bool) or not isinstance(n_subdivisions, Integral):
            raise TypeError("DataOut n_subdivisions must be an integer")
        elif not 1 <= n_subdivisions <= 2:
            raise ValueError("DataOut n_subdivisions must be 1 or 2 and preserve the field order")

        if mapping is None:
            mapping = handler.triangulation.get_default_mapping()
        _check_dimensions("DataOut.build_patches", mapping, expected=self._pair)
        backend = _native_backend(self._pair)
        if not isinstance(mapping, backend.Mapping):
            raise TypeError("DataOut mapping must be a dealii Mapping")

        # Recheck revisions after taking the copies, so all fields come from
        # a coherent snapshot even if a copy allows another thread to run.
        fields = tuple(self._fields.items())
        snapshots = [field.snapshot() for _, field in fields]
        for (name, field), (revision, _) in zip(fields, snapshots):
            if field._assembly_revision() != revision:
                raise RuntimeError(f"DataOut field {name!r} changed during sampling; retry the build")
        self._validate_layout()
        return backend._build_data_out_patches(
            handler._handle, mapping,
            [(name, values) for (name, _), (_, values) in zip(fields, snapshots)],
            int(n_subdivisions),
        )

    def _patches_for_output(self):
        if self._built is None:
            return self._build_patches(None, None)
        self._validate_layout()
        for field in self._fields.values():
            field._assembly_revision()
        return self._built

    def write_vtu(self, path):
        """Write native patches, replacing the destination after a successful write."""
        destination = Path(path)
        patches = self._patches_for_output()
        with TemporaryDirectory(prefix=".py-dealii-vtu-", dir=destination.parent) as temp:
            temporary = Path(temp) / "output.vtu"
            try:
                patches.write_vtu(temporary)
            except (OSError, RuntimeError) as error:
                raise OSError(f"Could not write VTU output to {destination}") from error
            os.replace(temporary, destination)

    def to_pyvista(self):
        """Return an independent PyVista UnstructuredGrid from the native patches."""
        try:
            import pyvista
        except ImportError as error:
            raise ImportError(
                "DataOut.to_pyvista() requires PyVista. Install it with pip install pyvista."
            ) from error

        cells, cell_types, points, point_data = self._patches_for_output().vtk_arrays()
        grid = pyvista.UnstructuredGrid(cells, cell_types, points)
        grid.point_data.update(point_data)
        return grid


def write_vtu(path, **fields):
    """Write named Functions on a single DoF layout to a VTU file."""
    DataOut(**fields).write_vtu(path)
