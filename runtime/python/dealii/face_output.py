"""Detached VTU and PyVista output for planar physical face pieces."""

from itertools import product
from math import prod
from numbers import Integral

import numpy as np

from .data_out import _FIELD_NAME, _write_vtu_atomically
from .dimensions import _check_dimensions, _current_dimensions
from .face_data import FaceData


def _boundary_selection(boundary_ids):
    if boundary_ids is None:
        return None
    ids = (boundary_ids,) if isinstance(boundary_ids, Integral) else tuple(boundary_ids)
    if any(not isinstance(value, Integral) or isinstance(value, bool) or value < 0
           for value in ids):
        raise ValueError("DataOutFaces boundary IDs must be nonnegative integers")
    return set(ids)


def _component_names(shape, supplied):
    if supplied is None:
        if not shape:
            return ()
        return tuple("_".join(map(str, index)) for index in product(*(range(n) for n in shape)))
    names = tuple(supplied)
    if (len(names) != prod(shape)
            or any(not isinstance(name, str) or not _FIELD_NAME.fullmatch(name) for name in names)
            or len(set(names)) != len(names)):
        raise ValueError("Supply one distinct ASCII component name per face field component")
    return names


class DataOutFaces:
    """Snapshot a planar FaceData field and its physical line segments.

    By default, export every piece in the input. Supply boundary_ids to select
    only pieces at those boundaries. For side data, write separate <name>_plus
    and <name>_minus cell arrays on the same line. Missing minus values at a
    boundary are NaN. Component names follow the input's trailing axes in C order.
    """

    def __init__(self, field, name="face_values", *, boundary_ids=None, component_names=None):
        if not isinstance(field, FaceData):
            raise TypeError("DataOutFaces expects a dealii FaceData field")
        _check_dimensions("DataOutFaces", field.triangulation, expected=_current_dimensions())
        if not isinstance(name, str) or not _FIELD_NAME.fullmatch(name):
            raise ValueError("DataOutFaces field names must contain only ASCII letters, digits or _")
        if name.startswith("dealii_"):
            raise ValueError("DataOutFaces reserves the dealii_ prefix for face metadata")
        selection = _boundary_selection(boundary_ids)
        values = np.asarray(field)
        self._value_shape = field.value_shape
        self._names = _component_names(self._value_shape, component_names)

        numeric = {"dealii_piece": [], "dealii_boundary_id": []}
        strings = {}
        for side in ("plus", "minus"):
            strings[f"dealii_{side}_owner"] = []
            for key in ("local_face", "subface", "orientation"):
                numeric[f"dealii_{side}_{key}"] = []
        segments = []
        plus_rows = []
        minus_rows = []
        side_data = field.association == "side"
        for piece in field.pieces:
            boundary_id = piece.boundary_id
            if selection is not None and boundary_id not in selection:
                continue
            segments.append(field._layout.native.vertices(piece.face))
            numeric["dealii_piece"].append(piece.index)
            numeric["dealii_boundary_id"].append(-1 if boundary_id is None else boundary_id)
            sides = piece.incidences
            plus, minus = sides[0], sides[1] if len(sides) == 2 else None
            plus_rows.append(plus.index if side_data else piece.index)
            minus_rows.append(-1 if minus is None else minus.index)
            for label, incidence in (("plus", plus), ("minus", minus)):
                strings[f"dealii_{label}_owner"].append("" if incidence is None else incidence.cell_id)
                numeric[f"dealii_{label}_local_face"].append(-1 if incidence is None else incidence.local_face)
                subface = None if incidence is None else incidence.subface
                numeric[f"dealii_{label}_subface"].append(-1 if subface is None else subface)
                numeric[f"dealii_{label}_orientation"].append(0 if incidence is None else incidence.orientation)

        self._segments = np.array(segments, dtype=np.float64).reshape(-1, 2, 2)
        self._numeric = numeric
        self._strings = strings
        plus_values = values[np.asarray(plus_rows, dtype=np.intp)]
        if side_data:
            minus_indices = np.asarray(minus_rows, dtype=np.intp)
            defined = minus_indices >= 0
            minus_values = np.full_like(plus_values, np.nan)
            minus_values[defined] = values[minus_indices[defined]]
            self._fields = {f"{name}_plus": plus_values, f"{name}_minus": minus_values}
        else:
            self._fields = {name: plus_values}
        self._write_native = field._layout.backend._write_face_vtu

    def write_vtu(self, path):
        """Write line geometry and cell arrays to a standalone VTU file."""
        scalars = list(self._numeric.items())
        components = []
        for name, values in self._fields.items():
            if self._value_shape or self._names:
                components.append((name, self._names, values.ravel().tolist()))
            else:
                scalars.append((name, values.tolist()))
        _write_vtu_atomically(
            path,
            lambda temporary: self._write_native(
                temporary, self._segments.tolist(), scalars, components, list(self._strings.items()),
            ),
        )

    def to_pyvista(self):
        """Return a detached UnstructuredGrid with one line per selected piece."""
        try:
            import pyvista
            from vtkmodules.util.numpy_support import numpy_to_vtk
        except ImportError as error:
            raise ImportError("DataOutFaces.to_pyvista() requires PyVista. Install it with pip install pyvista.") from error

        count = len(self._segments)
        points = np.zeros((2 * count, 3))
        points[:, :2] = self._segments.reshape(-1, 2)
        cells = np.empty((count, 3), dtype=np.intp)
        cells[:, 0] = 2
        cells[:, 1:] = np.arange(2 * count).reshape(-1, 2)
        cell_types = np.full(count, pyvista.CellType.LINE, dtype=np.uint8)
        grid = pyvista.UnstructuredGrid(cells.ravel(), cell_types, points)
        for name, rows in self._numeric.items():
            grid.cell_data[name] = np.asarray(rows, dtype=np.float64)
        for name, rows in self._strings.items():
            grid.cell_data[name] = np.asarray(rows, dtype=str)
        for name, values in self._fields.items():
            if self._value_shape:
                shaped = values.reshape(count, prod(self._value_shape))
            else:
                shaped = values
            array = numpy_to_vtk(shaped, deep=True)
            array.SetName(name)
            for index, component_name in enumerate(self._names):
                array.SetComponentName(index, component_name)
            grid.GetCellData().AddArray(array)
        return grid
