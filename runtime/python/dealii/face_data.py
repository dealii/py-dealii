"""Values on physical face pieces or their cell-side incidences."""

from dataclasses import dataclass
from operator import index

import numpy as np

from .dimensions import _native_backend
from .model.objects import Triangulation


@dataclass(frozen=True)
class FaceIncidence:
    """Cell identity, local face, optional coarse subface and signed side orientation."""

    cell_id: str
    local_face: int
    subface: int | None
    orientation: int
    index: int


class FacePiece:
    """One physical piece with a canonical first side and an optional opposite side."""

    def __init__(self, layout, position, face, incidences):
        self._layout = layout
        self._index = position
        self._face = face
        self._incidences = incidences

    @property
    def index(self):
        self._layout.validate()
        return self._index

    @property
    def face(self):
        self._layout.validate()
        return self._face

    @property
    def incidences(self):
        self._layout.validate()
        return self._incidences

    @property
    def boundary_id(self):
        face = self.face
        return face.boundary_id if face.at_boundary else None

    @property
    def length(self):
        return self._layout.length(self.face)


class _FaceLayout:
    def __init__(self, tria, include_boundary):
        self.triangulation = tria
        self.backend = _native_backend((2, 2))
        self.native = self.backend._FaceDataLayout(tria._handle)
        self.pieces = []
        self.parent_pieces = {}
        self.cell_sides = {}
        self.offsets = [0]
        for piece_index, (face, rows) in enumerate(self.native.records(include_boundary)):
            physical_index = self.native.face_index(face)
            parents = {physical_index}
            sides = []
            for side_index, (cell_id, local_face, subface, parent) in enumerate(rows):
                incidence = FaceIncidence(
                    cell_id, local_face, subface, 1 if side_index == 0 else -1,
                    self.offsets[-1] + side_index,
                )
                sides.append(incidence)
                self.cell_sides.setdefault((cell_id, local_face), []).append(
                    (piece_index, incidence)
                )
                parents.add(parent)
            self.pieces.append(FacePiece(self.native, piece_index, face, tuple(sides)))
            for parent in parents:
                self.parent_pieces.setdefault(parent, []).append(piece_index)
            self.offsets.append(self.offsets[-1] + len(sides))


class FaceData:
    """Scalar, vector or tensor data on planar physical face pieces or cell sides."""

    def __init__(self, tria, values=None, *, include_boundary=False, association="piece"):
        if not isinstance(tria, Triangulation):
            raise TypeError("FaceData expects a dealii Triangulation")
        if (tria.dim, tria.spacedim) != (2, 2):
            raise NotImplementedError("FaceData is available for planar triangulations")
        if association not in ("piece", "side"):
            raise ValueError("FaceData association must be 'piece' or 'side'")
        self._layout = _FaceLayout(tria, include_boundary)
        self._association = association
        count = self._layout.offsets[-1] if association == "side" else len(self._layout.pieces)
        self._set_values(count, values)

    def _set_values(self, count, values):
        if values is None:
            self._values = np.zeros(count)
            return
        array = np.asarray(values)
        if array.ndim == 0 or array.dtype.kind not in "biuf" or 0 in array.shape[1:]:
            raise ValueError("FaceData values must be real arrays with nonempty value axes")
        if array.shape[0] != count:
            raise ValueError(f"expected {count} FaceData rows for the selected association")
        self._values = np.array(array, dtype=np.float64, copy=True, order="C")

    @property
    def triangulation(self):
        return self._layout.triangulation

    @property
    def association(self):
        return self._association

    @property
    def pieces(self):
        """Return the deterministic physical pieces in storage order."""
        self._layout.native.validate()
        return tuple(self._layout.pieces)

    @property
    def side_offsets(self):
        """Return prefix offsets into side-associated data for every piece."""
        self._layout.native.validate()
        return np.array(self._layout.offsets, dtype=np.intp)

    @property
    def shape(self):
        self._layout.native.validate()
        return self._values.shape

    @property
    def value_shape(self):
        return self.shape[1:]

    def __len__(self):
        return self.shape[0]

    def _related(self, entity, local_face=None):
        layout = self._layout
        backend = layout.backend
        if local_face is not None:
            local_face = index(local_face)
            cell_id = layout.native.cell_id(entity, local_face)
            return layout.cell_sides.get((cell_id, local_face), ())
        if isinstance(entity, backend.InteriorFace):
            return [
                (piece, incidence)
                for piece, incidence in self._related(entity.plus_cell, entity.plus_face)
                if incidence.subface == entity.plus_subface
            ]
        if isinstance(entity, backend.TriangulationFace):
            return [(row, None) for row in layout.parent_pieces.get(
                layout.native.face_index(entity), ()
            )]
        if isinstance(entity, FacePiece):
            if entity._layout is not layout.native:
                raise ValueError("the piece belongs to a different FaceData layout")
            return [(entity.index, None)]
        raise TypeError("expected a face, an interior interface, or a cell and local face")

    def pieces_for(self, entity, local_face=None):
        """Enumerate physical pieces of a face, interface or cell's local face."""
        return tuple(self._layout.pieces[row] for row, _ in self._related(entity, local_face))

    def indices(self, entity, local_face=None, *, subface=None):
        """Return matching rows with an optional coarse subface selection."""
        related = self._related(entity, local_face)
        if subface is not None:
            if local_face is None:
                raise ValueError("select a subface with a cell and local face")
            subface = index(subface)
            related = [(row, side) for row, side in related if side.subface == subface]
        if self.association == "piece":
            return tuple(row for row, _ in related)
        result = []
        for row, incidence in related:
            if incidence is not None and local_face is not None:
                result.append(incidence.index)
            else:
                result.extend(side.index for side in self._layout.pieces[row].incidences)
        return tuple(result)

    def _row(self, key):
        self._layout.native.validate()
        backend = self._layout.backend
        if isinstance(key, tuple):
            if len(key) not in (2, 3):
                raise TypeError("expected a cell, local face and optional subface")
            entity, local_face, *subface = key
            rows = self.indices(entity, local_face, subface=subface[0] if subface else None)
        elif isinstance(key, (FacePiece, backend.TriangulationFace, backend.InteriorFace)):
            rows = self.indices(key)
        else:
            if isinstance(key, (bool, np.bool_)):
                raise TypeError("FaceData expects an integer row or a face selector")
            row = index(key)
            if not 0 <= row < len(self):
                raise IndexError("FaceData row is out of range")
            return row
        if not rows:
            raise KeyError("no selected face row in this FaceData layout")
        if len(rows) != 1:
            raise ValueError("selection spans multiple rows; use indices() or specify a cell side")
        return rows[0]

    def __getitem__(self, key):
        row = self._values[self._row(key)]
        return row.copy() if self.value_shape else row.item()

    def __setitem__(self, key, value):
        array = np.asarray(value)
        if array.shape != self.value_shape or array.dtype.kind not in "biuf":
            raise ValueError(f"a FaceData value must be real with shape {self.value_shape}")
        self._values[self._row(key)] = array

    def __array__(self, dtype=None, copy=None):
        self._layout.native.validate()
        if copy is False:
            raise ValueError("FaceData array conversion requires a copy")
        return np.array(self._values, dtype=dtype, copy=True)

    def _with_values(self, values):
        result = self.__class__.__new__(self.__class__)
        result._layout = self._layout
        result._association = self.association
        result._set_values(len(self), values)
        return result

    def component(self, *indices):
        """Select leading value axes and preserve the original association."""
        if not indices or len(indices) > len(self.value_shape):
            raise ValueError("component selection needs one index per selected value axis")
        selected = tuple(index(i) for i in indices)
        return self._with_values(self._values[(slice(None), *selected)])

    def _wrap_reduction(self, result, axis):
        axes = axis if isinstance(axis, tuple) else (axis,)
        if axis is None or any(index(a) % len(self.shape) == 0 for a in axes):
            return result
        if isinstance(result, np.ndarray) and result.dtype.kind in "iuf":
            return self._with_values(result)
        return result

    def _reduce(self, function, axis, out, **kwargs):
        if out is not None:
            raise TypeError("FaceData reductions do not write to out")
        return self._wrap_reduction(function(np.asarray(self), axis=axis, **kwargs), axis)

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if method != "reduce" or ufunc.signature is not None or len(inputs) != 1:
            return NotImplemented
        axis = kwargs.pop("axis", 0)
        out = kwargs.pop("out", None)
        return self._reduce(ufunc.reduce, axis, out, **kwargs)

    def sum(self, axis=None, dtype=None, out=None, **kwargs):
        """Sum selected axes, retaining association for value-axis reductions."""
        return self._reduce(np.sum, axis, out, dtype=dtype, **kwargs)

    def mean(self, axis=None, dtype=None, out=None, **kwargs):
        """Average selected axes, retaining association for value-axis reductions."""
        return self._reduce(np.mean, axis, out, dtype=dtype, **kwargs)

    def min(self, axis=None, out=None, **kwargs):
        return self._reduce(np.min, axis, out, **kwargs)

    def max(self, axis=None, out=None, **kwargs):
        return self._reduce(np.max, axis, out, **kwargs)
