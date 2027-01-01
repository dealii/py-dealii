"""Scalar cellwise data indexed by native material labels."""

from collections.abc import Mapping
from math import isfinite
from numbers import Integral, Real
from threading import Lock

from dealii_ufl.material import MaterialParameter

from .model import Triangulation


class MaterialCoefficient(MaterialParameter):
    """Select a finite scalar from a sparse material table on an owning mesh."""

    def __init__(self, triangulation, values):
        if not isinstance(triangulation, Triangulation):
            raise TypeError("MaterialCoefficient requires a dealii Triangulation")
        self._lock = Lock()
        self._values = self._validated(values)
        self._revision = 0
        super().__init__(triangulation.ufl_domain())

    @staticmethod
    def _validated(values):
        if not isinstance(values, Mapping):
            raise TypeError("Material values must be a mapping from IDs to real scalars")
        table = {}
        for label, value in values.items():
            if isinstance(label, bool) or not isinstance(label, Integral):
                raise TypeError("Material IDs must be integers")
            if not 0 <= label < 2**32 - 1:
                raise ValueError("Material ID is outside the native material ID range")
            if not isinstance(value, Real) or not isfinite(value):
                raise ValueError("Material values must be finite real scalars")
            table[int(label)] = float(value)
        return table

    def snapshot(self):
        """Return the revision and an independent table for one assembly."""
        with self._lock:
            return self._revision, self._values.copy()

    def _assembly_revision(self):
        with self._lock:
            return self._revision

    def assign(self, values):
        """Replace the entire table for future assemblies."""
        table = self._validated(values)
        with self._lock:
            self._values = table
            self._revision += 1
        return self
