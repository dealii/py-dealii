"""Bind a symbolic cell parameter to a live scalar CellData buffer."""

import numpy as np

from dealii_ufl.cell_data import CellParameter


class _CellDataCoefficient(CellParameter):
    def __init__(self, data):
        if data.value_shape:
            raise ValueError("A UFL cell coefficient requires scalar CellData")
        self._data = data
        super().__init__(data.triangulation.ufl_domain())

    def _assembly_revision(self):
        data = self._data
        data._handle.validate_for(data.triangulation._handle)
        return data._revision

    def snapshot(self):
        """Copy the current values in native active-cell order for one assembly."""
        revision = self._assembly_revision()
        values = np.asarray(self._data)
        if values.shape != (self._data.triangulation.n_active_cells(),):
            raise ValueError("A UFL cell coefficient needs one scalar per active cell")
        if not np.all(np.isfinite(values)):
            raise ValueError("UFL cell coefficient values must be finite")
        return revision, values
