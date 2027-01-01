"""Compare the bound vector shapes and divergence to a native deal.II oracle."""

from pathlib import Path
import subprocess
import sys

import numpy as np

import _native as native


def check(executable, fixture):
    reference = subprocess.check_output([executable, fixture], text=True).splitlines()
    assert len(reference) == 40
    records = {tuple(map(int, row.split()[:4])): row.split()[4:] for row in reference}
    rule = native._QuadratureRule.named(native._QuadratureKind.QGauss, 3)
    for distorted in (0, 1):
        mesh = native.Triangulation()
        if distorted:
            native._read_ucd(mesh, Path(fixture).read_bytes())
        else:
            mesh.subdivided_hyper_rectangle([2, 1], (0., 0.), (2., 1.))
        for order, width in ((0, 4), (1, 12)):
            element = native.FE_RaviartThomas(order)
            assert element.order == order and element.degree == order + 1
            layout = native.DoFHandler(mesh)
            layout.distribute_dofs(element)
            mapping = native.MappingQ1()
            volume = native._FEValues(mapping, element, rule, native._fe_values_default_flags,
                                      layout, None)
            surface = native._FEFaceValues(mapping, element, rule, native._fe_face_values_default_flags,
                                           layout, None)
            for cell in layout.active_cells():
                for face in (-1, 0, 1, 2, 3):
                    if face < 0:
                        values = volume
                        values.reinit(cell)
                    else:
                        values = surface
                        values.reinit(cell, face)
                    n, *data = records.pop((distorted, order, cell.active_cell_index, face))
                    assert list(cell.dof_indices) == list(map(int, data[:width]))
                    columns = 3 if face < 0 else 5
                    expected = np.asarray(data[width:], dtype=float).reshape(int(n), columns + 3 * width)
                    shapes = expected[:, columns:].reshape(int(n), width, 3)
                    opts = {"atol": 1e-12, "rtol": 0}
                    np.testing.assert_allclose(values.quadrature_points, expected[:, :2], **opts)
                    np.testing.assert_allclose(values.JxW, expected[:, 2], **opts)
                    if face >= 0:
                        np.testing.assert_allclose(values.normal_vectors, expected[:, 3:5], **opts)
                    np.testing.assert_allclose(values.shape_values, shapes[:, :, :2], **opts)
                    np.testing.assert_allclose(values.shape_divergences, shapes[:, :, 2], **opts)
                    np.testing.assert_allclose(values.shape_divergence(0, 0), shapes[0, 0, 2], **opts)
    assert not records


if __name__ == "__main__":
    check(*sys.argv[1:])
