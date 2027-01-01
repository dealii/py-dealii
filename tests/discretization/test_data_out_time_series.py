"""Round-trip independent DataOut frames through a portable PVD collection."""

import math
from pathlib import Path, PurePosixPath
import xml.etree.ElementTree as ET

import numpy as np
import pytest

import dealii as d
import dealii.data_out as data_out_module

pytest.importorskip("dealii._native")


def fields(dim=2, degree=1):
    api = d.Dimensions(dim)
    mesh = api.Triangulation()
    api.GridGenerator.hyper_cube(mesh)
    space = api.FunctionSpace(mesh, "Q", degree)
    return api, api.Function(space), api.Function(space)


def collection(path):
    root = ET.parse(path).getroot()
    assert root.get("type") == "Collection"
    return [(float(node.get("timestep")), node.get("file"))
            for node in root.findall("./Collection/DataSet")]


def test_pvd_preserves_close_physical_times_and_portable_paths(tmp_path):
    api, u, v = fields()
    output = tmp_path / "portable output & directory"
    output.mkdir()
    pvd = output / "wave & data.pvd"
    times = (0.1, math.nextafter(0.1, 1.), .125)
    with api.DataOut().time_series(pvd) as series:
        for i, time in enumerate(times):
            u.assign(np.full(u.function_space.n_dofs, i + 1.))
            v.assign(np.full(v.function_space.n_dofs, -i - 2.))
            series.append(time, U=u, V=v)
        assert series.frames == ()
        assert not pvd.exists()

    records = collection(pvd)
    assert tuple(record.time for record in series.frames) == times
    assert tuple(series.frames) == tuple(records)
    for index, (_, filename) in enumerate(records):
        path = PurePosixPath(filename)
        assert not path.is_absolute() and ".." not in path.parts
        assert path.name == f"frame-{index:06d}.vtu"
        tree = ET.parse(output / filename)
        names = {node.get("Name") for node in tree.findall("./UnstructuredGrid/Piece/PointData/DataArray")}
        assert names == {"U", "V"}

    relocated = output.rename(tmp_path / "relocated")
    assert collection(relocated / pvd.name) == records
    assert all((relocated / record.path).is_file() for record in series.frames)


@pytest.mark.parametrize("dim, degree, cell_type", [(2, 2, 70), (3, 1, 12)])
def test_pyvista_reopens_relocated_frames_with_stable_nodal_fields(dim, degree, cell_type, tmp_path):
    pv = pytest.importorskip("pyvista")
    api, u, v = fields(dim, degree)
    output = tmp_path / "original"
    output.mkdir()
    path = output / "wave.pvd"
    times = (0.0, .125, .2)
    with api.DataOut().time_series(path, n_subdivisions=degree) as series:
        for time in times:
            u.assign(np.full(u.function_space.n_dofs, 1. + time))
            v.assign(np.full(v.function_space.n_dofs, 2. - time))
            series.append(time, U=u, V=v)
    u.assign(np.full(u.function_space.n_dofs, 17.))
    v.assign(np.full(v.function_space.n_dofs, 27.))

    relocated = output.rename(tmp_path / "moved")
    reader = pv.get_reader(relocated / path.name)
    np.testing.assert_array_equal(reader.time_values, times)
    for time in times:
        reader.set_active_time_value(time)
        grid = reader.read()[0]
        assert set(grid.point_data) == {"U", "V"}
        np.testing.assert_array_equal(grid.celltypes, [cell_type])
        np.testing.assert_allclose(grid.point_data["U"], 1. + time, atol=1e-7, rtol=0.)
        np.testing.assert_allclose(grid.point_data["V"], 2. - time, atol=1e-7, rtol=0.)


def test_time_and_schema_validation_leave_prior_frames_intact(tmp_path):
    api, u, v = fields()
    with pytest.raises(ValueError, match=r"\.pvd"):
        api.DataOut().time_series(tmp_path / "bad.vtu")
    path = tmp_path / "wave.pvd"
    writer = api.DataOut().time_series(path)
    with pytest.raises(RuntimeError, match="inside"):
        writer.append(0., U=u)

    with writer as series:
        for time in (math.inf, -math.inf, math.nan, 10**400):
            with pytest.raises(ValueError, match="finite"):
                series.append(time, U=u, V=v)
        for time in (True, "0.1"):
            with pytest.raises(TypeError, match="real number"):
                series.append(time, U=u, V=v)
        series.append(0., U=u, V=v)
        for time in (0., -1.):
            with pytest.raises(ValueError, match="strictly increasing"):
                series.append(time, U=u, V=v)
        with pytest.raises(ValueError, match="field names"):
            series.append(.25, U=u, other=v)

        mesh = u.function_space.triangulation
        cell_values = api.CellData(mesh, [3.])
        with pytest.raises(ValueError, match="associations"):
            series.append(.25, U=u, V=cell_values)
        vector = api.Function(api.VectorFunctionSpace(mesh, "Q", 1))
        with pytest.raises(ValueError, match="shapes"):
            series.append(.25, U=vector, V=vector)
        series.append(.25, V=v, U=u)

    assert [time for time, _ in collection(path)] == [0., .25]
    with pytest.raises(RuntimeError, match="only be entered once"):
        with writer:
            pass


def test_failed_write_and_failed_publication_preserve_previous_collection(tmp_path, monkeypatch):
    api, u, v = fields()
    path = tmp_path / "wave.pvd"
    with api.DataOut().time_series(path) as previous:
        previous.append(0., U=u, V=v)
    before = path.read_bytes()
    files = set(tmp_path.rglob("*"))
    replace = data_out_module.os.replace

    def fail_frame(output, destination, **kwargs):
        Path(destination).write_bytes(b"partial frame")
        raise OSError("frame write failed")

    def fail_collection(source, destination):
        if destination == path:
            raise OSError("collection publication failed")
        return replace(source, destination)

    with monkeypatch.context() as patch:
        with pytest.raises(OSError, match="frame write failed"):
            with api.DataOut().time_series(path) as series:
                series.append(0., U=u, V=v)
                patch.setattr(data_out_module.DataOut, "write_vtu", fail_frame)
                series.append(.5, U=u, V=v)
        assert series.frames == ()
        assert path.read_bytes() == before and set(tmp_path.rglob("*")) == files

    with monkeypatch.context() as patch:
        patch.setattr(data_out_module.os, "replace", fail_collection)
        with pytest.raises(OSError, match="collection publication failed"):
            with api.DataOut().time_series(path) as series:
                series.append(0., U=u, V=v)
        assert series.frames == ()
        assert path.read_bytes() == before and set(tmp_path.rglob("*")) == files

    with api.DataOut().time_series(path) as rerun:
        rerun.append(.5, U=u, V=v)
        rerun.append(1., U=u, V=v)
    assert tuple(collection(path)) == rerun.frames
    assert [frame.time for frame in rerun.frames] == [.5, 1.]
    assert all((tmp_path / frame.path).is_file() for frame in (*previous.frames, *rerun.frames))


def test_empty_series_does_not_publish(tmp_path):
    path = tmp_path / "empty.pvd"
    with pytest.raises(ValueError, match="at least one frame"):
        with d.DataOut().time_series(path):
            pass
    assert not list(tmp_path.iterdir())
