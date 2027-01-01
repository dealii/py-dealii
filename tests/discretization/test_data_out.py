"""Check the VTU wire format independently of the deal.II patch implementation."""

import base64
import gc
import importlib
import io
import os
import sys
import weakref
import xml.etree.ElementTree as ET
import zlib

import numpy as np
import pytest

import dealii as d


# Native VTU coordinates and point data use Float32.
ATOL = 3e-7
VTK_LINE, VTK_TRIANGLE, VTK_QUAD, VTK_HEXAHEDRON = 3, 5, 9, 12
VTK_LAGRANGE_TRIANGLE, VTK_LAGRANGE_QUADRILATERAL = 69, 70
VTK_QUAD_NODES = np.array([
    (0, 0), (1, 0), (1, 1), (0, 1), (.5, 0), (1, .5), (.5, 1), (0, .5), (.5, .5),
])


@pytest.fixture
def pyvista():
    if os.environ.get("PY_DEALII_REQUIRE_PYVISTA") == "1":
        return importlib.import_module("pyvista")
    return pytest.importorskip("pyvista")


def read_vtu(path):
    """Read the XML arrays using the VTU inline ASCII or zlib binary format."""
    root = ET.parse(path).getroot()
    assert root.attrib["type"] == "UnstructuredGrid"
    piece = root.find("./UnstructuredGrid/Piece")
    endian = {"LittleEndian": "<", "BigEndian": ">"}[root.attrib["byte_order"]]

    def array(node):
        kind = {"Float32": "f4", "Int32": "i4", "UInt8": "u1"}[node.attrib["type"]]
        dtype = np.dtype(endian + kind)
        if node.attrib["format"] == "ascii":
            values = np.fromstring(node.text, sep=" ", dtype=dtype)
        else:
            assert node.attrib["format"] == "binary"
            assert root.attrib["compressor"] == "vtkZLibDataCompressor"
            header_dtype = np.dtype(endian + {"UInt32": "u4", "UInt64": "u8"}[
                root.get("header_type", "UInt32")
            ])
            text = "".join(node.text.split())
            # VTK encodes the compression header and compressed bytes separately.
            header_chars = 4 * ((4 * header_dtype.itemsize + 2) // 3)
            blocks, size, last_size, compressed_size = np.frombuffer(
                base64.b64decode(text[:header_chars]), dtype=header_dtype
            )
            payload = base64.b64decode(text[header_chars:])
            assert blocks == 1 and len(payload) == compressed_size
            unpacked = zlib.decompress(payload)
            assert len(unpacked) == last_size <= size
            values = np.frombuffer(unpacked, dtype=dtype)
        components = int(node.get("NumberOfComponents", "1"))
        return values.reshape(-1, components) if components > 1 else values

    cells = {node.attrib["Name"]: array(node) for node in piece.findall("Cells/DataArray")}
    fields = {node.attrib["Name"]: array(node) for node in piece.findall("PointData/DataArray")}
    points = array(piece.find("Points/DataArray"))
    assert not piece.findall("CellData/DataArray")
    assert len(points) == int(piece.attrib["NumberOfPoints"])
    assert len(cells["types"]) == int(piece.attrib["NumberOfCells"])
    assert all(len(values) == len(points) for values in fields.values())
    assert points.dtype.kind == "f" and points.dtype.itemsize == 4
    return points, cells, fields


def make_mesh(triangle, nx):
    tria = d.Triangulation()
    generate = (
        d.GridGenerator.subdivided_hyper_rectangle_with_simplices if triangle
        else d.GridGenerator.subdivided_hyper_rectangle
    )
    generate(tria, [nx, 1], (0., 0.), (1., 1.))
    return tria


def lagrange_weights(triangle, degree, x, y):
    """Evaluate the VTK basis independently at a non-nodal reference point."""
    if triangle:
        v = np.array([1 - x - y, x, y])
        if degree == 1:
            return v
        return np.concatenate((v * (2 * v - 1), 4 * v * np.roll(v, -1)))
    if degree == 1:
        return np.array([(1 - x) * (1 - y), x * (1 - y), x * y, (1 - x) * y])

    def quadratic(t):
        return np.array([(1 - t) * (1 - 2 * t), 4 * t * (1 - t), t * (2 * t - 1)])

    ix, iy = (2 * VTK_QUAD_NODES).astype(int).T
    return quadratic(x)[ix] * quadratic(y)[iy]


def check_topology(tria, triangle, degree, points, cells):
    kind, count = {
        (True, 1): (VTK_TRIANGLE, 3),
        (True, 2): (VTK_LAGRANGE_TRIANGLE, 6),
        (False, 1): (VTK_QUAD, 4),
        (False, 2): (VTK_LAGRANGE_QUADRILATERAL, 9),
    }[triangle, degree]
    n_cells = tria.n_active_cells()
    np.testing.assert_array_equal(cells["types"], np.full(n_cells, kind))
    np.testing.assert_array_equal(cells["offsets"], count * np.arange(1, n_cells + 1))
    # Every active-cell patch owns its nodes, even on adjacent cells.
    np.testing.assert_array_equal(np.sort(cells["connectivity"]), np.arange(count * n_cells))
    np.testing.assert_array_equal(points[:, 2], 0)
    connectivity = cells["connectivity"].reshape(n_cells, count)
    for cell, indices in zip(tria.active_cells(), connectivity):
        vertices = np.asarray(cell.vertices)
        if not triangle:
            vertices = vertices[[0, 1, 3, 2]]
        expected = vertices
        if degree == 2:
            expected = np.concatenate((expected, (vertices + np.roll(vertices, -1, axis=0)) / 2))
            if not triangle:
                expected = np.vstack((expected, vertices.mean(axis=0)))
        np.testing.assert_allclose(points[indices, :2], expected, atol=ATOL, rtol=0)
        yield indices, vertices


def check_fields(path, space, triangle, degree, formulas):
    points, cells, fields = read_vtu(path)
    assert set(fields) == set(formulas)
    for name, formula in formulas.items():
        np.testing.assert_allclose(fields[name], formula(*points[:, :2].T), atol=ATOL, rtol=0)
    for indices, vertices in check_topology(space.triangulation, triangle, degree, points, cells):
        for x, y in ((.23, .31), (.37, .12)):
            weights = lagrange_weights(triangle, degree, x, y)
            xy = lagrange_weights(triangle, 1, x, y) @ vertices
            np.testing.assert_allclose(weights @ points[indices, :2], xy, atol=ATOL, rtol=0)
            for name, formula in formulas.items():
                np.testing.assert_allclose(
                    weights @ fields[name][indices], formula(*xy), atol=ATOL, rtol=0
                )
    return points, cells, fields


def check_entry_points(tmp_path, space, fields, **build_options):
    pair = space.triangulation.dim, space.triangulation.spacedim
    ctx = d.Dimensions(*pair)
    explicit = ctx.DataOut()
    explicit.attach_dof_handler(space.dof_handler)
    for name, u in fields.items():
        explicit.add_data_vector(u, name)
    explicit.build_patches(**build_options)
    paths = [tmp_path / f"field-{i}.vtu" for i in range(3)]
    assert explicit.write_vtu(str(paths[0])) is None
    assert ctx.DataOut(**fields).write_vtu(paths[1]) is None
    assert ctx.write_vtu(paths[2], **fields) is None
    points, cells, values = read_vtu(paths[0])
    for path in paths[1:]:
        other_points, other_cells, other_values = read_vtu(path)
        np.testing.assert_array_equal(points, other_points)
        assert cells.keys() == other_cells.keys()
        assert values.keys() == other_values.keys()
        for name in cells:
            np.testing.assert_array_equal(cells[name], other_cells[name])
        for name in values:
            np.testing.assert_array_equal(values[name], other_values[name])
    return paths[0]


@pytest.mark.parametrize("triangle,degree,nx", [
    (False, 1, 2), (True, 1, 2), (False, 2, 1), (False, 2, 2), (True, 2, 1), (True, 2, 2),
])
def test_vtu_connectivity_and_polynomial_interpolation(tmp_path, triangle, degree, nx):
    tria = make_mesh(triangle, nx)
    space = d.FunctionSpace(tria, "Lagrange", degree)
    if nx > 1:
        # Attach all Functions after permuting the DoFs to ensure the output
        # cell traversal and local sample ordering are independent of numbering.
        dh = space.dof_handler
        d.DoFRenumbering.Cuthill_McKee(dh)
        space = d.FunctionSpace(tria, dh.finite_element, dh)
    support = d.DoFTools.map_dofs_to_support_points(space.dof_handler)
    formulas = {"linear": lambda x, y: 1.5 + x - 2 * y}
    if degree == 2:
        formulas["edge"] = lambda x, y: x * (1 - x)
        if not triangle:
            formulas["center_mode"] = lambda x, y: 16 * x * (1 - x) * y * (1 - y)
    fields = {name: d.Function(space).assign(formula(*support.T))
              for name, formula in formulas.items()}
    options = {"n_subdivisions": degree}
    if not triangle:
        options["mapping"] = d.MappingQ1()
    path = check_entry_points(tmp_path, space, fields, **options)
    _, cells, values = check_fields(path, space, triangle, degree, formulas)

    if degree == 2 and nx == 1:
        n_nodes = 6 if triangle else 9
        ordered = values["edge"][cells["connectivity"]].reshape(-1, n_nodes)
        # Each fixture lies on a unit reference cell or its affine image.
        # Vertices alone would erase this quadratic completely.
        n_vertices = 3 if triangle else 4
        np.testing.assert_array_equal(ordered[:, :n_vertices], 0)
        assert np.all(ordered[:, n_vertices:].max(axis=1) == .25)
        if not triangle:
            center_mode = values["center_mode"][cells["connectivity"]]
            np.testing.assert_array_equal(center_mode, [0] * 8 + [1])


def test_vector_fields_have_one_named_array_each(tmp_path):
    tria = make_mesh(False, 2)
    space = d.VectorFunctionSpace(tria, "Q", 2)
    support = d.DoFTools.map_dofs_to_support_points(space.dof_handler)
    components = np.empty(space.n_dofs, dtype=int)
    for cell in space.active_cells():
        # FESystem interleaves the two identical scalar bases locally.
        components[cell.dof_indices[::2]] = 0
        components[cell.dof_indices[1::2]] = 1

    def velocity(x, y):
        return np.stack((x * (1 - x), 1 + x - y, np.zeros_like(x)), axis=-1)

    def displacement(x, y):
        return np.stack((2 * y, -1 - x * y, np.zeros_like(x)), axis=-1)

    formulas = {"velocity": velocity, "displacement": displacement}
    fields = {name: d.Function(space).assign(formula(*support.T)[np.arange(space.n_dofs), components])
              for name, formula in formulas.items()}
    path = check_entry_points(tmp_path, space, fields)
    check_fields(path, space, False, 2, formulas)


def test_rebuilding_patches_after_vertex_edit_samples_new_positions(tmp_path):
    mesh = make_mesh(False, 1)
    field = d.Function(d.FunctionSpace(mesh, "Q", 1))
    out = d.DataOut(solution=field)
    path = tmp_path / "mesh_motion.vtu"
    out.build_patches()
    out.write_vtu(path)
    original = read_vtu(path)[0]

    with mesh.edit_vertices() as coordinates:
        coordinates += [2., 1.]
    out.write_vtu(path)
    np.testing.assert_array_equal(read_vtu(path)[0], original)
    out.build_patches()
    out.write_vtu(path)
    np.testing.assert_allclose(read_vtu(path)[0], original + [2., 1., 0.], atol=ATOL)


def test_build_captures_values_and_unbuilt_output_resamples(tmp_path):
    space = d.FunctionSpace(make_mesh(False, 1), "Q", 2)
    field = d.Function(space).assign(np.ones(space.n_dofs))
    explicit = d.DataOut(solution=field)
    explicit.build_patches()
    compact = d.DataOut(solution=field)
    field.assign(np.full(space.n_dofs, 2.0))
    path = tmp_path / "snapshot.vtu"

    explicit.write_vtu(path)
    np.testing.assert_array_equal(read_vtu(path)[2]["solution"], 1)
    compact.write_vtu(path)
    np.testing.assert_array_equal(read_vtu(path)[2]["solution"], 2)

    field.assign(np.full(space.n_dofs, 3.0))
    explicit.build_patches(n_subdivisions=2, mapping=d.MappingQ1())
    compact.write_vtu(path)
    np.testing.assert_array_equal(read_vtu(path)[2]["solution"], 3)
    del compact, field, space
    explicit.write_vtu(path)
    np.testing.assert_array_equal(read_vtu(path)[2]["solution"], 3)


@pytest.mark.parametrize("change", ["refine", "redistribute", "renumber"])
def test_stale_output_is_rejected(tmp_path, change):
    tria = make_mesh(False, 2)
    space = d.FunctionSpace(tria, "Q", 2)
    field = d.Function(space)
    out = d.DataOut(solution=field)
    out.build_patches()
    if change == "refine":
        tria.refine_global(1)
    elif change == "redistribute":
        space.dof_handler.distribute_dofs(space.finite_element)
    else:
        d.DoFRenumbering.Cuthill_McKee(space.dof_handler)
    with pytest.raises(ValueError, match="stale"):
        out.build_patches()
    with pytest.raises(ValueError, match="stale"):
        out.write_vtu(tmp_path / "stale.vtu")
    with pytest.raises(ValueError, match="stale"):
        d.DataOut(solution=field)


def test_validation_and_atomic_replace(tmp_path, monkeypatch):
    assert d.Dimensions(2).DataOut is d.DataOut
    assert d.Dimensions(2).write_vtu is d.write_vtu
    tria = make_mesh(False, 1)
    space = d.FunctionSpace(tria, "Q", 2)
    field = d.Function(space)
    out = d.DataOut()
    with pytest.raises(ValueError, match="distribute"):
        out.attach_dof_handler(d.DoFHandler(tria))
    with pytest.raises(ValueError, match="at least one Function"):
        out.build_patches()
    for name in ("", "with spaces", 'bad"name', "bad&name", "a.b", "a-b"):
        with pytest.raises(ValueError, match="field names"):
            out.add_data_vector(field, name)
    with pytest.raises(TypeError, match="Function"):
        out.add_data_vector(field.snapshot()[1], "raw_vector")

    out.attach_dof_handler(space.dof_handler)
    out.add_data_vector(field, "solution")
    for other in (tria, make_mesh(False, 1)):
        foreign = d.Function(d.FunctionSpace(other, "Q", 2))
        with pytest.raises(ValueError, match="different DoF handler"):
            out.add_data_vector(foreign, "other")
    with pytest.raises(ValueError, match="already registered"):
        out.add_data_vector(field, "solution")
    with pytest.raises(ValueError, match="n_subdivisions=2"):
        out.build_patches(n_subdivisions=1)
    with pytest.raises(ValueError, match="preserve the field order"):
        out.build_patches(n_subdivisions=3)
    with pytest.raises(TypeError, match="integer"):
        out.build_patches(n_subdivisions=True)
    with pytest.raises(TypeError, match="Mapping"):
        out.build_patches(mapping=object())
    triangle = d.DataOut(p=d.Function(d.FunctionSpace(make_mesh(True, 1), "P", 2)))
    with pytest.raises(ValueError, match="mapping.*reference cell"):
        triangle.build_patches(mapping=d.MappingQ1())

    path = tmp_path / "solution.vtu"
    out.build_patches()
    out.write_vtu(path)
    original = path.read_bytes()
    with field.edit():
        with pytest.raises(RuntimeError, match="being edited"):
            out.build_patches()
        with pytest.raises(RuntimeError, match="being edited"):
            out.write_vtu(path)
    with pytest.raises(FileNotFoundError):
        out.write_vtu(tmp_path / "missing" / "solution.vtu")
    with pytest.raises(IsADirectoryError):
        out.write_vtu(tmp_path)

    class FailedWrite:
        def write_vtu(self, temporary):
            temporary.write_bytes(b"partial output")
            raise RuntimeError("simulated write failure")

    monkeypatch.setattr(out, "_patches_for_output", lambda invalid: FailedWrite())
    with pytest.raises(OSError, match=r"Could not write VTU.*solution.vtu"):
        out.write_vtu(path)
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def check_pyvista_grid(grid, reference):
    np.testing.assert_array_equal(grid.celltypes, reference.celltypes)
    np.testing.assert_array_equal(grid.cell_connectivity, reference.cell_connectivity)
    np.testing.assert_array_equal(grid.offset, reference.offset)
    np.testing.assert_allclose(grid.points, reference.points, atol=ATOL, rtol=0)
    assert set(grid.point_data) == set(reference.point_data)
    assert set(grid.cell_data) == set(reference.cell_data)
    for name in reference.point_data:
        np.testing.assert_allclose(grid.point_data[name], reference.point_data[name], atol=ATOL, rtol=0)
    for name in reference.cell_data:
        np.testing.assert_array_equal(grid.cell_data[name], reference.cell_data[name])


def check_mixed_grid(grid, tria, triangle, degree, sentinels, solution):
    assert set(grid.point_data) == {"solution"}
    assert set(grid.cell_data) == {"error"}
    assert grid.n_cells == tria.n_active_cells()
    samples = grid.point_data["solution"]
    errors = grid.cell_data["error"]
    assert np.isfinite(samples).all() and np.isfinite(errors).all()
    expected = solution(*grid.points[:, :2].T)
    np.testing.assert_allclose(samples, expected, atol=ATOL, rtol=0)
    np.testing.assert_allclose(grid.get_data_range("solution"), (expected.min(), expected.max()),
                               atol=ATOL, rtol=0)
    assert grid.get_data_range("error", preference="cell") == (sentinels.min(), sentinels.max())
    topology = {"types": grid.celltypes, "offsets": grid.offset[1:],
                "connectivity": grid.cell_connectivity}
    for row, (cell, _) in enumerate(zip(
        tria.active_cells(), check_topology(tria, triangle, degree, grid.points, topology)
    )):
        assert errors[row] == sentinels[cell.active_cell_index]


@pytest.mark.parametrize(("triangle", "degree"), [(False, 1), (True, 2), (True, 1)])
def test_mixed_vtu_on_fixed_mesh(tmp_path, pyvista, triangle, degree):
    tria = d.Triangulation()
    subdivisions = [2, 3]
    if triangle:
        d.GridGenerator.subdivided_hyper_rectangle_with_simplices(
            tria, subdivisions, (0., 0.), (1., 1.)
        )
    else:
        d.GridGenerator.subdivided_hyper_rectangle(tria, subdivisions, (0., 0.), (1., 1.))
    space = d.FunctionSpace(tria, "Lagrange", degree)
    support = d.DoFTools.map_dofs_to_support_points(space.dof_handler)

    def affine(x, y):
        return 1 + x - 2 * y

    # This P1 mesh has 12 vertices and 12 active triangles. Classification
    # must come from the registered type even when the vector lengths agree.
    if triangle and degree == 1:
        assert space.n_dofs == tria.n_active_cells() == 12
    field = d.Function(space).assign(affine(*support.T))
    sentinels = 2.0**30 + np.arange(tria.n_active_cells()) / 8
    eta = d.CellData(tria, sentinels)
    out = d.DataOut(error=eta, solution=field)
    grid = out.to_pyvista()
    path = tmp_path / "fixed.vtu"
    d.write_vtu(path, error=eta, solution=field)
    reference = pyvista.read(path)
    check_pyvista_grid(grid, reference)
    check_mixed_grid(reference, tria, triangle, degree, sentinels, affine)


def test_mixed_q2_vtu_before_each_adaptation(tmp_path, pyvista):
    tria = make_mesh(False, 2)
    next(iter(tria.active_cells())).set_refine_flag()
    tria.execute_coarsening_and_refinement()
    old_error = None
    written = []
    for cycle in range(2):
        space = d.FunctionSpace(tria, "Q", 2)
        dh = space.dof_handler
        mapping = d.MappingQ1()
        support = d.DoFTools.map_dofs_to_support_points(dh, mapping=mapping)

        def exact(x, y):
            return 1 + 2 * x - y + cycle

        constraints = d.AffineConstraints()
        d.DoFTools.make_hanging_node_constraints(dh, constraints)
        constraints.close()
        constrained = np.array([constraints.is_constrained(i) for i in range(space.n_dofs)])
        assert constrained.any()
        values = exact(*support.T)
        values[constrained] = 50
        raw = d.Function(space).assign(values)
        solution = d.Function(space).assign(raw)
        constraints.distribute(solution)
        if old_error is not None:
            with pytest.raises(ValueError, match="stale CellData"):
                d.DataOut(solution=solution, error=old_error)

        sentinels = 10.0 * cycle + np.arange(tria.n_active_cells()) / 8
        eta = d.CellData(tria, sentinels)
        out = d.DataOut()
        out.attach_dof_handler(dh)
        out.add_data_vector(solution, "solution")
        out.add_data_vector(eta, "error")
        out.build_patches(n_subdivisions=2, mapping=mapping)
        grid = out.to_pyvista()
        path = tmp_path / f"solution-{cycle}.vtu"
        out.write_vtu(str(path))
        reference = pyvista.read(path)
        check_pyvista_grid(grid, reference)
        check_mixed_grid(reference, tria, False, 2, sentinels, exact)
        np.testing.assert_array_equal(raw.snapshot()[1], values)
        np.testing.assert_allclose(solution.snapshot()[1], exact(*support.T), atol=1e-14, rtol=0)
        written.append((path, grid))

        max(tria.active_cells(), key=lambda cell: cell.level).set_refine_flag()
        tria.execute_coarsening_and_refinement()
        old_error = eta
        with pytest.raises(ValueError, match="stale"):
            out.write_vtu(path)

    assert written[0][1].n_cells < written[1][1].n_cells
    for path, grid in written:
        check_pyvista_grid(grid, pyvista.read(path))


def test_cell_field_validation_and_snapshot_without_pyvista(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "pyvista", None)
    tria = make_mesh(False, 2)
    space = d.FunctionSpace(tria, "Q", 2)
    solution = d.Function(space)
    eta = d.CellData(tria, [1.25, 2.5])
    other_tria = make_mesh(False, 2)
    other = d.CellData(other_tria, [0., 0.])
    assert len(other) == len(eta)
    for fields in ({"solution": solution, "error": other}, {"error": other, "solution": solution}):
        with pytest.raises(ValueError, match="CellData belongs to a different triangulation"):
            d.DataOut(**fields)

    out = d.DataOut(solution=solution, error=eta, cell_id=d.CellData(tria, [0, 1]))
    with pytest.raises(ValueError, match="already registered"):
        out.add_data_vector(eta, "solution")
    with pytest.raises(ValueError, match="already registered"):
        out.add_data_vector(solution, "error")
    with pytest.raises(ValueError, match="field names"):
        out.add_data_vector(eta, "<error>")
    out.build_patches()
    eta[0] = 3.75
    path = tmp_path / "mixed.vtu"

    def read_cell_fields():
        piece = ET.parse(path).find("./UnstructuredGrid/Piece")
        assert [node.get("Name") for node in piece.findall("PointData/DataArray")] == ["solution"]
        return {node.get("Name"): np.fromstring(node.text, sep=" ")
                for node in piece.findall("CellData/DataArray")}

    out.write_vtu(path)
    arrays = read_cell_fields()
    assert set(arrays) == {"error", "cell_id"}
    np.testing.assert_array_equal(arrays["error"], [1.25, 2.5])
    np.testing.assert_array_equal(arrays["cell_id"], [0, 1])
    d.write_vtu(path, solution=solution, error=eta)
    np.testing.assert_array_equal(read_cell_fields()["error"], [3.75, 2.5])
    with pytest.raises(FileNotFoundError):
        out.write_vtu(tmp_path / "missing" / "mixed.vtu")


@pytest.mark.parametrize("triangle", [False, True])
@pytest.mark.parametrize("degree", [1, 2])
def test_pyvista_matches_native_vtu(tmp_path, monkeypatch, pyvista, triangle, degree):
    tria = make_mesh(triangle, 2)
    dh = d.FunctionSpace(tria, "Lagrange", degree).dof_handler
    permutation = d.DoFRenumbering.Cuthill_McKee(dh)
    assert np.any(permutation != np.arange(dh.n_dofs()))
    space = d.FunctionSpace(tria, dh.finite_element, dh)
    support = d.DoFTools.map_dofs_to_support_points(space.dof_handler)
    formulas = {"solution": lambda x, y: 1 + x - 2 * y}
    if degree == 2:
        formulas["edge_mode"] = lambda x, y: x * (1 - x)
    fields = {name: d.Function(space).assign(formula(*support.T))
              for name, formula in formulas.items()}
    explicit = d.Dimensions(2).DataOut()
    explicit.attach_dof_handler(dh)
    for name, field in fields.items():
        explicit.add_data_vector(field, name)
    explicit.build_patches(n_subdivisions=degree)

    path = tmp_path / "native.vtu"
    explicit.write_vtu(path)
    reference = pyvista.read(path)
    points, cells, values = check_fields(path, space, triangle, degree, formulas)
    np.testing.assert_array_equal(reference.celltypes, cells["types"])
    np.testing.assert_array_equal(reference.cell_connectivity, cells["connectivity"])
    np.testing.assert_array_equal(reference.offset, np.r_[0, cells["offsets"]])
    np.testing.assert_array_equal(reference.points, points)
    for name in formulas:
        np.testing.assert_array_equal(reference.point_data[name], values[name])

    def unexpected_io(*args, **kwargs):
        pytest.fail("to_pyvista() attempted a filesystem round trip")

    patch_type = type(explicit._patches_for_output("raise"))

    # Import the optional dependency and read the reference before blocking I/O.
    # Also intercept the native writer in case it is called directly.
    with monkeypatch.context() as blocked:
        blocked.setattr("builtins.open", unexpected_io)
        blocked.setattr(io, "open", unexpected_io)
        blocked.setattr(os, "open", unexpected_io)
        blocked.setattr("dealii.data_out.TemporaryDirectory", unexpected_io)
        blocked.setattr(pyvista, "read", unexpected_io)
        blocked.setattr(patch_type, "write_vtu", unexpected_io)
        for out in (explicit, d.DataOut(**fields)):
            grid = out.to_pyvista()
            assert isinstance(grid, pyvista.UnstructuredGrid)
            check_pyvista_grid(grid, reference)


@pytest.mark.parametrize("mixed", [False, True])
def test_pyvista_preserves_mapped_points_and_vector_components(tmp_path, pyvista, mixed):
    tria = d.Triangulation()
    d.GridGenerator.hyper_ball(tria, (0.25, -0.5), 1.0)
    space = d.VectorFunctionSpace(tria, "Q", 2)
    mapping = d.MappingQ1()
    support = d.DoFTools.map_dofs_to_support_points(space.dof_handler, mapping=mapping)
    components = np.empty(space.n_dofs, dtype=int)
    for cell in space.active_cells():
        components[cell.dof_indices[::2]] = 0
        components[cell.dof_indices[1::2]] = 1

    def velocity(x, y):
        return np.stack((x * (1 - x), 1 + x - y, np.zeros_like(x)), axis=-1)

    field = d.Function(space).assign(velocity(*support.T)[np.arange(space.n_dofs), components])
    out = d.DataOut(velocity=field)
    if mixed:
        sentinels = np.arange(tria.n_active_cells(), dtype=float)
        out.add_data_vector(d.CellData(tria, sentinels), "error")
    out.build_patches(mapping=mapping)
    path = tmp_path / "mapped.vtu"
    out.write_vtu(path)
    grid = out.to_pyvista()
    check_pyvista_grid(grid, pyvista.read(path))
    if mixed:
        assert set(grid.point_data) == {"velocity"}
        assert set(grid.cell_data) == {"error"}
        np.testing.assert_array_equal(grid.cell_data["error"], sentinels)
        grid.cell_data["error"][0] = -1
        np.testing.assert_array_equal(out.to_pyvista().cell_data["error"], sentinels)
    else:
        check_fields(path, space, False, 2, {"velocity": velocity})
    np.testing.assert_allclose(grid.point_data["velocity"], velocity(*grid.points[:, :2].T),
                               atol=ATOL, rtol=0)


@pytest.mark.parametrize("dim", [1, 3])
@pytest.mark.parametrize("degree", [1, 2])
def test_pyvista_in_other_dimension_contexts(tmp_path, pyvista, dim, degree):
    ctx = d.Dimensions(dim)
    tria = ctx.Triangulation()
    ctx.GridGenerator.subdivided_hyper_rectangle(
        tria, [2] + [1] * (dim - 1), (0.,) * dim, (1.,) * dim
    )
    space = ctx.FunctionSpace(tria, "Q", degree)
    points = ctx.DoFTools.map_dofs_to_support_points(space.dof_handler)
    field = ctx.Function(space).assign(points[:, 0] ** degree)
    out = ctx.DataOut(solution=field)
    path = tmp_path / "tensor.vtu"
    out.write_vtu(path)
    grid = out.to_pyvista()
    check_pyvista_grid(grid, pyvista.read(path))
    expected_type = {
        (1, 1): pyvista.CellType.LINE,
        (1, 2): pyvista.CellType.LAGRANGE_CURVE,
        (3, 1): pyvista.CellType.HEXAHEDRON,
        (3, 2): pyvista.CellType.LAGRANGE_HEXAHEDRON,
    }[dim, degree]
    np.testing.assert_array_equal(grid.celltypes, [expected_type] * 2)
    np.testing.assert_array_equal(np.diff(grid.offset), [(degree + 1) ** dim] * 2)


def test_pyvista_keeps_distinct_cell_samples_at_a_hanging_node(tmp_path, pyvista):
    tria = make_mesh(False, 2)
    next(iter(tria.active_cells())).set_refine_flag()
    tria.execute_coarsening_and_refinement()
    space = d.FunctionSpace(tria, "Q", 2)
    support = d.DoFTools.map_dofs_to_support_points(space.dof_handler)
    # Deliberately leave the hanging DoF unconstrained so that coarse and
    # fine cells supply different values at the same interface coordinate.
    values = np.arange(space.n_dofs, dtype=float)
    field = d.Function(space).assign(values)
    out = d.DataOut(solution=field)
    grid = out.to_pyvista()
    path = tmp_path / "hanging.vtu"
    out.write_vtu(path)
    check_pyvista_grid(grid, pyvista.read(path))
    np.testing.assert_array_equal(np.sort(grid.cell_connectivity), np.arange(grid.n_points))
    probes = np.all(grid.points == [0.5, 0.5, 0.0], axis=1)
    expected = values[np.all(support == [0.5, 0.5], axis=1)]
    assert probes.sum() == 3 and expected.size == 2
    np.testing.assert_array_equal(np.unique(grid.point_data["solution"][probes]), expected)


def test_pyvista_grid_survives_source_updates_and_destruction(pyvista):
    tria = make_mesh(False, 2)
    space = d.FunctionSpace(tria, "Q", 2)
    field = d.Function(space).assign(np.ones(space.n_dofs))
    explicit = d.DataOut(solution=field)
    explicit.build_patches()
    compact = d.DataOut(solution=field)
    grid = explicit.to_pyvista()
    changed = explicit.to_pyvista()
    points = grid.points.copy()
    cells = grid.cell_connectivity.copy()
    changed.points[0] = 17
    changed.point_data["solution"][0] = -3
    changed.cell_connectivity[0] = changed.cell_connectivity[1]
    np.testing.assert_array_equal(field.snapshot()[1], 1)
    check_pyvista_grid(grid, explicit.to_pyvista())

    field.assign(np.full(space.n_dofs, 2.0))
    np.testing.assert_array_equal(explicit.to_pyvista().point_data["solution"], 1)
    np.testing.assert_array_equal(compact.to_pyvista().point_data["solution"], 2)
    explicit.build_patches()
    np.testing.assert_array_equal(explicit.to_pyvista().point_data["solution"], 2)
    with field.edit():
        for out in (explicit, compact):
            with pytest.raises(RuntimeError, match="being edited"):
                out.to_pyvista()
    tria.refine_global(1)
    for out in (explicit, compact):
        with pytest.raises(ValueError, match="stale"):
            out.to_pyvista()
    source_refs = (weakref.ref(tria), weakref.ref(field), weakref.ref(explicit))
    del out, explicit, compact, field, space, tria
    gc.collect()
    assert all(ref() is None for ref in source_refs)
    np.testing.assert_array_equal(grid.points, points)
    np.testing.assert_array_equal(grid.cell_connectivity, cells)
    np.testing.assert_array_equal(grid.point_data["solution"], 1)


def test_to_pyvista_reports_missing_optional_dependency(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "pyvista", None)
    space = d.FunctionSpace(make_mesh(False, 1), "Q", 1)
    out = d.DataOut(solution=d.Function(space))
    with pytest.raises(ImportError, match=r"DataOut.to_pyvista\(\).*pip install pyvista"):
        out.to_pyvista()
    path = tmp_path / "without-pyvista.vtu"
    out.build_patches()
    out.write_vtu(path)
    np.testing.assert_array_equal(read_vtu(path)[2]["solution"], 0)


def test_hexahedral_q1_uses_linear_cells(tmp_path):
    from dealii import _native

    if _native._for_dimensions(3, 3) is None:
        pytest.skip("requires the hexahedral runtime from #41")
    ctx = d.Dimensions(3)
    tria = ctx.Triangulation()
    ctx.GridGenerator.subdivided_hyper_rectangle(tria, [2, 1, 1], (0.,) * 3, (1.,) * 3)
    space = ctx.FunctionSpace(tria, "Q", 1)
    support = ctx.DoFTools.map_dofs_to_support_points(space.dof_handler)

    def affine(x, y, z):
        return 1 + x - y + 2 * z

    field = ctx.Function(space).assign(affine(*support.T))
    with pytest.raises(ValueError, match=r"expects dimensions \(2, 2\), got \(3, 3\)"):
        d.DataOut(solution=field)
    path = check_entry_points(tmp_path, space, {"solution": field})
    points, cells, fields = read_vtu(path)
    np.testing.assert_array_equal(cells["types"], [VTK_HEXAHEDRON] * 2)
    np.testing.assert_array_equal(cells["offsets"], [8, 16])
    np.testing.assert_array_equal(np.sort(cells["connectivity"]), np.arange(16))
    corners = np.array([
        (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
        (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1),
    ])
    for ix, indices in enumerate(cells["connectivity"].reshape(2, 8)):
        expected = (corners + [ix, 0, 0]) / [2, 1, 1]
        np.testing.assert_allclose(points[indices], expected, atol=ATOL, rtol=0)
    np.testing.assert_allclose(fields["solution"], affine(*points.T), atol=ATOL, rtol=0)


def test_interval_q1_uses_linear_cells(tmp_path):
    from dealii import _native

    if _native._for_dimensions(1, 1) is None:
        pytest.skip("requires the interval runtime from #40")
    ctx = d.Dimensions(1)
    tria = ctx.Triangulation()
    ctx.GridGenerator.subdivided_hyper_rectangle(tria, [2], (0.,), (1.,))
    space = ctx.FunctionSpace(tria, "Q", 1)
    support = ctx.DoFTools.map_dofs_to_support_points(space.dof_handler)
    field = ctx.Function(space).assign(1 + 2 * support[:, 0])
    path = check_entry_points(tmp_path, space, {"solution": field})
    points, cells, fields = read_vtu(path)
    np.testing.assert_array_equal(cells["types"], [VTK_LINE] * 2)
    np.testing.assert_array_equal(cells["offsets"], [2, 4])
    np.testing.assert_array_equal(np.sort(cells["connectivity"]), np.arange(4))
    np.testing.assert_array_equal(points[cells["connectivity"], 0], [0, .5, .5, 1])
    np.testing.assert_array_equal(points[:, 1:], 0)
    np.testing.assert_allclose(fields["solution"], 1 + 2 * points[:, 0], atol=ATOL, rtol=0)


@pytest.fixture
def tilted_surface_field():
    ctx = d.Dimensions(2, 3)
    tria = ctx.Triangulation()
    ctx.GridGenerator.parallelogram(tria, (0., 0., 0.), (1., 0., 1.), (0., 1., 0.))
    space = ctx.FunctionSpace(tria, "Q", 1)
    x, y, _ = ctx.DoFTools.map_dofs_to_support_points(space.dof_handler).T
    return ctx, space, ctx.Function(space).assign(1 + x + y)


def test_surface_q1_uses_ambient_vtu_coordinates(tmp_path, tilted_surface_field):
    _, space, field = tilted_surface_field
    points, cells, fields = read_vtu(check_entry_points(tmp_path, space, {"solution": field}))
    np.testing.assert_array_equal(cells["types"], [VTK_QUAD])
    np.testing.assert_array_equal(cells["offsets"], [4])
    expected = [[0., 0., 0.], [1., 0., 1.], [1., 1., 1.], [0., 1., 0.]]
    np.testing.assert_array_equal(points[cells["connectivity"]], expected)
    assert set(fields) == {"solution"}
    np.testing.assert_array_equal(fields["solution"], 1 + points[:, 0] + points[:, 1])


def test_surface_q1_pyvista_matches_vtu(tmp_path, tilted_surface_field, pyvista):
    ctx, _, field = tilted_surface_field
    out = ctx.DataOut(solution=field)
    path = tmp_path / "surface.vtu"
    out.write_vtu(path)
    saved = pyvista.read(path)
    memory = out.to_pyvista()
    for array in ("points", "offset", "celltypes", "cell_connectivity"):
        np.testing.assert_array_equal(getattr(memory, array), getattr(saved, array))
    np.testing.assert_array_equal(memory.point_data["solution"], saved.point_data["solution"])


def curved_disk_field():
    mesh = d.Triangulation()
    d.GridGenerator.hyper_ball(mesh)
    space = d.FunctionSpace(mesh, "Q", 1)
    support = d.DoFTools.map_dofs_to_support_points(space.dof_handler)
    return d.Function(space).assign(1 + support[:, 0] - 2 * support[:, 1])


@pytest.mark.parametrize("degree,subdivisions", [(2, None), (3, None), (2, 4)])
def test_curved_disk_patches_match_native_samples(tmp_path, degree, subdivisions):
    field = curved_disk_field()
    before = field.snapshot()
    space = field.function_space
    mapping = d.MappingQ(degree)
    output = d.DataOut(solution=field)
    output.build_patches(subdivisions, mapping=mapping)
    path = tmp_path / "curved.vtu"
    output.write_vtu(path)
    points, cells, values = read_vtu(path)
    samples = degree if subdivisions is None else subdivisions
    nodes = samples + 1
    np.testing.assert_array_equal(cells["types"], VTK_LAGRANGE_QUADRILATERAL)
    connectivity = cells["connectivity"].reshape(-1, nodes**2)
    rule = d.QIterated(d.QTrapezoid(), samples)
    mapped = d.FEValues(space, rule, mapping=mapping)
    linear = d.FEValues(space, rule)
    largest_shift = 0.
    for cell, indices in zip(space.active_cells(), connectivity, strict=True):
        mapped.reinit(cell)
        linear.reinit(cell)
        expected = mapped.quadrature_points
        shifts = np.linalg.norm(expected - linear.quadrature_points, axis=1)
        largest_shift = max(largest_shift, shifts.max())
        actual = points[indices, :2]
        order = np.linalg.norm(actual[:, None, :] - expected[None, :, :], axis=2).argmin(axis=1)
        np.testing.assert_array_equal(np.sort(order), np.arange(nodes**2))
        np.testing.assert_allclose(actual, expected[order], atol=ATOL, rtol=0)
        np.testing.assert_allclose(values["solution"][indices],
                                   mapped.get_function_values(field)[order], atol=ATOL, rtol=0)
    assert largest_shift > .1
    np.testing.assert_array_equal(field.snapshot()[1], before[1])
    assert field.snapshot()[0] == before[0]


def test_curved_disk_pyvista_and_explicit_linear_sampling(tmp_path, pyvista):
    field = curved_disk_field()
    output = d.DataOut(solution=field)
    mapping = d.MappingQ(3)
    output.build_patches(mapping=mapping)
    grid = output.to_pyvista()
    path = tmp_path / "curved.vtu"
    output.write_vtu(path)
    saved = pyvista.read(path)
    np.testing.assert_array_equal(saved.celltypes, grid.celltypes)
    np.testing.assert_array_equal(saved.cell_connectivity, grid.cell_connectivity)
    np.testing.assert_array_equal(saved.points, grid.points)
    np.testing.assert_array_equal(saved["solution"], grid["solution"])

    output.build_patches(1, mapping=mapping)
    chord = output.to_pyvista()
    linear = d.DataOut(solution=field).to_pyvista()
    np.testing.assert_array_equal(chord.celltypes, VTK_QUAD)
    np.testing.assert_array_equal(chord.points, linear.points)
    assert grid.n_points == 4 * chord.n_points

    with pytest.raises((TypeError, ValueError), match="dimensions|[Mm]apping"):
        output.build_patches(mapping=d.Dimensions(3).MappingQ(2))
    field.function_space.triangulation.refine_global(1)
    with pytest.raises((RuntimeError, ValueError), match="stale|changed|redistribute"):
        output.to_pyvista()
    np.testing.assert_array_equal(grid.points, saved.points)


def test_curved_disk_field_plots_inline(pyvista):
    from PIL import Image

    field = curved_disk_field()
    options = dict(show_edges=True, window_size=(320, 240))
    image = field.plot(mapping=d.MappingQ(2), **options)
    with Image.open(io.BytesIO(image._repr_png_())) as inline:
        assert inline.format == "PNG"
        assert inline.size == (320, 240)
        assert np.any(np.asarray(inline) != np.asarray(field.plot(**options)))
