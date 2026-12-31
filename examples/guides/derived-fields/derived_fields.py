# %% [markdown] id="intro"
# # Export gradients and fluxes with DataOut
#
# Export a scalar finite-element field and its UFL derivatives to VTU and
# inspect the same samples in an independent PyVista grid. The examples use
# affine P2 triangles, affine Q2 quadrilaterals and a two-cell Q1 interface.
# They interpolate known functions, so the exported results can be checked
# analytically without solving a PDE.
#
# Run `python derived_fields.py` with py-dealii, PyVista and Matplotlib installed.
# The script verifies the output and saves `derived-fields.png` in the working
# directory. The notebook displays the figure inline.

# %% id="imports"
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from matplotlib.figure import Figure
import numpy as np
import pyvista as pv
import ufl

import dealii as d

try:
    from IPython import get_ipython
    from IPython.display import Image, display
except ImportError:
    in_notebook = False
else:
    in_notebook = getattr(get_ipython(), "kernel", None) is not None

# Points and fields in native VTU use Float32. These small, well-scaled
# examples use an absolute tolerance of 2e-6 and exactly representable nodes.
atol = 2e-6

# %% [markdown] id="quadratic-notes"
# ## Evaluate a quadratic solution and its flux
#
# At the mapped support points, assign $u=x^2+2xy+3y^2$. Both P2 and Q2
# represent this polynomial exactly on the affine cells. Set $k=1+x$ and
# pass the UFL expressions directly to `DataOut`. With the default patch
# settings, each degree-two cell is exported as one VTK Lagrange cell,
# including its non-vertex nodes. VTK stores planar vectors as $(v_x,v_y,0)$.
#
# Also sample the conductivity used in [step-5](https://dealii.github.io/py-dealii/tutorials/step-5/):
# it is 20 when $x^2+y^2<1/4$ and 1 elsewhere, including at radius $1/2$.
# Export the sampled coefficient and the corresponding flux of the same
# manufactured solution. Also export the squared gradient magnitude
# $\nabla u\cdot\nabla u$ as a scalar derived from $u$.

# %% id="quadratic-output"
def quadratic_output(family):
    tria = d.Triangulation()
    generate = (
        d.GridGenerator.subdivided_hyper_rectangle_with_simplices if family == "P"
        else d.GridGenerator.subdivided_hyper_rectangle
    )
    generate(tria, [1, 1], (0., 0.), (1., 1.))
    V = d.FunctionSpace(tria, family, 2)
    x, y = d.DoFTools.map_dofs_to_support_points(V.dof_handler).T
    u = d.Function(V).assign(x*x + 2*x*y + 3*y*y)

    X = ufl.SpatialCoordinate(tria)
    k = 1 + X[0]
    material = ufl.conditional(ufl.lt(ufl.dot(X, X), 0.25), 20., 1.)
    gradient = ufl.grad(u)
    return d.DataOut(solution=u, gradient=gradient, flux=-k * gradient,
                     gradient_squared=ufl.inner(gradient, gradient),
                     material=material, material_flux=-material * gradient)


# %% [markdown] id="readback-notes"
# ## Compare the independent grids
#
# `to_pyvista()` takes its data directly from the native patches. Use
# `pyvista.read()` separately for the file. Compare the ordered coordinates,
# cell types, offsets and connectivity before checking the point arrays.
# Each analytic value is evaluated at the corresponding physical sample.
# The temporary directory keeps the example self-contained. To keep the
# VTU for ParaView, call `out.write_vtu("fields.vtu")` in your working directory.

# %% id="readback"
def read_back(out):
    grid = out.to_pyvista()
    with TemporaryDirectory() as directory:
        path = Path(directory) / "fields.vtu"
        out.write_vtu(path)
        vtu = pv.read(path)

    assert grid.points.dtype == vtu.points.dtype == np.dtype("float32")
    np.testing.assert_allclose(grid.points, vtu.points, atol=atol, rtol=0)
    for attribute in ("celltypes", "offset", "cell_connectivity"):
        np.testing.assert_array_equal(getattr(grid, attribute), getattr(vtu, attribute))
    assert set(grid.point_data) == set(vtu.point_data)
    for name in grid.point_data:
        assert grid.point_data[name].dtype == vtu.point_data[name].dtype == np.dtype("float32")
        np.testing.assert_allclose(grid.point_data[name], vtu.point_data[name], atol=atol, rtol=0)
    return grid, vtu


def check_quadratic_samples(grid, cell_type, nodes_per_cell):
    assert set(grid.point_data) == {
        "solution", "gradient", "flux", "gradient_squared", "material", "material_flux",
    }
    assert not grid.cell_data and not grid.field_data
    np.testing.assert_array_equal(grid.celltypes, cell_type)
    np.testing.assert_array_equal(np.diff(grid.offset), nodes_per_cell)

    x, y, z = grid.points.astype(float).T
    np.testing.assert_array_equal(z, 0)
    gradient = np.column_stack((2*x + 2*y, 2*x + 6*y, z))
    radius_squared = x*x + y*y
    material = np.where(radius_squared < 0.25, 20., 1.)
    at_interface = radius_squared == 0.25
    assert np.any(at_interface)
    np.testing.assert_array_equal(grid.point_data["material"][at_interface], 1.)
    for name, expected in {
        "solution": x*x + 2*x*y + 3*y*y,
        "gradient": gradient,
        "flux": -(1 + x[:, None]) * gradient,
        "gradient_squared": (gradient**2).sum(axis=1),
        "material": material,
        "material_flux": -material[:, None] * gradient,
    }.items():
        samples = grid.point_data[name]
        assert samples.shape == expected.shape
        np.testing.assert_allclose(samples, expected, atol=atol, rtol=0)
        if expected.ndim == 2:
            np.testing.assert_array_equal(samples[:, 2], 0.)


quadratic_grids = {}
for family, kind, n in (
    ("P", pv.CellType.LAGRANGE_TRIANGLE, 6),
    ("Q", pv.CellType.LAGRANGE_QUADRILATERAL, 9),
):
    quadratic_grids[family] = read_back(quadratic_output(family))
    for grid in quadratic_grids[family]:
        check_quadratic_samples(grid, kind, n)
    print(f"{family}2: verified VTU and PyVista with {n} nodes per Lagrange cell.")

# %% [markdown] id="interface-notes"
# ## Keep both traces at a shared edge
#
# Interpolate $u=|x|$ on two neighboring Q1 quadrilaterals with unit
# diffusion. The two cells agree on the solution at $x=0$. The left
# gradient there is $(-1,0)$ and the right gradient is $(1,0)$, so their
# fluxes also differ. Use each cell's point IDs to recover its own trace.
# Merging coincident points and averaging these vectors would give zero.

# %% id="interface"
tria = d.Triangulation()
d.GridGenerator.subdivided_hyper_rectangle(tria, [2, 1], (-1., 0.), (1., 1.))
V = d.FunctionSpace(tria, "Q", 1)
x = d.DoFTools.map_dofs_to_support_points(V.dof_handler)[:, 0]
u = d.Function(V).assign(np.abs(x))
out = d.DataOut(solution=u, gradient=ufl.grad(u), flux=-ufl.grad(u))
interface_grids = read_back(out)


def check_interface_traces(grid):
    assert set(grid.point_data) == {"solution", "gradient", "flux"}
    assert not grid.cell_data and not grid.field_data
    assert grid.n_cells == 2
    np.testing.assert_array_equal(grid.celltypes, pv.CellType.QUAD)
    np.testing.assert_array_equal(np.diff(grid.offset), 4)
    np.testing.assert_array_equal(grid.point_data["solution"], np.abs(grid.points[:, 0]))

    traces = {}
    for cell in grid.cell:
        ids = np.asarray(cell.point_ids)
        points = grid.points[ids]
        interface = points[:, 0] == 0
        assert interface.sum() == 2
        side = -1 if points[:, 0].mean() < 0 else 1
        for point, index in zip(points[interface], ids[interface], strict=True):
            np.testing.assert_allclose(grid.point_data["gradient"][index], [side, 0, 0],
                                       atol=atol, rtol=0, err_msg="cell-local gradient")
            np.testing.assert_allclose(grid.point_data["flux"][index], [-side, 0, 0],
                                       atol=atol, rtol=0, err_msg="cell-local flux")
            traces.setdefault(tuple(point), set()).add(side)
    assert traces == {(0., 0., 0.): {-1, 1}, (0., 1., 0.): {-1, 1}}


for grid in interface_grids:
    check_interface_traces(grid)
print("Q1 interface: verified both one-sided gradients and fluxes in both outputs.")

# %% [markdown] id="figure-notes"
# ## Plot the sampled field and vectors
#
# The Q2 panel shows solution values at the nine patch nodes. The arrows
# show the flux for $k=1+x$ at those same nodes, with a vector of length 10
# for scale. This static view uses the grid's point arrays and works without
# a live VTK renderer.

# %% id="figure"
q2, _ = quadratic_grids["Q"]
x, y = q2.points[:, :2].T
fx, fy = q2.point_data["flux"][:, :2].T
fig = Figure(figsize=(8, 3.8), layout="constrained")
field_ax, flux_ax = fig.subplots(1, 2)
samples = field_ax.scatter(x, y, c=q2.point_data["solution"], s=110, cmap="viridis")
fig.colorbar(samples, ax=field_ax, label="Solution u")
arrows = flux_ax.quiver(x, y, fx, fy, angles="xy", scale_units="xy", scale=30)
flux_ax.quiverkey(arrows, 0.35, 0.1, 10, "10", labelpos="E")
for ax, title in ((field_ax, "Q2 solution samples"), (flux_ax, "Flux samples")):
    ax.set(title=title, xlabel="x", ylabel="y", aspect="equal",
           xlim=(-0.2, 1.15), ylim=(-0.35, 1.15))

if in_notebook:
    with BytesIO() as png:
        fig.savefig(png, format="png")
        display(Image(data=png.getvalue()), metadata={"image/png": {
            "alt": "Nine colored Q2 sample points beside flux arrows pointing down and left.",
            "caption": "The Q2 solution and its flux include edge midpoints and the center.",
        }})
else:
    fig.savefig("derived-fields.png")

# %% [markdown] id="interpretation"
# ## Inspect the grid interactively
#
# In a live PyVista session, color the mesh by `solution` or inspect the
# flux as glyphs. The saved plot above is available without a live viewer.
#
# ```python
# q2.plot(scalars="solution", show_edges=True)
# q2.glyph(orient="flux", scale="flux", factor=0.03).plot()
# ```
#
# ## Choose what to export
#
# Point samples evaluate the UFL formula on each cell at the output
# points. A projected field instead solves for coefficients in a chosen
# finite-element space, for example by an $L^2$ projection. Projection into
# a continuous space changes a discontinuous field near a jump. A cellwise
# error estimator is one number per cell and belongs in `CellData`.
#
# For the radial coefficient, the plotted or viewed interpolation between
# patch samples may smear a material jump inside a cell. The smooth flux
# can also have higher polynomial degree than the solution. Increasing sampling
# density gives more sample locations. Resolving the jump geometrically requires
# a mesh aligned to the interface or a representation that splits it.
#
# See [step-3](https://dealii.github.io/py-dealii/tutorials/step-3/) for the
# basic solution export sequence and [step-5](https://dealii.github.io/py-dealii/tutorials/step-5/)
# for how the radial coefficient enters the diffusion solve at quadrature points.
