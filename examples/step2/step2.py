# %% [markdown] id="intro"
# # Step 2: DoF numbering and sparsity
#
# Renumber degrees of freedom (DoFs) on a locally refined annulus and see
# how the same finite element couplings move closer to the matrix diagonal.
# The chapter assumes basic Python and NumPy and can be run on its own.
# Install `py-dealii[plot]` for Matplotlib or `py-dealii[plot,scipy]` to also
# try the SciPy plotting and indexing calls. Run `python step2.py` from the
# directory containing the script. It writes Gnuplot mesh data and SVGs
# for the mesh and both comparisons. The notebook displays the figures inline.

# %% id="setup"
from io import BytesIO

import matplotlib.pyplot as plt
import numpy as np

import dealii as d

try:
    from IPython import get_ipython
    from IPython.display import Image, display
except ImportError:
    in_notebook = False
else:
    in_notebook = getattr(get_ipython(), "kernel", None) is not None

try:
    from scipy.sparse import csr_array
except ModuleNotFoundError as error:
    if error.name != "scipy":
        raise
    csr_array = None


def show_comparison(fig, filename, alt, caption):
    fig.savefig(filename, bbox_inches="tight")
    if in_notebook:
        with BytesIO() as png:
            fig.savefig(png, format="png", dpi=150, bbox_inches="tight")
            display(Image(data=png.getvalue()), metadata={"image/png": {
                "alt": alt, "caption": caption,
            }})
    plt.close(fig)


# %% [markdown] id="mesh-explanation"
# ## Build and refine the annulus
#
# Start with five quadrilaterals between circles of radii 0.5 and 1 centered
# at $(1,0)$. For three passes, flag each active cell with a vertex on the
# inner ring. The distance test allows roundoff with an absolute tolerance
# of $10^{-6}$ times the inner radius. Each refinement pass uses fresh cell
# iterators. The annulus in Step 1 starts with ten cells and uses five passes.
# Here the mesh parameters match the original C++ Step 2 case.

# %% id="mesh"
tria = d.Triangulation()
center = np.array([1.0, 0.0])
inner_radius, outer_radius = 0.5, 1.0
d.GridGenerator.hyper_shell(tria, center, inner_radius, outer_radius, 5)
passes = 3
active_cells = [tria.n_active_cells()]
for _ in range(passes):
    for cell in tria.active_cells():
        radii = np.linalg.norm(cell.vertices - center, axis=1)
        if np.any(np.abs(radii - inner_radius) <= 1e-6 * inner_radius):
            cell.set_refine_flag()
    tria.execute_coarsening_and_refinement()
    active_cells.append(tria.n_active_cells())

grid = d.GridOut()
grid.write_gnuplot(tria, "mesh.gnuplot")
grid.write_svg(tria, "mesh.svg")
print("Active cells, coarse through final:", *active_cells)

# %% [markdown] id="dofs-explanation"
# ## Distribute degrees of freedom
#
# The scalar bilinear element `FE_Q(1)` has one local DoF at each of a
# quadrilateral's four vertices. A cell's local indices run from 0 to 3.
# Its `dof_indices` give the corresponding global indices in the handler.
# Cells meeting at the same vertex share that global DoF.
#
# At a coarse–fine interface, a fine-cell vertex can lie in the interior
# of a coarse edge. This hanging DoF still has a global index. A continuous
# Q1 solution ties its value to interpolation from the coarse edge's
# endpoints. The raw sparsity pattern considered here includes each pair of
# global indices on a common active cell. It represents possible matrix
# entries before applying hanging-node constraints or evaluating an integral.

# %% id="distribute"
fe = d.FE_Q(1)
dh = d.DoFHandler(tria)
dh.distribute_dofs(fe)
n_dofs = dh.n_dofs()
print("First cell's global DoF indices:", next(iter(dh.active_cells())).dof_indices)

# %% [markdown] id="numbering-explanation"
# ## Save the original order and renumber
#
# [`DoFTools.map_dofs_to_support_points()`](https://dealii.org/9.8.0/doxygen/deal.II/namespaceDoFTools.html)
# returns a read-only NumPy array in global order. Row $i$ holds the physical
# coordinates of global DoF $i$. Supply `mapping=...` to use a specific
# reference-to-physical mapping. Omitting it uses the triangulation's default
# mapping, which is Q1 on this mesh.
#
# Draw the original labels while the handler still has its original layout.
# [`DoFRenumbering.Cuthill_McKee()`](https://dealii.org/9.8.0/doxygen/deal.II/namespaceDoFRenumbering.html)
# walks the DoF adjacency graph, visiting neighbors in order of increasing
# degree. It changes the handler in place. The returned array `p` maps each
# **old** global index $i$ to its **new** index `p[i]`. The mesh stays in place.

# %% id="before"
fig, ax = plt.subplots(2, 2, figsize=(11, 9), layout="constrained")
# Keep the half-finished figure out of the notebook output for this cell.
plt.close(fig)
x0 = d.DoFTools.map_dofs_to_support_points(dh)
sp0 = d.DoFTools.make_sparsity_pattern(dh)
dh.plot(ax=ax[0, 0])
sp0.plot(ax=ax[0, 1])

# %% [markdown] id="explicit-pattern-explanation"
# The C++ program first fills a `DynamicSparsityPattern`, whose rows can grow
# during insertion, then copies it into a compressed `SparsityPattern`. The
# shortcut above performs both steps. Build the original pattern explicitly
# while the handler still uses its original order, then repeat after renumbering.

# %% id="original-pattern"
def compressed_pattern(handler):
    size = handler.n_dofs()
    dynamic = d.DynamicSparsityPattern(size, size)
    d.DoFTools.make_sparsity_pattern(handler, dynamic)
    compressed = d.SparsityPattern()
    compressed.copy_from(dynamic)
    return compressed


def cell_couplings(handler):
    pairs = set()
    for cell in handler.active_cells():
        indices = cell.dof_indices.tolist()
        pairs.update((i, j) for i in indices for j in indices)
    return pairs


explicit0 = compressed_pattern(dh)
pairs0 = cell_couplings(dh)
space0 = d.FunctionSpace(tria, fe, dh)
field0 = d.Function(space0)
field0.assign(x0[:, 0].copy())
_, values0 = field0.snapshot()
assembler0 = d.SystemAssembler(space0)

# %% id="after"
p = d.DoFRenumbering.Cuthill_McKee(dh)
x1 = d.DoFTools.map_dofs_to_support_points(dh)
sp1 = d.DoFTools.make_sparsity_pattern(dh)
dh.plot(ax=ax[1, 0])
sp1.plot(ax=ax[1, 1])

for row, label in enumerate(("Original", "Cuthill–McKee")):
    ax[row, 0].set(title=f"{label} DoF numbering", xlabel="x", ylabel="y")
    ax[row, 1].set(title=f"{label} sparsity", xlabel="Global column", ylabel="Global row")
show_comparison(
    fig, "numbering.svg",
    "The same annulus with two numberings and their sparsity patterns. "
    "After renumbering, entries cluster closer to the main diagonal.",
    "Full annulus and raw coupling patterns. The next comparison zooms in on the labels.",
)

# %% [markdown] id="verification-explanation"
# ## Check the permutation and measure bandwidth
#
# The same DoFs must have the same coordinates and couplings after translating
# the indices. Compare each native pattern with the union of active cell
# couplings. When SciPy is installed, `to_csr()` creates an independent
# Boolean `csr_array`. Select rows and columns in old-index order with `p`
# to recover the original structure.
#
# Here bandwidth is $\max |i-j|$ over all stored positions $(i,j)$, so a
# diagonal pattern has bandwidth zero. Cuthill–McKee preserves the number of
# structural entries. Equal graph degrees can lead to different visit orders.
# The bandwidth reduction measured here depends on the mesh and starting
# numbering.

# %% id="measurements"
explicit1 = compressed_pattern(dh)
pairs1 = cell_couplings(dh)
for shortcut, explicit, pairs in ((sp0, explicit0, pairs0), (sp1, explicit1, pairs1)):
    for pattern in (shortcut, explicit):
        assert pattern.shape == (n_dofs, n_dofs)
        assert pattern.n_nonzero_elements() == len(pairs)
        assert all(pattern.exists(i, j) for i, j in pairs)

np.testing.assert_array_equal(np.sort(p), np.arange(n_dofs))
np.testing.assert_allclose(x1[p], x0)
assert {(int(p[i]), int(p[j])) for i, j in pairs0} == pairs1
if csr_array is not None:
    A0, A1 = sp0.to_csr(), sp1.to_csr()
    assert isinstance(A0, csr_array) and A0.dtype == np.bool_
    assert (A1[p, :][:, p] != A0).nnz == 0

print(f"{'Numbering':<17} {'DoFs':>6} {'Entries':>8} {'Bandwidth':>10}")
for label, pattern in (("Original", sp0), ("Cuthill–McKee", sp1)):
    print(f"{label:<17} {n_dofs:6d} {pattern.n_nonzero_elements():8d} "
          f"{pattern.bandwidth():10d}")

if in_notebook:
    display({"application/json": {
        "active_cells": active_cells[-1],
        "dofs": n_dofs,
        "nnz_before": sp0.n_nonzero_elements(),
        "nnz_after": sp1.n_nonzero_elements(),
        "bandwidth_before": sp0.bandwidth(),
        "bandwidth_after": sp1.bandwidth(),
    }}, raw=True)

# %% [markdown] id="matplotlib-explanation"
# ## Draw from the saved coordinates and patterns
#
# The old support-point array and the completed sparsity pattern remain
# readable after renumbering. Zoom into the same patch of the annulus twice
# and annotate the coordinates with the row indices from each snapshot.
# For the full matrix comparison, `spy()` draws the stored coordinates from
# SciPy. With only Matplotlib installed, the native pattern's `plot()`
# draws the same positions. Python uses Matplotlib where the C++ tutorial
# uses Gnuplot for the geometry and native SVG output for the patterns.

# %% id="detail"
fig, ax = plt.subplots(2, 2, figsize=(11, 9), layout="constrained")
for row, (label, points, pattern) in enumerate(
    (("Original", x0, explicit0), ("Cuthill–McKee", x1, explicit1))
):
    mesh_ax, matrix_ax = ax[row]
    tria.plot(ax=mesh_ax)
    mesh_ax.set(
        xlim=(1.34, 1.66), ylim=(0.10, 0.42),
        title=f"{label} labels near the inner ring", xlabel="x", ylabel="y",
    )
    for i, (x, y) in enumerate(points):
        mesh_ax.annotate(
            str(i), (x, y), ha="center", va="center", fontsize=8,
            annotation_clip=True,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 0.3},
        )
    if csr_array is not None:
        matrix_ax.spy(pattern.to_csr(), markersize=2)
    else:
        pattern.plot(ax=matrix_ax)
    matrix_ax.set(
        title=f"{label} sparsity", xlabel="Global column", ylabel="Global row",
    )
show_comparison(
    fig, "numbering-detail.svg",
    "The same mesh patch carries different global index labels in the two layouts. "
    "The sparsity plot uses the full set of matrix rows and columns.",
    "Compare the labels at the same vertices and the spread of entries around the diagonal.",
)

# %% [markdown] id="layout-explanation"
# ## Rebuild objects tied to the old layout
#
# A function space, field, or assembler created before renumbering is tied
# to the old indexing. Calls using that layout raise `ValueError`. Build
# replacements from the current handler. The field below stores the
# x-coordinate at each DoF. Saving its coefficients before the change allows
# us to preserve these values by writing the coefficient at old position $i$
# into new position `p[i]`. Recreate any forms or constraints tied to the
# old space as well.

# %% id="rebuild"
for label, use in (
    ("Function space", lambda: space0.n_dofs),
    ("Field", field0.snapshot),
    ("Assembler", assembler0.finalize),
):
    try:
        use()
    except ValueError as error:
        if "stale" not in str(error):
            raise
        print(f"{label}: stale layout rejected.")
    else:
        raise AssertionError(f"{label} accepted a stale layout")

space1 = d.FunctionSpace(tria, fe, dh)
field1 = d.Function(space1)
values1 = np.empty_like(values0)
values1[p] = values0
field1.assign(values1)
_, restored_values = field1.snapshot()
np.testing.assert_allclose(restored_values, x1[:, 0])
assembler1 = d.SystemAssembler(space1)
print(f"Rebuilt field and assembler for {space1.n_dofs} DoFs.")

# %% [markdown] id="experiment"
# ## Try two refinement passes
#
# Set `passes` to 2 and rerun from the start. Use the same coordinates to
# compare the label patch. The coarser mesh has fewer DoFs and potential
# entries. Compare the two bandwidths again to see how the smaller graph
# changes the effect of renumbering.
#
# The default run is checked against an independent C++ computation of both
# raw coupling graphs on the original annulus. Continue to
# [Step 3](https://dealii.org/9.8.0/doxygen/deal.II/step_3.html) to assemble
# matrix values from cell contributions.
