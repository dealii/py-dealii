# %% [markdown] id="intro"
# # Step 1: Square and annulus meshes
#
# Build a uniform mesh of the unit square and refine an annular mesh toward
# its inner boundary. This chapter is independent. It assumes basic Python
# and NumPy and uses `py-dealii` with the `plot` extra for Matplotlib.
# From the directory containing this file, run `python step1.py` to generate
# `grid-1.svg` and `grid-2.svg`. In the notebook, running the same cells also
# displays the meshes inline.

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


def show_mesh(ax, alt, caption):
    ax.set(xlabel="x", ylabel="y")
    if in_notebook:
        with BytesIO() as png:
            ax.figure.savefig(png, format="png", bbox_inches="tight")
            display(Image(data=png.getvalue()), metadata={"image/png": {
                "alt": alt, "caption": caption,
            }})
    plt.close(ax.figure)


# %% [markdown] id="square-explanation"
# ## Global refinement of a square
#
# `Triangulation()` creates an empty two-dimensional mesh. The default
# `GridGenerator.hyper_cube()` fills it with one cell on $[0,1]^2$. The coarse
# cell is at level zero. Each global pass replaces every active cell by four
# children one level deeper. Parents stay in the refinement hierarchy, and
# only the leaves are counted as active cells. Four passes give $4^4 = 256$
# active cells at level four.
#
# `GridOut.write_svg()` exports the active grid to a file. `tria.plot()` draws
# it in physical coordinates on Matplotlib axes, which we also display inline.

# %% id="square"
tria = d.Triangulation()
d.GridGenerator.hyper_cube(tria)
tria.refine_global(4)
square_cells = tria.n_active_cells()
print(f"Unit square: {square_cells} active cells after four global refinements.")

out = d.GridOut()
out.write_svg(tria, "grid-1.svg")
show_mesh(tria.plot(),
          "Unit square divided into a uniform grid of 16 by 16 cells.",
          f"Unit square after four global refinements ({square_cells} active cells).")
if in_notebook:
    display({"application/json": {"active_cells": square_cells}}, raw=True)

# %% [markdown] id="annulus-explanation"
# ## A coarse annulus
#
# `GridGenerator.hyper_shell()` starts with ten quadrilaterals between circles
# of radii 0.5 and 1 centered at $(1,0)$. The generator attaches a spherical
# manifold. It guides the placement of vertices introduced by refinement, so
# vertices inserted on either boundary stay at the corresponding radius.
# The plot connects the sampled boundary vertices with straight edges.

# %% id="initial-annulus"
tria = d.Triangulation()
center = np.array([1.0, 0.0])
inner_radius, outer_radius = 0.5, 1.0
d.GridGenerator.hyper_shell(tria, center, inner_radius, outer_radius, 10)
initial_cells = tria.n_active_cells()
show_mesh(tria.plot(),
          "Coarse annulus with one radial layer of ten quadrilateral cells.",
          f"Annulus before local refinement ({initial_cells} active cells).")

# %% [markdown] id="marking-explanation"
# ## Refine cells touching the inner circle
#
# `tria.active_cells()` visits the current leaves. Subtract the NumPy center
# from the vertex coordinates and take the Euclidean norm along the coordinate
# axis. As in the original C++ program, mark a cell when any vertex is within
# $10^{-6}$ times the inner radius of the inner circle. This is an absolute
# radius difference of $5\times 10^{-7}$ here and accommodates roundoff in
# the distance calculation. NumPy checks all four vertex distances together.
# The C++ loop stops at the first qualifying vertex.
#
# Flagging cells leaves the mesh intact. Call
# `execute_coarsening_and_refinement()` once the traversal has finished, then
# obtain fresh iterators and cell handles for the next pass. Handles from the
# old mesh generation reject access. Previously retrieved coordinates are
# detached and can still be used. The marked column counts explicit flags
# before deal.II executes refinement and applies its mesh regularity rules.

# %% id="refine-annulus"
def mark_inner_cells(tria, center, inner_radius):
    tolerance = 1e-6 * inner_radius
    marked = 0
    for cell in tria.active_cells():
        radii = np.linalg.norm(cell.vertices - center, axis=1)
        if np.any(np.abs(radii - inner_radius) <= tolerance):
            cell.set_refine_flag()
            marked += 1
    return marked


passes = 5
pass_counts = [(0, 0, initial_cells)]
for cycle in range(1, passes + 1):
    marked = mark_inner_cells(tria, center, inner_radius)
    tria.execute_coarsening_and_refinement()
    pass_counts.append((cycle, marked, tria.n_active_cells()))

print(f"{'Pass':>4} {'Marked':>8} {'Active cells':>13}")
for cycle, marked, active in pass_counts:
    print(f"{cycle:4d} {marked:8d} {active:13d}")

if in_notebook:
    measurements = {f"active_{cycle}": active for cycle, _, active in pass_counts}
    measurements.update({f"marked_{cycle}": marked for cycle, marked, _ in pass_counts[1:]})
    display({"application/json": measurements}, raw=True)

# %% id="final-annulus"
out.write_svg(tria, "grid-2.svg")
show_mesh(tria.plot(),
          "Annulus with increasingly fine layers of cells approaching the inner circle.",
          f"Annulus after {passes} local passes ({tria.n_active_cells()} active cells).")

# %% [markdown] id="experiment"
# ## Try a different number of passes
#
# Set `passes` to 3 and rerun from the start. Compare the
# active-cell counts and radial layers with the five-pass run. Each additional
# pass doubles the number of cells touching the inner circle in this example.
#
# The published results use the original C++ mesh parameters and all five
# passes. Python additionally prints the active-cell and marking counts and
# shows the square and both stages of the annulus inline. The regression
# compares cell counts, the exact marked cells and boundary vertex radii with
# a separate program using the deal.II C++ API.
