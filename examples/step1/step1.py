# %% [markdown] id="intro"
# # Step 1: Square and annulus meshes
#
# Refine a square uniformly, then concentrate finer cells near the inner
# boundary of an annulus. Use `py-dealii[plot]` to draw both meshes.

# %% [markdown] id="square-explanation"
# ## Global refinement of a square
#
# The unit square starts with one cell. Each global pass replaces every active
# cell with four children. After four passes, the mesh has $4^4$ active cells.

# %% id="square"
import matplotlib.pyplot as plt
import numpy as np

import dealii as d

square = d.Triangulation()
d.GridGenerator.hyper_cube(square)
square.refine_global(4)

out = d.GridOut()
out.write_svg(square, "grid-1.svg")
square.plot().set(title=f"Unit square · {square.n_active_cells()} active cells")
plt.show()

# %% [markdown] id="annulus-explanation"
# ## A coarse annulus
#
# Ten quadrilaterals fill the ring between radii 0.5 and 1. The generator
# attaches a spherical manifold so new boundary vertices stay on their circle.
# The plot connects these vertices with straight edges.

# %% id="initial-annulus"
annulus = d.Triangulation()
center = np.array([1.0, 0.0])
inner_radius, outer_radius = 0.5, 1.0
d.GridGenerator.hyper_shell(annulus, center, inner_radius, outer_radius, 10)
annulus.plot().set(title=f"Coarse annulus · {annulus.n_active_cells()} active cells")
plt.show()

# %% [markdown] id="marking-explanation"
# ## Refine cells touching the inner circle
#
# Mark a cell if any vertex lies on the inner circle, allowing a small radius
# tolerance for roundoff. Set all flags before refining. Each pass traverses
# the new active cells.

# %% id="refine-annulus"
passes = 5
for _ in range(passes):
    for cell in annulus.active_cells():
        radii = np.linalg.norm(cell.vertices - center, axis=1)
        if np.any(np.abs(radii - inner_radius) <= 1e-6 * inner_radius):
            cell.set_refine_flag()
    annulus.execute_coarsening_and_refinement()

# %% id="final-annulus"
out.write_svg(annulus, "grid-2.svg")
annulus.plot().set(title=f"Refined annulus · {annulus.n_active_cells()} active cells")
plt.show()

# %% [markdown] id="experiment"
# ## Try a different number of passes
#
# Set `passes` to 3 and rerun. Look for fewer thin layers near the inner
# circle and a smaller active-cell count. The square is unchanged.
