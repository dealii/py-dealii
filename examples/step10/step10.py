# %% [markdown] id="intro"
# # Step-10 · The effect of curved geometry
#
# The unit disk has area $\pi$ and perimeter $2\pi$. A mesh of flat-sided
# quadrilaterals approximates the circle by chords. A higher-order mapping
# curves the cells near the boundary and changes the numerical values of
# both integrals.

# %% id="disk"
from math import pi, ulp

import dealii as d
import matplotlib.pyplot as plt
import numpy as np
import ufl

tria = d.Triangulation()
d.GridGenerator.hyper_ball(tria)
degrees = (1, 2, 3, 4)
mappings = [d.MappingQ(p) for p in degrees]
rule = d.QGauss(4)

# %% [markdown] id="measures"
# ## Area and half the perimeter
#
# Integrate the constant 1 over the cells with `dx` and over the exterior
# faces with `ds`. We use the same four-point Gauss rule and the same mesh
# for all four mappings, then refine once before the next level. Bind the
# measures to the current geometry at the start of each level.

# %% [markdown] id="read-the-figure"
# ## Geometry and convergence
#
# The top row shows the same coarse grid with four mappings, at identical
# physical scale. In the lower plot, color identifies mapping degree.
# Solid lines measure area error and dashed lines measure the error in
# half the perimeter. Near the precision limit, quadrature and roundoff
# can flatten or reverse a curve. Errors within eight floating-point
# spacings of $\pi$ are omitted from the logarithmic plot.

# %% id="result"
fig = plt.figure(figsize=(10, 6.5), layout="constrained")
grid = fig.add_gridspec(2, 4, height_ratios=(1, 1.3))
for column, (p, mapping) in enumerate(zip(degrees, mappings)):
    ax = fig.add_subplot(grid[0, column])
    tria.plot(ax=ax, mapping=mapping)
    ax.set(title=f"Degree {p}", xlim=(-1.08, 1.08), ylim=(-1.08, 1.08), xticks=[], yticks=[])

levels = range(6)
cells = []
areas = np.empty((len(levels), len(degrees)))
half_perimeters = np.empty_like(areas)
for level in levels:
    cells.append(tria.n_active_cells())
    dx = ufl.dx(domain=tria)
    ds = ufl.ds(domain=tria)
    for column, mapping in enumerate(mappings):
        areas[level, column] = d.assemble(1 * dx, mapping=mapping, quadrature=rule)
        half_perimeters[level, column] = d.assemble(1 * ds, mapping=mapping, quadrature=rule) / 2
    if level < levels[-1]:
        tria.refine_global(1)

ax = fig.add_subplot(grid[1, :])
for column, p in enumerate(degrees):
    area_error = np.ma.masked_less_equal(abs(areas[:, column] - pi), 8 * ulp(pi))
    perimeter_error = np.ma.masked_less_equal(abs(half_perimeters[:, column] - pi), 8 * ulp(pi))
    line, = ax.plot(cells, area_error, marker="o", label=f"$p={p}$ area")
    ax.plot(cells, perimeter_error, "--s", color=line.get_color(), label=f"$p={p}$ perimeter / 2")

ax.set(xscale="log", yscale="log", xlabel="Active cells", ylabel="Absolute error against π")
ax.set_xticks(cells, labels=cells)
ax.grid(True, alpha=0.25)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncols=4, fontsize="small")
plt.show()
