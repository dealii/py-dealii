# %% [markdown] id="intro"
# # Step 2: DoF numbering and sparsity
#
# Renumber the degrees of freedom (DoFs) on a locally refined annulus and
# see how the couplings move closer to the matrix diagonal. Use
# `py-dealii[plot]` to display the mesh and sparsity patterns.

# %% [markdown] id="mesh-explanation"
# ## Build and refine the annulus
#
# Start with five cells and refine the cells touching the inner ring three
# times. This is the same marking rule as in [Step 1](https://dealii.github.io/py-dealii/tutorials/step-1/),
# with a coarser starting grid.

# %% id="mesh"
import matplotlib.pyplot as plt
import numpy as np

import dealii as d

tria = d.Triangulation()
center = np.array([1.0, 0.0])
inner_radius, outer_radius = 0.5, 1.0
d.GridGenerator.hyper_shell(tria, center, inner_radius, outer_radius, 5)
passes = 3
for _ in range(passes):
    for cell in tria.active_cells():
        radii = np.linalg.norm(cell.vertices - center, axis=1)
        if np.any(np.abs(radii - inner_radius) <= 1e-6 * inner_radius):
            cell.set_refine_flag()
    tria.execute_coarsening_and_refinement()

tria.plot().set(title=f"Refined annulus · {tria.n_active_cells()} active cells")
plt.show()

# %% [markdown] id="dofs-explanation"
# ## Distribute degrees of freedom
#
# The bilinear element `FE_Q(1)` puts one DoF at each cell vertex. The
# `DoFHandler` gives shared vertices the same global index. The raw sparsity
# pattern connects all pairs of DoFs that occur on the same cell, before
# applying constraints at hanging vertices.

# %% id="distribute"
fe = d.FE_Q(1)
dh = d.DoFHandler(tria)
dh.distribute_dofs(fe)
print(f"{dh.n_dofs()} DoFs")

# %% [markdown] id="numbering-explanation"
# ## Save the original order and renumber
#
# Save the sparsity pattern, apply Cuthill–McKee to the handler, then build
# the pattern again with the new indices. Both patterns describe the same
# couplings. Their bandwidth is the largest distance $|i-j|$ of a stored
# entry $(i,j)$ from the diagonal.

# %% id="after"
before = d.DoFTools.make_sparsity_pattern(dh)
d.DoFRenumbering.Cuthill_McKee(dh)
after = d.DoFTools.make_sparsity_pattern(dh)

fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
for ax, name, pattern in zip(axes, ("Original", "Cuthill–McKee"), (before, after)):
    pattern.plot(ax=ax)
    ax.set(title=f"{name} · bandwidth {pattern.bandwidth()}",
           xlabel="Global column", ylabel="Global row")
plt.show()
print(f"Stored entries: {before.n_nonzero_elements()} before and "
      f"{after.n_nonzero_elements()} after renumbering")

# %% [markdown] id="experiment"
# ## Try two refinement passes
#
# Set `passes` to 2 and rerun. Compare the widths of the two bands on the
# smaller graph. Continue to
# [Step 3](https://dealii.github.io/py-dealii/tutorials/step-3/) to assemble
# matrix values from cell contributions.
