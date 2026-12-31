# %% [markdown] id="intro"
# # Solve a 2D elastic deformation and export its stresses
#
# Pull a unit square by prescribing displacement $(0.05,0)$ along the right
# edge. The left edge is fixed and the other edges are traction-free. Use
# the compressible neo-Hookean energy with Lamé parameters $\mu=1.7$ and
# $\lambda=2.4$ and unit thickness. Run this notebook or execute
# `python finite_strain.py` from the extracted bundle.

# %% id="setup"
from pathlib import Path

import dealii as d
from PIL import Image
import pyvista as pv

from hyperelastic import finite_strain_fields, solve_equilibrium
from postprocessing import tensor_components

output = Path("hyperelastic-output")
output.mkdir(exist_ok=True)

# %% [markdown] id="equilibrium"
# ## Solve the 2D equilibrium
#
# The finite-element mesh has 16 × 16 quadrilateral cells, a Q2 displacement
# space with two components, and six Gauss points per direction. The
# displacement $u$ defines $F=I+\nabla_X u$ and $J=\det F$. The compressible
# energy per unit reference volume is
#
# $$
# \psi(F)=\frac{\mu}{2}(F:F-2)-\mu\log J+\frac{\lambda}{2}(\log J)^2.
# $$
#
# The equilibrium residual is the first variation of $\int\psi\,\mathrm{d}X$.
# The solver uses Newton with the tangent obtained by differentiating that
# residual again. The helper packages this solve in `solve_equilibrium`.

# %% id="solve"
u, report = solve_equilibrium(cells=16, degree=2, quadrature=6)
print(f"Solved for {u.function_space.n_dofs} DoFs in {report.iterations} Newton steps.")

# %% [markdown] id="stress-export"
# ## Export the stress fields
#
# The first Piola–Kirchhoff stress is
# $P = \mu F + (\lambda\log J-\mu)F^{-T}$. The Cauchy stress is
# $\sigma = PF^T/J$. The helper evaluates the two formulas as UFL
# expressions on the solved field. Use `DataOut` to sample both
# at patch points and write them to the same VTU as the displacement.
# The tensors are padded to 3 × 3 for visualization software. The
# physical stress occupies the upper-left 2 × 2 block.

# %% id="stress-fields"
fields = finite_strain_fields(u)
out = d.DataOut(**fields)
out.write_vtu(output / "hyperelastic.vtu")
reference = out.to_pyvista()

# %% [markdown] id="show-stress"
# ## View the Cauchy shear stress
#
# Plot the $xy$ component on the deformed mesh. Double the displacement
# for visibility while keeping the computed values of $\sigma_{xy}$.

# %% id="stress-figure"
deformed = reference.warp_by_vector("displacement", factor=2.0, inplace=False)
deformed["Cauchy shear stress"] = tensor_components(reference, "sigma")[:, 0, 1]

figure_path = output / "cauchy-shear.png"
plotter = pv.Plotter(off_screen=True, window_size=(600, 440))
try:
    plotter.add_mesh(deformed, scalars="Cauchy shear stress", cmap="coolwarm", show_edges=True)
    plotter.view_xy()
    plotter.screenshot(str(figure_path))
finally:
    plotter.close()

with Image.open(figure_path) as image:
    figure = image.copy()
figure
