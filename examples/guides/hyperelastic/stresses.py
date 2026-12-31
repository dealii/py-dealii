# %% [markdown] id="intro"
# # Compressible hyperelasticity in two dimensions
#
# Export the displacement, deformation gradient, area ratio, two stress
# measures and reference energy from one intrinsic 2D neo-Hookean solve.
#
# ## Build and run
#
# Install the two project wheels and PyVista with a headless VTK renderer, or
# use the notebook image. Run all cells or `python stresses.py` from the
# extracted bundle. The script writes VTU files and PNG figures in
# `hyperelastic-output/`. The solver and field definitions are included in
# the download.
# [The original solver guide](https://github.com/dealii/py-dealii/blob/main/docs/tutorials/hyperelastic.md)
# gives the derivation, convergence criteria and numerical-only command.

# %% id="setup"
import base64
from pathlib import Path

import dealii as d
import numpy as np
import pyvista as pv

from hyperelastic import finite_strain_fields, problem
from postprocessing import tensor_components


output = Path("hyperelastic-output")
output.mkdir(exist_ok=True)

# %% [markdown] id="potential"
# ## Potential and boundary conditions
#
# Here $x=X+u(X)$, $F=I+\nabla_X u$ and $J=\det F$ is the local ratio of
# current area to reference area. Both the reference and current coordinates
# are two-dimensional. With unit thickness the energy density $\psi$ is
# per unit reference volume, and integration uses the reference area.
# It uses $\mu=1.7$ and $\lambda=2.4$.
#
# $$
# \psi=\frac{\mu}{2}(F:F-2)-\mu\log J+\frac{\lambda}{2}(\log J)^2,\qquad
# P=\mu F+(\lambda\log J-\mu)F^{-T},\qquad
# \sigma=\frac{PF^T}{J}.
# $$
#
# The first Piola–Kirchhoff stress $P$ maps a reference normal to a spatial
# traction per unit reference area. It can be nonsymmetric. The Cauchy
# stress $\sigma$ is spatial and measures traction per unit current area.
# The left edge is fixed, the right edge moves by $(0.05,0)$ and the
# remaining edges have natural boundary conditions.
#
# DataOut computes $J$, $P$, $\sigma$ and $\psi$ from the intrinsic 2×2
# tensor at each patch point. Each VTU or PyVista tensor is a single
# nine-component array in row-major order. The physical block is
# `array.reshape(-1, 3, 3)[:, :2, :2]` with zero padding outside it.
# Compute invariants before padding. For example, the undeformed state
# has $J=1$ even though the padded $F$ has a zero third row.

# %% [markdown] id="acceptance"
# ## Numerical acceptance
#
# The Q2 solve uses a 16 × 16 grid and six-point quadrature. Its explicit
# tangent comes from differentiating the residual. The example's
# [numerical verification](https://github.com/dealii/py-dealii/blob/main/docs/tutorials/hyperelastic.md#numerical-acceptance)
# checks the automatic tangent, energy variation and quadrature convergence.
# Nonlinear fields are sampled at patch points, so visualization interpolation
# need not reproduce their values between points.

# %% id="accepted-state"
u, _, residual, tangent, _, bcs = problem(cells=16, degree=2)
report = d.solve(
    residual == 0, u, bcs=bcs, J=tangent, quadrature=d.QGauss(6),
    atol=1e-11, rtol=1e-10,
)
out = d.DataOut(**finite_strain_fields(u))
out.write_vtu(output / "hyperelastic.vtu")
reference = out.to_pyvista()
print(f"Exported {u.function_space.n_dofs} DoFs after {report.iterations} Newton steps.")

# %% [markdown] id="visualization"
# ## Reference and deformed configurations
#
# Color the original mesh by $J$ and the deformed copy by the reference
# energy density $\psi$. The deformation is shown at twice the displacement.
# Compare $P_{xy}$ and $\sigma_{xy}$ on the deformed copy using the same color
# scale. The warp only changes plotted coordinates, so the original grid and
# the physical stress and energy values are retained.

# %% id="figures"
warp_factor = 2.0
deformed = reference.warp_by_vector("displacement", factor=warp_factor, inplace=False)


def figure(filename, panels, alt, caption):
    """Save a headless paired figure and publish the same PNG inline."""
    in_notebook = "get_ipython" in globals()
    plotter = pv.Plotter(shape=(1, 2), off_screen=True, window_size=(1000, 420))
    try:
        for number, (grid, field, title, scale, limits, colors) in enumerate(panels):
            plotter.subplot(0, number)
            plotter.set_background("white")
            plotter.add_text(title, color="#283746", font_size=11)
            plotter.add_mesh(grid, scalars=field, cmap=colors, clim=limits, show_edges=True,
                             scalar_bar_args={"title": scale, "color": "#283746", "n_labels": 3})
            plotter.view_xy()
        plotter.link_views()
        plotter.show(screenshot=str(filename), auto_close=False,
                     jupyter_backend="none" if in_notebook else None)
    finally:
        plotter.close()
    if in_notebook:
        encoded = base64.b64encode(filename.read_bytes()).decode("ascii")
        get_ipython().display_pub.publish({"image/png": encoded},
                                        metadata={"image/png": {"alt": alt, "caption": caption}})


figure(output / "area-and-energy.png", [
    (reference, "J", "Reference configuration", "Area ratio J", None, "viridis"),
    (deformed, "psi", "Deformed configuration × 2", "Reference energy density", None, "magma"),
], "Two meshed squares. Color shows area ratio on the original and energy density on the warped copy.",
   "The reference mesh stays fixed. The second panel doubles the displacement for visibility.")

for field in ("P", "sigma"):
    deformed[f"{field}_xy"] = tensor_components(reference, field)[:, 0, 1]
shear_limit = max(float(np.max(np.abs(deformed[f"{field}_xy"]))) for field in ("P", "sigma"))
limits = (-shear_limit, shear_limit)
figure(output / "shear-stresses.png", [
    (deformed, "P_xy", "First Piola–Kirchhoff", "P xy", limits, "coolwarm"),
    (deformed, "sigma_xy", "Cauchy", "Sigma xy", limits, "coolwarm"),
], "Two warped squares show first Piola and Cauchy off-diagonal stresses on a shared diverging scale.",
   "Both overlays use the same scale. Piola and Cauchy stresses measure traction on different areas.")

# %% [markdown] id="invalid-description"
# ## Invalid samples and masks
#
# The logarithmic stress and energy require $J>0$. Strict export rejects
# invalid points. With the mask policy, the raw determinant is still
# available and `psi_valid` marks where energy is defined. The
# [DataOut API](https://dealii.github.io/py-dealii/reference/python/#function-output)
# describes the file and PyVista export options.

# %% [markdown] id="timing"
# ## Initial timing protocol
#
# The numerical verification replays Newton prefixes. Use the separate
# [timing protocol](https://github.com/dealii/py-dealii/blob/main/docs/tutorials/hyperelastic.md#initial-timing-protocol)
# for performance measurements. The exported fields and their pointwise checks
# describe the accepted solution only.
