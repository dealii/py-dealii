# %% [markdown] id="intro"
# # Compressible hyperelasticity in two dimensions
#
# Export the displacement, deformation gradient, area ratio, two stress
# measures and reference energy of the accepted neo-Hookean solution. The
# solve and numerical acceptance use the existing intrinsic 2D example.
#
# ## Build and run
#
# Install the two project wheels and PyVista with a headless VTK renderer, or
# use the notebook image. Run all cells or `python stresses.py` from the
# extracted bundle. The script writes VTU files and PNG figures in
# `hyperelastic-output/` and verifies the VTU data against PyVista in memory.
# [The original solver guide](https://github.com/dealii/py-dealii/blob/main/docs/tutorials/hyperelastic.md)
# gives the derivation, convergence criteria and numerical-only command.

# %% id="setup"
import base64
from pathlib import Path

import dealii as d
import numpy as np
import pyvista as pv

from hyperelastic import finite_strain_fields, solve_and_verify
from postprocessing import (
    AFFINE_F,
    SAMPLE_TOLERANCE,
    check_finite_strain,
    check_interior_sample,
    check_invalid_samples,
    manufactured_displacement,
    tensor_components,
    write_and_check,
)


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

# %% id="affine-verification"
identity = np.eye(2)
verification = {}
for name, expected_F in (("undeformed", identity), ("affine", AFFINE_F)):
    manufactured = manufactured_displacement(lambda points: points @ (expected_F - identity).T)
    grid = write_and_check(d.DataOut(**finite_strain_fields(manufactured)), output / f"{name}.vtu")
    errors = check_finite_strain(grid, expected_F)
    verification[name] = (float(grid.point_data["J"][0]), *errors)
    if name == "affine":
        affine_P = tensor_components(grid, "P")[0]
        affine_sigma = tensor_components(grid, "sigma")[0]
        assert abs(affine_P[0, 1] - affine_P[1, 0]) > 0.05

# %% [markdown] id="acceptance"
# ## Numerical acceptance
#
# Verify the undeformed state and a nonsymmetric affine fixture with
# $F_{xx}=1.2$, $F_{xy}=0.25$, $F_{yx}=0$ and $F_{yy}=0.9$.
# Centered differences of the scalar NumPy energy independently measure
# all components of $P$. The transformed stress must be symmetric.
# Each VTU is read back and checked against the in-memory values, topology,
# and ordering. The absolute tolerance for Float32 physical samples is
# $2\times10^{-6}$.
#
# The converged example uses the original 16 × 16 Q2 displacement solve
# and six-point quadrature. Its acceptance checks both Jacobians, stress
# and variation residuals, boundary values, and energy. An independent
# one-point FEValues rule checks the interior of a patch cell in the exported
# solution. Nonlinear expressions are sampled at patch points, so the
# visualization interpolation need not reproduce their values between points.

# %% id="accepted-state"
u, solve_report = solve_and_verify(cache_dir=output / "kernels")
accepted_state = u.snapshot()
fields = finite_strain_fields(u)
out = d.DataOut(**fields)
reference = write_and_check(out, output / "hyperelastic.vtu")
solve_errors = check_finite_strain(reference)
interior = check_interior_sample(u, reference)
verification["converged Q2"] = (float(reference.point_data["J"].min()), *solve_errors)
solved_P = tensor_components(reference, "P")[interior]
solved_sigma = tensor_components(reference, "sigma")[interior]

print(f"Accepted {solve_report['dofs']} DoFs with free residual "
      f"{solve_report['runs']['explicit']['metrics']['free_residual']:.3e}.")

if "get_ipython" in globals():
    comparison = "".join(
        f"<tr><th scope='row'>{name}</th><td>{ratio:.8g}</td><td>{piola:.3e}</td><td>{symmetry:.3e}</td></tr>"
        for name, (ratio, piola, symmetry) in verification.items()
    )
    off_diagonal = "".join(
        f"<tr><th scope='row'>{name}</th><td>{P[0, 1]:.6g}</td><td>{P[1, 0]:.6g}</td>"
        f"<td>{sigma[0, 1]:.6g}</td><td>{sigma[1, 0]:.6g}</td></tr>"
        for name, P, sigma in (("Affine", affine_P, affine_sigma), ("Interior Q2 sample", solved_P, solved_sigma))
    )
    at_interior = (
        ("Displacement", reference.point_data["displacement"][interior, :2]),
        ("Deformation gradient F", tensor_components(reference, "F")[interior]),
        ("Area ratio J", reference.point_data["J"][interior]),
        ("First Piola–Kirchhoff stress P", solved_P),
        ("Cauchy stress σ", solved_sigma),
        ("Reference energy density ψ", reference.point_data["psi"][interior]),
    )
    patch_values = "".join(
        f"<tr><th scope='row'>{label}</th><td><code>{np.round(value.astype(float), 6).tolist()}</code></td></tr>"
        for label, value in at_interior
    )
    get_ipython().display_pub.publish({
        "application/json": {
            "undeformed_J": verification["undeformed"][0],
            "affine_J": verification["affine"][0],
            "piola_difference": max(values[1] for values in verification.values()),
            "cauchy_asymmetry": max(values[2] for values in verification.values()),
        },
        "text/html": (
            "<table><caption>Independent checks at the patch points</caption><thead><tr>"
            "<th scope='col'>State</th><th scope='col'>Sampled J, minimum for Q2</th>"
            "<th scope='col'>Max. |P − centered derivative|</th><th scope='col'>Max. Cauchy asymmetry</th>"
            f"</tr></thead><tbody>{comparison}</tbody></table>"
            "<table><caption>Off-diagonal components in the physical block</caption><thead><tr>"
            "<th scope='col'>State</th><th scope='col'>P xy</th><th scope='col'>P yx</th>"
            "<th scope='col'>σ xy</th><th scope='col'>σ yx</th>"
            f"</tr></thead><tbody>{off_diagonal}</tbody></table>"
            "<table><caption>All six fields at the independently checked interior sample</caption>"
            "<thead><tr><th scope='col'>Field</th><th scope='col'>Physical value</th></tr></thead>"
            f"<tbody>{patch_values}</tbody></table>"
        ),
    })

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
reference_points = reference.points.copy()
deformed = reference.warp_by_vector("displacement", factor=warp_factor, inplace=False)
np.testing.assert_array_equal(reference.points, reference_points)
np.testing.assert_allclose(deformed.points, reference_points + warp_factor * reference.point_data["displacement"],
                           atol=SAMPLE_TOLERANCE, rtol=0)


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
# Use a separate polynomial displacement with $J=X_x-0.25$. Strict export
# fails at the samples with $J\leq 0$ because the stress includes $\log J$.
# With the mask policy, the raw determinant is still a valid numerical
# field. `psi_valid` is zero wherever energy is undefined, and the
# physical stress and energy components at those points are `NaN`.
# VTU and PyVista retain the same cells and per-field validity. A failed
# strict write preserves the previous file when the notebook is rerun.

# %% id="invalid-state"
invalid = manufactured_displacement(
    lambda points: np.column_stack((0.5 * points[:, 0]**2 - 1.25 * points[:, 0], np.zeros(len(points))))
)
masked = check_invalid_samples(d.DataOut(**finite_strain_fields(invalid)), output / "invalid-state.vtu")
invalid_points = int(np.count_nonzero(masked.point_data["psi_valid"] == 0))
print(f"Masked {invalid_points} of {masked.n_points} points. The accepted solution is unchanged.")
assert u.snapshot()[0] == accepted_state[0]
np.testing.assert_array_equal(u.snapshot()[1], accepted_state[1])

if "get_ipython" in globals():
    get_ipython().display_pub.publish({"application/json": {"invalid_points": invalid_points}})

figure(output / "invalid-mask.png", [
    (masked, "J", "Signed area ratio", "J", None, "coolwarm"),
    (masked, "psi_valid", "Energy validity", "0 invalid, 1 valid", (0, 1), "viridis"),
], "The same square shows negative area ratio near the left edge and a zero energy-validity mask there.",
   "Undefined energy is localized by the mask while the signed determinant and mesh remain available.")

# %% [markdown] id="timing"
# ## Initial timing protocol
#
# The numerical verification replays Newton prefixes and the output checks read
# back VTU files. Use the separate
# [timing protocol](https://github.com/dealii/py-dealii/blob/main/docs/tutorials/hyperelastic.md#initial-timing-protocol)
# for performance measurements. The exported fields and their pointwise checks
# describe the accepted solution only.
