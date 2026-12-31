# %% [markdown] id="intro"
# # Step 6 extension · Transfer a solution and start CG from it
#
# Keep a field through one adaptive mesh change and use it to start a new
# solve. Run `python solution_transfer.py` with the installed runtime and
# compiler, or execute this notebook. This extension uses one mesh change.
# The main Step 6 tutorial starts each of its eight reference solves at zero.
#
# ## Check one transfer on a known field
#
# On two rectangles, Q1 can represent $1+x+2y$ exactly. Refine one
# rectangle to create a hanging interface, and restore the same affine
# boundary data on the new space. Evaluating the polynomial at the new
# support points gives an independent value for every new DoF.
#
# Keep the original DoFHandler. After marking, prepare the triangulation,
# then prepare the transfer while the old field is readable. This snapshots
# its values. Execute one mesh change, redistribute the same element on
# the handler, and create the new space. Construct boundary data against
# that space before calling `interpolate` once. The result is a new
# Function with hanging and boundary constraints restored.
#
# See the [transfer API](https://dealii.github.io/py-dealii/reference/python/#solution-transfer)
# and [cell marking](https://dealii.github.io/py-dealii/reference/python/#cell-data-and-mesh-marking).

# %% id="polynomial"
"""Transfer fields and compare zero and current CG starts on the Step-6 disk."""

import numpy as np
import ufl

import dealii as d


def prepare_transfer(field):
    tria = field.function_space.triangulation
    transfer = d.SolutionTransfer(field)
    tria.prepare_coarsening_and_refinement()
    transfer.prepare()
    return transfer


def adapt_space(space):
    tria, dh, fe = space.triangulation, space.dof_handler, space.finite_element
    tria.execute_coarsening_and_refinement()
    dh.distribute_dofs(fe)
    return d.FunctionSpace(tria, fe, dh)


def polynomial_transfer():
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(tria, [2, 1], (0., 0.), (1., 1.), colorize=True)
    space = d.FunctionSpace(tria, "Q", 1)
    x, y = d.DoFTools.map_dofs_to_support_points(space.dof_handler).T
    field = d.Function(space).assign(1 + x + 2 * y)

    next(iter(tria.active_cells())).set_refine_flag()
    transfer = prepare_transfer(field)
    new_space = adapt_space(space)
    X, Y = ufl.SpatialCoordinate(tria)
    bcs = [d.DirichletBC(new_space, 1 + X + 2 * Y, "on_boundary")]
    result = transfer.interpolate(new_space, bcs=bcs)
    x, y = d.DoFTools.map_dofs_to_support_points(new_space.dof_handler).T
    values = result.snapshot()[1]
    expected = 1 + x + 2 * y
    np.testing.assert_allclose(values, expected, atol=1e-13, rtol=0)
    return new_space, float(np.max(np.abs(values - expected)))


# %% [markdown] id="disk-explanation"
# ## Transfer the Step 6 disk solution
#
# Solve once on the same initial globally refined disk with Q2 and
# `MappingQ1`. Use $k=20$ at quadrature points with $x^2+y^2<1/4$ and $k=1$
# elsewhere, forcing $1$, zero boundary data, and `QGauss(3)`. Mark with the
# same native Kelly indicator and fixed-number fractions used in Step 6.
#
# Reading the old field or its `CellData` after adaptation raises
# `ValueError`. Save detached snapshots before the change to inspect old
# values and their old numbering. Transfer creates coefficients in the
# new numbering and reconstructs the new constrained field.

# %% id="disk-transfer"
CG_OPTIONS = dict(backend="cg", preconditioner="ssor", omega=1.2,
                  rtol=1e-6, atol=0., max_iterations=1000)


def assemble_problem(space, bcs, *, cache_dir=None):
    p, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    x = ufl.SpatialCoordinate(space.triangulation)
    k = ufl.conditional(ufl.lt(ufl.dot(x, x), 0.25), 20., 1.)
    a = k * ufl.inner(ufl.grad(v), ufl.grad(p)) * ufl.dx
    return d.assemble_system(a, v * ufl.dx, bcs, mapping=d.MappingQ1(),
                             quadrature=d.QGauss(3), cache_dir=cache_dir)


def stale_message(access):
    """Record an expected guard failure and let other errors propagate."""
    try:
        access()
    except ValueError as error:
        if "stale" in str(error).lower():
            return str(error)
        raise
    raise AssertionError("Reading data from the old layout should fail")


def transferred_disk(*, cache_dir=None):
    tria = d.Triangulation()
    d.GridGenerator.hyper_ball(tria)
    tria.refine_global(1)
    space = d.FunctionSpace(tria, "Q", 2)
    bcs = [d.DirichletBC(space, 0., 0)]
    field = d.Function(space)
    d.solve(assemble_problem(space, bcs, cache_dir=cache_dir), field, **CG_OPTIONS)
    eta = d.KellyErrorEstimator.estimate(field, mapping=d.MappingQ1(), quadrature=d.QGauss(3))
    d.GridRefinement.refine_and_coarsen_fixed_number(
        tria, eta, refine_fraction=0.30, coarsen_fraction=0.03,
    )

    old_values = field.snapshot()[1]
    old_indicators = np.asarray(eta)
    transfer = prepare_transfer(field)
    new_space = adapt_space(space)
    stale = (stale_message(field.snapshot), stale_message(lambda: np.asarray(eta)))
    bcs = [d.DirichletBC(new_space, 0., 0)]
    transferred = transfer.interpolate(new_space, bcs=bcs)
    return transferred, bcs, stale, len(old_values), len(old_indicators)


# %% [markdown] id="start-explanation"
# ## Compare two starts on the adapted mesh
#
# Assemble once. Solve that system from a zero field and from the transferred
# field using `initial_guess="current"`. The tolerance is
# $10^{-6}\lVert b\rVert_2$ for the same assembled right-hand side in both
# calls. The initial algebraic residual may differ, but the convergence
# threshold does not change.
#
# The transferred snapshot contains physical values, including interpolated
# values at hanging DoFs. CG keeps the free entries and initializes the
# constrained slots from their diagonal equations. Reconstruct the physical
# field after either solve. The comparison below checks the reported initial
# residual from each algebraic start and measures the reconstructed solutions
# on the free rows. For the small SPD free system, the difference must be at
# most $2\,\mathrm{tol}/\lambda_{\min}$, where $\lambda_{\min}$ is the
# smallest eigenvalue of the assembled free block. Both solutions also have
# to satisfy the same physical constraints.
#
# See the [solver report and starting-vector API](https://dealii.github.io/py-dealii/reference/python/#solves-and-reports).

# %% id="compare-starts"
def compare_starts(transferred, bcs, *, cache_dir=None):
    space = transferred.function_space
    system = assemble_problem(space, bcs, cache_dir=cache_dir)
    matrix, rhs = system.matrix, np.asarray(system.rhs)
    physical_start = transferred.snapshot()[1]
    constrained_mask = np.array([system.constraints.is_constrained(i) for i in range(space.n_dofs)])
    constrained = np.flatnonzero(constrained_mask).tolist()
    free = np.flatnonzero(~constrained_mask).tolist()
    np.testing.assert_array_equal(physical_start, system.constraints.distribute(physical_start.tolist()))
    algebraic_start = physical_start.copy()
    algebraic_start[constrained] = rhs[constrained] / [matrix.el(i, i) for i in constrained]
    start_difference = float(np.linalg.norm(physical_start - algebraic_start))
    assert start_difference > 0, "The adapted mesh should have nonzero hanging values"

    zero = d.Function(space)
    cold = d.solve(system, zero, **CG_OPTIONS)
    warm = d.solve(system, transferred, initial_guess="current", **CG_OPTIONS)
    np.testing.assert_allclose(cold.initial_algebraic_residual_norm, np.linalg.norm(rhs), rtol=2e-14)
    np.testing.assert_allclose(warm.initial_algebraic_residual_norm,
                               np.linalg.norm(rhs - matrix @ algebraic_start), rtol=2e-13, atol=2e-13)
    target = cold.residual_tolerance
    assert warm.residual_tolerance == target
    np.testing.assert_allclose(target, CG_OPTIONS["rtol"] * np.linalg.norm(rhs), rtol=2e-14)
    for report in cold, warm:
        assert report.converged and report.algebraic_residual_norm <= target
        assert report.free_residual_norm <= target

    cold_field, warm_field = zero.snapshot()[1], transferred.snapshot()[1]
    for values in cold_field, warm_field:
        np.testing.assert_array_equal(values, system.constraints.distribute(values.tolist()))
    free_matrix = np.array([[matrix.el(i, j) for j in free] for i in free])
    lambda_min = np.linalg.eigvalsh(free_matrix)[0]
    assert lambda_min > 0
    bound = float(2 * target / lambda_min)
    difference = float(np.linalg.norm((warm_field - cold_field)[free]))
    assert difference <= bound
    return cold, warm, difference, bound, start_difference


# %% id="transfer-results"
if __name__ == "__main__":
    polynomial_space, polynomial_error = polynomial_transfer()
    u, bcs, stale, old_dofs, old_cells = transferred_disk()
    cold, warm, difference, bound, start_difference = compare_starts(u, bcs)
    mesh = u.function_space.triangulation
    print(f"Affine test: {polynomial_space.n_dofs} DoFs, max error {polynomial_error:.3e}.")
    print(f"One mesh change: {old_cells} → {mesh.n_active_cells()} cells, "
          f"{old_dofs} → {u.function_space.n_dofs} DoFs.")
    for message in stale:
        print(message)
    print(f"Physical and algebraic transferred starts differ by {start_difference:.3e} in norm.")
    print(f"Free solution difference {difference:.3e}, bound {bound:.3e}.")
    print(f"CG used {cold.iterations} iterations from zero and "
          f"{warm.iterations} from the transferred field.")

    headings = ("CG start", "Initial algebraic residual", "Iterations",
                "Final algebraic residual", "Final free residual", "Shared target")
    rows = [(label, f"{report.initial_algebraic_residual_norm:.6e}", report.iterations,
             f"{report.algebraic_residual_norm:.6e}", f"{report.free_residual_norm:.6e}",
             f"{report.residual_tolerance:.6e}")
            for label, report in [("Zero", cold), ("Transferred field", warm)]]
    try:
        from IPython import get_ipython
    except ImportError:
        def get_ipython():
            return None

    if getattr(get_ipython(), "kernel", None) is None:
        print(" | ".join(headings))
        for row in rows:
            print(" | ".join(map(str, row)))
    else:
        from IPython.display import HTML, display

        header = "<tr>" + "".join(f"<th scope='col'>{label}</th>" for label in headings) + "</tr>"
        body = "".join(f"<tr><th scope='row'>{label}</th>"
                       + "".join(f"<td>{value}</td>" for value in values) + "</tr>"
                       for label, *values in rows)
        display(HTML(f"<table><caption>CG convergence on the same adapted mesh</caption>"
                     f"<thead>{header}</thead><tbody>{body}</tbody></table>"))
        display({"application/json": {
            "polynomial_error": polynomial_error,
            "old_cells": old_cells,
            "adapted_cells": mesh.n_active_cells(),
            "same_target": int(cold.residual_tolerance == warm.residual_tolerance),
        }}, raw=True)
