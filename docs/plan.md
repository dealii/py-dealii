# Project plan

[Overview](../README.md) · [Contracts](contracts.md) · [Work packages](work-packages.md) · [Verification](verification.md)

## Goals and agreed direction

A scientist should be able to start with the [Poisson example](../README.md), replace the scalar field with a displacement, write a stored energy and solve for equilibrium without writing a cell loop. At every stage they should be able to inspect the space, the form, the assembled quantities and solver diagnostics.

- Keep this project independent of the deal.II source tree. Build the runtime against a separately installed deal.II through its public CMake interface. Keep the existing `PyDealII` bindings independent.
- Follow the variational style of [classic DOLFIN](https://olddocs.fenicsproject.org/dolfin/2019.1.0/python/demos/poisson/demo_poisson.py.html) and [Firedrake](https://www.firedrakeproject.org/solving-interface.html). Use real UFL forms. Allow deal.II-specific extensions. Compatibility with arbitrary existing scripts is outside the initial scope.
- Generate specialized C++ for pointwise expressions from the first working prototype. Keep quadrature, local basis loops and global operations in a precompiled C++ runtime. A single symbolic description should support assembly and matrix-free action.
- Start with serial deal.II linear algebra. Keep solver and storage choices outside the form compiler.
- Deliver scalar Poisson first. The next scientific target is hyperelasticity with both variations computed by UFL.

## Proposed first configuration

Use real double precision, a two-dimensional unit square, quadrilateral cells, a Q1 geometry mapping and continuous H¹ fields. Start with scalar `FE_Q(k)` for k = 1, 2 and its two-component `FESystem` counterpart. Represent the geometry and the field with separate element descriptors. Accept a single mesh, volume integrals over the whole domain, numeric constants, discrete coefficients, physical coordinates and strong Dirichlet conditions. Expose a quadrature override in points per coordinate direction.

The working names are `py-dealii` for the distribution and `dealii` for the module. The examples specify behavior under discussion. They carry no package availability or compatibility guarantee.

## Second example — finite strain from a potential

Consider a compressible neo-Hookean material in a reference domain. Start with a two-dimensional model and prescribed displacements. The top and bottom have zero traction. This choice exercises nonzero essential data without requiring boundary integrals. The material parameters are illustrative.

```python
import dealii as d
import ufl

mesh = d.UnitSquareMesh(16, 16)
V = d.VectorFunctionSpace(mesh, "Q", 2)
u = d.Function(V)
v, du = ufl.TestFunction(V), ufl.TrialFunction(V)
mu = d.Constant(mesh, 1.7)
lam = d.Constant(mesh, 2.4)

F = ufl.Identity(2) + ufl.grad(u)
logJ = ufl.ln(ufl.det(F))
psi = mu / 2 * (ufl.inner(F, F) - 2) - mu * logJ + lam / 2 * logJ**2
Pi = psi * ufl.dx
R = ufl.derivative(Pi, u, v)
K = ufl.derivative(R, u, du)

bcs = [d.DirichletBC(V, (0.0, 0.0), "left"),
       d.DirichletBC(V, (0.05, 0.0), "right")]
d.solve(R == 0, u, bcs=bcs, J=K)
```

At the same state, users should be able to assemble the energy, residual or tangent separately. Omitting `J` should request the UFL derivative of the residual with respect to the supplied unknown. A trial direction is distinct from the current state. The solver must report convergence, the residual norm and failures including inadmissible trial states.

## Milestones

| Gate | Reviewable result | Evidence required to proceed |
| --- | --- | --- |
| M0 — Design | Agreed API examples, field ordering, kernel boundary and reference fixtures | Decisions D1–D5 below recorded with examples and named owners |
| M1 — Pointwise compiler | Compile forms without a mesh traversal | Mass, diffusion and nonsymmetric contractions pass independent tests. Rebinding a constant reuses code |
| M2 — Poisson | Execute the README example on a serial deal.II installation | Independent local and global comparisons, boundary lifting, manufactured convergence and installation smoke test |
| M3 — Energy to equilibrium | Execute the finite-strain example | Both variations verified, admissible Newton steps, affine patch and nonuniform solution tests |
| M4 — Operator equivalence | Apply a linearized form without assembling a matrix | Agreement between assembled product, ordinary quadrature action and MatrixFree, with consistent constraints |
| M5 — First release review | Rebuild from a clean checkout and run both examples | Document supported versions, packaging, diagnostics, limitations, licensing and measured costs |

These gates describe integration order. The [work packages](work-packages.md) identify tasks that can proceed independently before each gate.

## Decisions for the next planning session

| ID | Question and suggested starting point | Evidence or decision needed |
| --- | --- | --- |
| D1 | How should Python objects participate in UFL? Try a UFL-compatible object with a strongly owned native handle. | Demonstrate direct calls to `SpatialCoordinate`, `TrialFunction`, `derivative` and `action`. Check lifetimes and identity after reassignment. Decide how much native access to expose. |
| D2 | How should the extension be built? Compare pybind11 and nanobind with a CMake-based Python build. | Select the binding library, minimum Python and deal.II versions, tested UFL pin and initial Linux compiler. Record installation requirements. |
| D3 | What crosses the kernel boundary? Start with contiguous scalar buffers and a versioned C interface. | Agree on a concrete manifest and a small asymmetric fixture. Compare scalar calls with batched points before committing to a SIMD layout. |
| D4 | How should integration and constraints be exposed? Start with explicit quadrature control and separate raw and constrained assembly. | Confirm boundary marker conventions, quadrature defaults and the observable representation of constrained rows. |
| D5 | Which solver behavior belongs in the first public example? Start with a serial robust reference solve and damped Newton. | Select an available linear solver, convergence criteria, failure behavior and return type. Confirm the constitutive law and 2D interpretation. |

## Subsequent directions

Decide the priority of 3D hexahedra, adaptive refinement and solution transfer, exterior and interior facets, mixed spaces, and distributed algebra after M4. For each extension, first add a representative weak form and a numerical reference. For example, local refinement requires hanging-node constraints and a rule for invalidating stale spaces. Interior facets require two traces, orientation and a face ownership rule. MPI requires explicit communicators, vector synchronization and a cache policy across ranks.

Keep one repository for Python, compilation, runtime, tests and documentation. Propose additions to deal.II itself only when a missing public capability can be demonstrated by a standalone C++ caller.
