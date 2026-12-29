# Verification plan

[Plan](plan.md) · [Contracts](contracts.md) · [Work packages](work-packages.md)

These are proposed acceptance tests. No project build, execution or CI result is claimed here.

## M1 — Verify the compiler independently

Use fixed input arrays, then seeded nonsymmetric gradients and directions. Compare pointwise values in double precision using an initial absolute plus relative tolerance of 2 × 10⁻¹³ for well-scaled fixtures. Record the input, expected and actual output and the first mismatching slot. Revisit tolerances for ill-conditioned tests with a numerical justification.

| Case | Expected result or failure |
| --- | --- |
| Constant density, source, mass and diffusion | Correct rank, slot shapes, scalar coefficient, mass factor and gradient identity |
| [Asymmetric form](contracts.md) | Matrix with distinct cross terms, action [23, 42, −20], contraction 47. Transposition must fail |
| Different slot counts | For v ∂ₓp with both trial gradient components retained, the sole test row is [1, 0] |
| Coefficients and constants | Swap two unequal coefficient fields and check operand order. Change a constant in place and verify that outputs change without recompiling |
| Unsupported input | Reject a facet integral, a second domain, an unsupported element and nonlinear use of a test argument with a useful diagnostic |
| Artifact lifecycle | Concurrent cache miss, corrupted manifest, compile failure followed by retry, incompatible target, and safe use after the originating Python scope exits |

For every rank, compare the emitted expression with direct numerical substitution in UFL. Also use analytic references independent of UFL for the asymmetric and material tests. Include generated-source inspection to confirm that basis indices and integration weights remain in the runtime.

## M2 — Verify assembly and the linear solve

1. On a single affine unit square, the Q1 mass entries are 1/9 on the diagonal, 1/18 for adjacent vertices and 1/36 for opposite vertices. Identify vertices by coordinates. Test the Laplace null mode on the unconstrained cell. Integrate the constant one on a scaled rectangle to detect missing or duplicated weights.
2. On a distorted convex quadrilateral compare against separate, direct C++ FEValues loops at the same quadrature points. Also use a nonsymmetric advection term. Compare local results before scatter and global results after matching DoF numbering.
3. On the unit square prescribe the affine function 1 + x + 2y on the boundary and solve the homogeneous Laplace equation. Check the exact nodal solution, symmetry of the free operator and the residual on free DoFs. For deliberately wrong lifting the test must fail.
4. Use the manufactured solution u = 1 + sin(πx) sin(πy), with f = 2π² sin(πx) sin(πy) and boundary data 1. Run Q1 and Q2 on 8, 16, 32 and 64 cells per axis. Use independent error quadrature and raise its order to check stability. Report the last two log₂ error ratios. Target orders k+1 in L² and k in the H¹ seminorm, initially allowing 0.2 below the expected asymptotic rates. Tighten the linear tolerance until algebraic error no longer affects the slopes.

For assembly comparisons on small well-scaled fixtures, start with a relative norm error below 10⁻¹¹ using max(1, reference norm) as denominator. Record the free residual, boundary violation and solver tolerance separately.

## M3 — Verify both variations and Newton

For the [proposed energy](plan.md), write J = det F > 0 and H for a directional gradient. A separate reference uses

$$
P = \mu F + (\lambda \log J - \mu) F^{-T},
$$

$$
DP[H] = \mu H + \lambda (F^{-T} : H) F^{-T}
        - (\lambda \log J - \mu) F^{-T} H^T F^{-T}.
$$

At the identity the energy and first stress vanish. Test a rigid rotation, uniaxial stretch, simple shear and general positive-determinant gradients. Compare the first variation against P contracted with a test gradient and the second against DP[H] contracted with the same gradient. Include a distinct trial gradient to reveal index permutations. Run pointwise tests in two and three dimensions before claiming any 3D runtime support.

For two independent homogeneous increments h and z, use the same quadrature for energy, residual and tangent throughout each test.

- Check that the absolute remainder in Π(u + εh) − Π(u) − ε R(u)[h] decreases quadratically over a range of step sizes.
- Compare the centered difference of the residual at u ± εh with K(u)h. Sweep ε from 10⁻¹ to 10⁻⁷ for normalized directions, discard inadmissible states and report the truncation and roundoff regimes. Check hᵀKz = zᵀKh on free DoFs.
- Prescribe an admissible affine displacement on the entire boundary for a patch test. Then run the left/right displacement example with free top and bottom. Compare automatic and supplied tangents at the same initial state. Record residual history, accepted step lengths, minimum sampled J and boundary mismatch.
- Exercise a trial update with J ≤ 0. Verify rejection before taking a logarithm and preservation of the accepted state. Verify a useful error when no admissible step is found. Increase quadrature order until selected energies and reactions stabilize.

## M4 — Three independent operator paths

Compare the assembled matrix product, FEValues integration of the directional UFL form, and MatrixFree evaluation of that form. Fix the mesh, mapping, element, point order, weights, constraints, state and direction. Compare on free DoFs. Start with a constant direction where admissible, then seeded random directions. Cover scalar and vector fields, a distorted mesh and a cell count that leaves inactive SIMD lanes.

Use the M2 norm criterion as a starting point. Repeat after changing the state and a material constant. Confirm that the action path can run without allocating a global sparse matrix. Report setup, coefficient sampling, kernel evaluation, contraction and scatter costs separately where measurable.

## M5 — Reproducibility and support

- Require a pinned stable deal.II configuration on each change and a scheduled compatibility check against a recorded development revision. Test with the historical Python bindings disabled. Add a separate coexistence check when available.
- Run the pure symbolic tests independently of the native build. Install into a clean environment and execute both examples outside the source tree. Check diagnostics for a missing JIT compiler and a mismatched runtime.
- For performance studies record hardware, compiler, flags, package versions, cell count, degree, quadrature and thread count. Separate first compilation, warm cache load, repeated assembly and repeated application. Compare with a direct deal.II reference at matching numerical accuracy. Report repeated timings and variability before setting any performance threshold.
- Publish a support table distinguishing tested combinations, skipped configurations and future targets. Review dependency licensing, project licensing and distribution of native libraries before a first release.
