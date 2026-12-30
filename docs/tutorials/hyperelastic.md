# Compressible hyperelasticity in two dimensions

The runnable [example](../../examples/hyperelastic/hyperelastic.py) solves the
plan's intrinsic 2D neo-Hookean problem through public `d.solve`. It uses serial
UMFPACK, a Q1 geometry mapping, and a two-component Q2 field on a 16 × 16
quadrilateral unit square. This is a two-dimensional constitutive law, not a
plane-stress reduction of a 3D law. Material constants are illustrative.

## Build and run

Follow the [package installation instructions](poisson.md#install-the-two-distributions).
Build each distribution from its own package directory in a local virtual
environment. Select a complete deal.II CMake package with UMFPACK and a matching
C++ compiler. On a cluster use the configured `PY_DEALII_PYTHON` and
`PY_DEALII_DEAL_II_DIR`, an active compute allocation and at most six build jobs.
Keep shared dependency installations read-only. The
[development status](../development-status.md) distinguishes tested versions
and records the observed build requirements.

From the repository root, after installation:

```bash
repo="$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
mkdir -p "$repo/build/hyperelastic"
cd /tmp
"$repo/.venv/bin/python" "$repo/examples/hyperelastic/hyperelastic.py" \
  --cache-dir "$repo/build/hyperelastic/jit" \
  --json "$repo/build/hyperelastic/q2.json"
"$repo/.venv/bin/python" "$repo/examples/hyperelastic/hyperelastic.py" \
  --cells 4 --degree 1 --cache-dir "$repo/build/hyperelastic/jit" \
  --json "$repo/build/hyperelastic/q1.json"
"$repo/.venv/bin/python" -m pytest -q "$repo/examples/hyperelastic/test_acceptance.py"
cd "$repo"
```

JIT requires `c++` on `PATH`. To use a ccache compiler wrapper, pass its absolute
path with `--compiler` for this example. The scalar timing script also invokes
`d.apply`, whose JIT currently selects `c++` from `PATH`; put the wrapper there
for that measurement. No source-tree import path is needed.

## Potential and boundary conditions

With $F=I+\nabla u$, $J=\det F>0$, $\mu=1.7$ and $\lambda=2.4$, use

$$
\psi(F)=\frac\mu2(F:F-2)-\mu\log J+\frac\lambda2(\log J)^2,
\qquad \Pi(u)=\int_\Omega\psi(F)\,dX.
$$

The left side (boundary ID 0) has displacement $(0,0)$ and the right side
(ID 1) has $(0.05,0)$. Both components are prescribed there. Top and bottom
have natural zero traction; no boundary integral or extra constraint is added.
The solution is nonuniform near the clamped sides.

```python
mesh = d.Triangulation()
d.GridGenerator.subdivided_hyper_rectangle(mesh, [16, 16], (0., 0.), (1., 1.), colorize=True)
V = d.VectorFunctionSpace(mesh, "Q", 2)
u = d.Function(V)
v, du = ufl.TestFunction(V), ufl.TrialFunction(V)
F = ufl.Identity(2) + ufl.grad(u)
logJ = ufl.ln(ufl.det(F))
Pi = (1.7/2*(ufl.inner(F, F)-2) - 1.7*logJ + 2.4/2*logJ**2)*ufl.dx
R = ufl.derivative(Pi, u, v)
K = ufl.derivative(R, u, du)
bcs = [d.DirichletBC(V, (0., 0.), 0), d.DirichletBC(V, (.05, 0.), 1)]
report = d.solve(R == 0, u, bcs=bcs, J=K, quadrature=d.QGauss(6),
                 atol=1e-11, rtol=1e-10, cache_dir="build/hyperelastic/jit")
```

Imports are `import dealii as d` and `import ufl`. Omit `J=K` to request the
UFL derivative automatically. The script starts both variants from the same
zero coefficient vector; the solver first distributes the nonzero boundary
data. Their final displacement vectors must agree within `1e-11` in maximum
absolute norm.

## Numerical acceptance

The example exits with an exception on a failed check and prints `PASS` only
after verification. `SolveReport.converged` alone is insufficient. Residuals
are norms on free DoFs; constrained reaction entries are excluded.

| Check | Acceptance |
| --- | --- |
| Reassembled residual from the UFL variation | Norm below `1e-9` |
| Independently written stress $P=\mu F+(\lambda\log J-\mu)F^{-T}$ | Free residual below `1e-9`; difference from variation below `1e-11` |
| Boundary data after distributing constraints | Maximum mismatch below `1e-13` |
| Same final field with QGauss(8), after QGauss(6) Newton | Stress residual below `2e-8`; energy difference below `2e-10` |
| Centered energy difference at the initial constrained state, seeded homogeneous direction, step `1e-6` | Difference from analytic stress contraction below `2e-8` |
| Both Jacobians | Maximum solution difference below `1e-11` |

Newton uses residual backtracking: defaults are reduction `0.5`, sufficient
decrease `1e-4`, at most 20 backtracks and 50 accepted iterations. The script
sets `atol=1e-11`, `rtol=1e-10`. It requires strict decrease of accepted residual
norms and a net energy decrease, allowing an energy increase up to `5e-14`
times `max(1, max(abs(energy)))` for roundoff. Energy is measured by replaying
each iteration-limited prefix from the same initial field through the public
solver, including its initial constraint distribution. These extra solves are
verification overhead and must not be used as a solver timing benchmark.

The six-point default is deliberate: the original four-point Q2 solve met its
algebraic tolerance but its refined residual was `2.51e-8`, failing the
independent `2e-8` limit. Higher quadrature resolved this without weakening the
criterion. Neither rule proves positivity between sampled points. Checked
kernels reject inadmissible sampled states, but this script does not report a
minimum sampled determinant or prove global injectivity.

The [acceptance tests](../../examples/hyperelastic/test_acceptance.py) reject
large, NaN and infinite metrics. A separate native test solves a small problem,
reassembles the analytic stress residual and perturbs one free DoF while
preserving all boundary values: the equilibrium check must then fail.

## Initial timing protocol

Run [timing.py](../../examples/hyperelastic/timing.py) with installed packages.
Use a fixed CPU affinity on the target machine and record that choice privately.
Keep thread counts at one as above. Save compiler version, deal.II revision,
CMake cache/flags, CPU model and ccache statistics alongside the JSON.

```bash
repo="$PWD"
cd /tmp
"$repo/.venv/bin/python" "$repo/examples/hyperelastic/timing.py" \
  --cells 16 --degree 2 --repeat 5 \
  --cache-dir "$repo/build/hyperelastic/timing-jit" \
  --json "$repo/build/hyperelastic/timing.json"
cd "$repo"
```

The scalar fixture uses Q2, QGauss(4), state seed 42, direction seed 815 and
$(1+u^2)vp+\nabla v\cdot\nabla p$, with homogeneous left/right increments.
It checks assembled product against both action paths to relative norm `1e-11`
before measuring. It records every sample, median and range for:

- Cold JIT binding with a new empty artifact directory for every sample.
  This includes lowering, source generation, toolchain discovery, compilation
  and loading. ccache remains enabled; machine filesystem caches are uncontrolled.
- Warm rebind of the same form against populated artifacts, including lowering
  and compiler/cache lookup; and separately `BoundForm.prepare()` snapshots.
- Assembly from an already bound form, including snapshotting and sparse matrix
  creation, without another symbolic lowering pass.
- Public scalar FEValues and MatrixFree application, including warm lookup,
  snapshots, setup, packing, integration and scatter. These APIs rebuild their
  execution setup per call; these are not isolated kernel or persistent-operator timings.

There are no speed thresholds and no claim that one path is faster. Repeat in
fresh processes and on larger meshes before drawing performance conclusions.
No handwritten deal.II speed baseline, nonlinear vector-action timing or
per-stage native profiling is included.
