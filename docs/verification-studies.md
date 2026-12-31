## Methods and references

For the analytical Poisson check, solve $-\Delta u=f$ on the unit square with
zero boundary values. The reference is $u=x(1-x)y(1-y)$, so
$f=2[x(1-x)+y(1-y)]$. Use bilinear Q1 elements on uniform quadrilateral meshes.
The solve uses four Gauss points per direction. The error integral uses seven
points per direction and is repeated with five points to test quadrature
sensitivity.

The $L^2$ norm measures the difference in the field. The $H^1$ seminorm measures
the difference in its gradient. For mesh width $h=1/n$, the observed order is
$\log_2(E_h/E_{h/2})$. The check allows an absolute difference of 0.2 from the
expected orders of two and one. See the [analytic test] and the
[Poisson convergence chapter].

For the adaptive comparison, use
[deal.II Step 6] on a unit disk with homogeneous Dirichlet data. At
quadrature points inside radius $1/2$, the diffusion is 20. Elsewhere it is 1.
The discretization uses Q2, `MappingQ1` and three Gauss points per direction.
There are eight zero-start CG solves. The free route marks the cells from its
own Kelly indicators. The replay route uses the C++ reference's marks.

The comparison aligns degrees of freedom by cell ID and local basis index.
For the reconstructed solution or the action of the sparse system, the error is
$\lVert x_{\mathrm{Python}}-x_{\mathrm{C++}}\rVert_2 /
\max(1,\lVert x_{\mathrm{C++}}\rVert_2)$. The sparse action entry is the maximum
over three fixed-seed probes. The full numerical checks also compare the
right-hand side, sampled local tensors, residuals, estimator, refinement and
boundary and hanging-node constraints. See the [Python check],
[C++ oracle] and [Python teaching chapter].

[analytic test]: https://github.com/dealii/py-dealii/blob/main/tests/integration/test_poisson_example.py
[Poisson convergence chapter]: https://dealii.github.io/py-dealii/tutorials/poisson/#assembly-and-verification
[deal.II Step 6]: https://github.com/dealii/dealii/blob/v9.8.0/examples/step-6/step-6.cc
[Python check]: https://github.com/dealii/py-dealii/blob/main/tests/integration/step6_acceptance.py
[C++ oracle]: https://github.com/dealii/py-dealii/tree/main/tests/reference/step6
[Python teaching chapter]: https://dealii.github.io/py-dealii/tutorials/step-6/

## Reproduce the reference measurements

Run the commands below the study headings in an environment with the installed
runtime and compiler wheels. To reproduce the independent native comparison,
first [build the C++ oracle], then run the full eight-cycle comparison.

The published downloads are generated from the recorded results of scheduled
upstream runs that pass the complete verification gate. The evidence records
the tested revision and the runtime configuration. Measurements from an
earlier revision carry a historical label. The dashboard can show a later
failure or cancellation even when the most recent usable measurements are
historical.

[build the C++ oracle]: https://github.com/dealii/py-dealii/tree/main/tests/reference/step6#build-and-run
