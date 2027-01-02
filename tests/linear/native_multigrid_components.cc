#include "multigrid/components.h"

#include <deal.II/base/mg_level_object.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/sparsity_pattern.h>

#include <cmath>
#include <memory>
#include <stdexcept>

namespace
{
  using dealii::FullMatrix;
  using dealii::SparsityPattern;
  using namespace py_dealii::multigrid;

  void
  compare(const Vector &actual, const Vector &expected)
  {
    Vector error(actual);
    error -= expected;
    if (error.linfty_norm() > 1e-13)
      throw std::runtime_error("multigrid component differs from direct native evaluation");
  }
}

int main()
{
  SparsityPattern pattern(3, 3, 3);
  for (unsigned int i = 0; i < 3; ++i)
    for (unsigned int j = 0; j < 3; ++j)
      pattern.add(i, j);
  pattern.compress();
  auto matrix = std::make_shared<Matrix>(pattern);
  const double entries[3][3] = {{4., 1., -1.}, {2., 5., 1.}, {0., 2., 6.}};
  for (unsigned int i = 0; i < 3; ++i)
    for (unsigned int j = 0; j < 3; ++j)
      matrix->set(i, j, entries[i][j]);
  const LevelMatrix owner{matrix, [] {}};
  const Vector rhs{2., -1., 3.};
  const Vector initial{.3, -.7, .4};

  FullMatrix<double> dense;
  dense.copy_from(*matrix);
  CoarseSolver coarse_reference;
  coarse_reference.initialize(dense);
  Vector expected(3);
  coarse_reference(2, expected, rhs);
  Householder coarse;
  coarse.initialize(owner);
  compare(coarse.solve(2, rhs), expected);

  const double omega = 1.2;
  SOR reference;
  reference.initialize(*matrix, SOR::AdditionalData(omega));
  Smoother smoother(1, false, false);
  smoother.initialize(2, {owner, owner}, SOR::AdditionalData(omega));

  reference.vmult(expected, rhs);
  compare(smoother.apply(3, rhs), expected);
  expected = initial;
  reference.step(expected, rhs);
  compare(smoother.smooth(2, initial, rhs), expected);
  smoother.set_transpose(true);
  Vector reverse(initial);
  reference.Tstep(reverse, rhs);
  compare(smoother.smooth(2, initial, rhs), reverse);
  reverse -= expected;
  if (reverse.linfty_norm() < 1e-3)
    throw std::runtime_error("test matrix does not distinguish the sweep directions");

  smoother.set_steps(2);
  smoother.set_symmetric(true);
  expected = initial;
  reference.step(expected, rhs);
  reference.Tstep(expected, rhs);
  compare(smoother.smooth(2, initial, rhs), expected);
  reference.vmult(expected, rhs);
  reference.Tstep(expected, rhs);
  compare(smoother.apply(2, rhs), expected);
}
