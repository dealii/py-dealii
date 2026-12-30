#include <deal.II/base/function_lib.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/vector.h>
#include <deal.II/numerics/matrix_tools.h>
#include <deal.II/numerics/vector_tools.h>

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <map>

namespace
{
  void
  print_state(const dealii::SparseMatrix<double> &matrix,
              const dealii::Vector<double> &solution,
              const dealii::Vector<double> &rhs)
  {
    for (unsigned int i = 0; i < matrix.m(); ++i)
      for (unsigned int j = 0; j < matrix.n(); ++j)
        std::cout << matrix.el(i, j) << ' ';
    std::cout << '\n';
    for (const auto value : solution)
      std::cout << value << ' ';
    std::cout << '\n';
    for (const auto value : rhs)
      std::cout << value << ' ';
    std::cout << '\n';
  }
}

int
main()
{
  dealii::Triangulation<2> tria;
  dealii::GridGenerator::subdivided_hyper_rectangle(tria, {2, 2},
                                                   dealii::Point<2>(0, 0),
                                                   dealii::Point<2>(1, 1), true);
  dealii::DoFHandler<2> dofs(tria);
  const dealii::FE_Q<2> element(1);
  dofs.distribute_dofs(element);

  const auto n = dofs.n_dofs();
  dealii::DynamicSparsityPattern dynamic(n, n);
  dealii::DoFTools::make_sparsity_pattern(dofs, dynamic);
  dealii::SparsityPattern pattern;
  pattern.copy_from(dynamic);
  dealii::SparseMatrix<double> matrix(pattern);
  for (const auto &entry : pattern)
    {
      const auto i = entry.row();
      const auto j = entry.column();
      matrix.set(i, j, i == j ? (i == 0 ? 0. : i + 2.) : -(std::min(i, j) + 1.) / 16.);
    }

  std::map<dealii::types::global_dof_index, double> prescribed;
  dealii::VectorTools::interpolate_boundary_values(
    dofs, 0, dealii::Functions::ConstantFunction<2>(1.25), prescribed);
  dealii::Vector<double> solution(n), rhs(n);
  for (unsigned int i = 0; i < n; ++i)
    {
      solution(i) = -2. * i - 1.;
      rhs(i) = 5. + i;
    }
  std::cout << std::setprecision(17);
  print_state(matrix, solution, rhs);
  dealii::MatrixTools::apply_boundary_values(prescribed, matrix, solution, rhs, true);
  print_state(matrix, solution, rhs);
}
