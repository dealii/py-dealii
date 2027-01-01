#include "linear/block_ssor_layout.h"
#include "linear/serial_system.h"

#include <deal.II/fe/fe_dgq.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>

namespace
{
  void require(bool condition, const char *message)
  {
    if (!condition)
      throw std::runtime_error(message);
  }
}

int main()
{
  using namespace dealii;
  using namespace py_dealii::linear;
  constexpr double coefficients[][4] = {
    {8., 1., 0., 1.}, {-2., 5., 1., 0.}, {1., 0., 6., 0.}, {0., 2., 0., 7.},
  };
  DynamicSparsityPattern sparse_graph(4), dense_graph(4);
  for (unsigned int i = 0; i < 4; ++i)
    for (unsigned int j = 0; j < 4; ++j)
      {
        if (coefficients[i][j] != 0.)
          sparse_graph.add(i, j);
        dense_graph.add(i, j);
      }
  SparsityPattern sparse_pattern, dense_pattern;
  sparse_pattern.copy_from(sparse_graph);
  dense_pattern.copy_from(dense_graph);
  auto sparse = std::make_shared<SparseMatrix<double>>(sparse_pattern);
  SparseMatrix<double> dense(dense_pattern);
  for (unsigned int i = 0; i < 4; ++i)
    for (unsigned int j = 0; j < 4; ++j)
      if (coefficients[i][j] != 0.)
        {
          sparse->set(i, j, coefficients[i][j]);
          dense.set(i, j, coefficients[i][j]);
        }

  const BlockSSORData settings(2, 0.8);
  NativeBlockSSOR native;
  native.initialize(dense, settings);
  const auto configured = std::make_shared<BlockSSORSetup>(sparse, [] {}, settings);
  const std::vector<double> rhs_values{1., 2., 3., 4.};
  const Vector<double> rhs(rhs_values.begin(), rhs_values.end());
  Vector<double> action(4);
  native.vmult(action, rhs);
  const auto result = configured->apply(rhs_values);
  for (unsigned int i = 0; i < 4; ++i)
    require(std::abs(action[i] - result[i]) <= 1e-14, "BlockSSOR sparse action differs from native action");

  SolverControl control(25, 1e-12);
  GMRESData data(10);
  data.use_default_residual = false;
  SolverGMRES<Vector<double>> gmres(control, data);
  Vector<double> native_solution(4);
  gmres.solve(dense, native_solution, rhs, native);

  SerialSolveOptions options{"gmres"};
  options.additional_data = data;
  options.gmres = GMRESOptions{"block_ssor", std::nullopt, 0., 1e-12, 25, configured};
  AffineConstraints<double> constraints;
  constraints.close();
  Vector<double> solution;
  const auto report = solve_serial(*sparse, rhs, constraints, options, solution);
  for (unsigned int i = 0; i < 4; ++i)
    require(std::abs(native_solution[i] - solution[i]) <= 1e-13, "BlockSSOR GMRES differs from native GMRES");
  require(report.residual_norm && *report.residual_norm <= 1e-12, "BlockSSOR GMRES missed true residual");

  Triangulation<2> tria;
  GridGenerator::subdivided_hyper_cube(tria, 2);
  FE_DGQ<2> element(1);
  DoFHandler<2> dofs(tria);
  dofs.distribute_dofs(element);
  require(infer_block_ssor_cell_size(dofs) == 4, "DGQ1 should infer four DoFs per cell");
  std::vector<types::global_dof_index> permutation(dofs.n_dofs());
  for (types::global_dof_index i = 0; i < dofs.n_dofs(); ++i)
    permutation[i] = i;
  std::swap(permutation[0], permutation[4]);
  dofs.renumber_dofs(permutation);
  bool rejected = false;
  try
    {
      (void)infer_block_ssor_cell_size(dofs);
    }
  catch (const std::invalid_argument &)
    {
      rejected = true;
    }
  require(rejected, "DG block inference accepted interleaved cells with the same divisibility");
}
