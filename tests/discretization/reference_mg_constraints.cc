#include <deal.II/base/quadrature_lib.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/multigrid/mg_constrained_dofs.h>
#include <deal.II/multigrid/mg_tools.h>

#include <iomanip>
#include <iostream>
#include <string_view>

namespace
{
  using namespace dealii;

  // Direct level and interface scatter from step-16 in deal.II v9.8.0,
  // with an asymmetric advection term to make row/column orientation visible.
  void print_matrices(const DoFHandler<2> &dofs, const MGConstrainedDoFs &constraints)
  {
    FEValues<2> fe(dofs.get_fe(), QGauss<2>(2),
                   update_values | update_gradients | update_JxW_values);
    const auto n = dofs.get_fe().n_dofs_per_cell();
    FullMatrix<double> local(n, n);
    std::vector<types::global_dof_index> indices(n);
    std::cout << std::setprecision(17);
    for (unsigned int level = 0; level < dofs.get_triangulation().n_levels(); ++level)
      {
        const auto size = dofs.n_dofs(level);
        DynamicSparsityPattern ordinary(size, size), interface(size, size);
        MGTools::make_sparsity_pattern(dofs, ordinary, level);
        MGTools::make_interface_sparsity_pattern(dofs, constraints, interface, level);
        SparsityPattern ordinary_pattern, interface_pattern;
        ordinary_pattern.copy_from(ordinary);
        interface_pattern.copy_from(interface);
        SparseMatrix<double> matrix(ordinary_pattern), edge_matrix(interface_pattern);

        AffineConstraints<double> level_constraints;
        for (const auto i : constraints.get_boundary_indices(level))
          level_constraints.constrain_dof_to_zero(i);
        for (const auto i : constraints.get_refinement_edge_indices(level))
          level_constraints.constrain_dof_to_zero(i);
        level_constraints.close();
        for (auto cell = dofs.begin(level); cell != dofs.end(level); ++cell)
          {
            cell->get_mg_dof_indices(indices);
            fe.reinit(cell);
            local = 0;
            for (const auto q : fe.quadrature_point_indices())
              for (unsigned int i = 0; i < n; ++i)
                for (unsigned int j = 0; j < n; ++j)
                  local(i, j) += (fe.shape_grad(i, q) * fe.shape_grad(j, q) +
                                  fe.shape_value(i, q) *
                                    (1.7 * fe.shape_grad(j, q)[0] -
                                     0.3 * fe.shape_grad(j, q)[1]) +
                                  0.2 * fe.shape_value(i, q) * fe.shape_value(j, q)) * fe.JxW(q);

            level_constraints.distribute_local_to_global(local, indices, matrix);
            for (unsigned int i = 0; i < n; ++i)
              for (unsigned int j = 0; j < n; ++j)
                if (constraints.is_interface_matrix_entry(level, indices[i], indices[j]))
                  edge_matrix.add(indices[i], indices[j], local(i, j));
          }
        std::cout << level << ' ' << size << '\n';
        for (types::global_dof_index i = 0; i < size; ++i)
          {
            for (types::global_dof_index j = 0; j < size; ++j)
              std::cout << matrix.el(i, j) << ' ' << edge_matrix.el(i, j) << ' ';
            std::cout << '\n';
          }
      }
  }
}

int
main(int argc, char **argv)
{
  using namespace dealii;
  if (argc != 2 && argc != 3)
    return 1;

  Triangulation<2> tria;
  GridGenerator::hyper_ball(tria);
  tria.refine_global(std::string_view(argv[1]) == "local" ? 1 : 2);
  if (std::string_view(argv[1]) == "local")
    {
      tria.begin_active()->set_refine_flag();
      tria.execute_coarsening_and_refinement();
    }
  DoFHandler<2> dofs(tria);
  dofs.distribute_dofs(FE_Q<2>(1));
  dofs.distribute_mg_dofs();
  MGConstrainedDoFs constraints;
  constraints.initialize(dofs);
  constraints.make_zero_boundary_constraints(dofs, {0});
  if (argc == 3)
    {
      print_matrices(dofs, constraints);
      return 0;
    }
  for (unsigned int level = 0; level < tria.n_levels(); ++level)
    {
      const auto size = dofs.n_dofs(level);
      DynamicSparsityPattern ordinary(size, size), interface(size, size);
      MGTools::make_sparsity_pattern(dofs, ordinary, level);
      MGTools::make_interface_sparsity_pattern(dofs, constraints, interface, level);
      const auto &boundary = constraints.get_boundary_indices(level);
      const auto &edge = constraints.get_refinement_edge_indices(level);
      std::cout << level << ' ' << size << '\n';
      for (types::global_dof_index i = 0; i < size; ++i)
        {
          std::cout << boundary.is_element(i) << edge.is_element(i) << ' ';
          for (types::global_dof_index j = 0; j < size; ++j)
            std::cout << ordinary.exists(i, j) << interface.exists(i, j)
                      << constraints.is_interface_matrix_entry(level, i, j);
          std::cout << '\n';
        }
    }
}
