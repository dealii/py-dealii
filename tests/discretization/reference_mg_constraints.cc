#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/multigrid/mg_constrained_dofs.h>
#include <deal.II/multigrid/mg_tools.h>

#include <iostream>
#include <string_view>

int
main(int argc, char **argv)
{
  using namespace dealii;
  if (argc != 2)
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
