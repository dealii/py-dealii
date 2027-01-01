#include <deal.II/base/quadrature_lib.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/grid/grid_generator.h>

#include <array>
#include <iomanip>
#include <iostream>
#include <string_view>
#include <vector>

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

  const FE_Q<2> element(1);
  DoFHandler<2> dofs(tria);
  dofs.distribute_dofs(element);
  dofs.distribute_mg_dofs();
  FEValues<2> evaluation(element, QGauss<2>(2), update_gradients | update_JxW_values);
  std::cout << std::setprecision(17);
  for (unsigned int level = 0; level < tria.n_levels(); ++level)
    for (auto cell = dofs.begin_mg(level); cell != dofs.end_mg(level); ++cell)
      {
        std::vector<types::global_dof_index> indices(element.n_dofs_per_cell());
        cell->get_mg_dof_indices(indices);
        evaluation.reinit(cell);
        std::array<std::array<double, 4>, 4> stiffness{};
        for (const auto q : evaluation.quadrature_point_indices())
          for (const auto i : evaluation.dof_indices())
            for (const auto j : evaluation.dof_indices())
              stiffness[i][j] += (evaluation.shape_grad(i, q) * evaluation.shape_grad(j, q)) *
                                 evaluation.JxW(q);

        std::cout << level << ' ' << dofs.n_dofs(level) << ' ' << cell->id().to_string();
        for (const auto index : indices)
          std::cout << ' ' << index;
        for (const auto &row : stiffness)
          for (const auto value : row)
            std::cout << ' ' << value;
        std::cout << '\n';
      }
}
