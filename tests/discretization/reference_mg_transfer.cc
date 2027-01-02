#include <deal.II/base/mg_level_object.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/lac/vector.h>
#include <deal.II/multigrid/mg_constrained_dofs.h>
#include <deal.II/multigrid/mg_transfer.h>

#include <iomanip>
#include <iostream>
#include <string_view>

namespace
{
  using SerialVector = dealii::Vector<double>;

  void
  write(const SerialVector &values)
  {
    for (const double value : values)
      std::cout << value << ' ';
    std::cout << '\n';
  }
}

int
main(int argc, char **argv)
{
  using namespace dealii;
  if (argc != 2)
    return 1;
  const bool local = std::string_view(argv[1]) == "local";
  Triangulation<2> mesh;
  GridGenerator::hyper_ball(mesh);
  mesh.refine_global(local ? 1 : 2);
  if (local)
    {
      mesh.begin_active()->set_refine_flag();
      mesh.execute_coarsening_and_refinement();
    }
  DoFHandler<2> dh(mesh);
  dh.distribute_dofs(FE_Q<2>(1));
  dh.distribute_mg_dofs();
  MGConstrainedDoFs constraints;
  constraints.initialize(dh);
  constraints.make_zero_boundary_constraints(dh, {0});
  MGTransferPrebuilt<SerialVector> transfer(constraints);
  transfer.build(dh);
  std::cout << std::setprecision(17);
  for (unsigned int level = 1; level < mesh.n_levels(); ++level)
    {
      SerialVector coarse(dh.n_dofs(level - 1)), fine(dh.n_dofs(level));
      for (types::global_dof_index i = 0; i < coarse.size(); ++i)
        {
          coarse = 0;
          coarse[i] = 1;
          transfer.prolongate(level, fine, coarse);
          write(fine);
        }
      for (types::global_dof_index i = 0; i < coarse.size(); ++i)
        coarse[i] = 4. + i / 8.;
      for (types::global_dof_index i = 0; i < fine.size(); ++i)
        fine[i] = (1 + i) / 16.;
      transfer.restrict_and_add(level, coarse, fine);
      write(coarse);
    }

  SerialVector active(dh.n_dofs());
  for (types::global_dof_index i = 0; i < active.size(); ++i)
    active[i] = 1. + i / 16.;
  MGLevelObject<SerialVector> levels(0, mesh.n_levels() - 1);
  transfer.copy_to_mg(dh, levels, active);
  for (unsigned int level = 0; level < mesh.n_levels(); ++level)
    write(levels[level]);
  active = 99.;
  transfer.copy_from_mg(dh, active, levels);
  write(active);
}
