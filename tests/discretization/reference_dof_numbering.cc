#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_renumbering.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/grid/grid_generator.h>

#include <iostream>
#include <string_view>
#include <vector>

namespace
{
  using namespace dealii;
  using Indices = std::vector<types::global_dof_index>;

  void
  print(std::string_view label, const Indices &values)
  {
    std::cout << label;
    for (const auto i : values)
      std::cout << ' ' << i;
    std::cout << '\n';
  }

  template <class Renumber>
  void
  reorder(std::string_view label,
          DoFHandler<2> &layout,
          const FESystem<2> &element,
          const Renumber &renumber)
  {
    layout.distribute_dofs(element);
    std::vector<Indices> before(layout.get_triangulation().n_active_cells(),
                                Indices(element.n_dofs_per_cell()));
    for (const auto &cell : layout.active_cell_iterators())
      cell->get_dof_indices(before[cell->active_cell_index()]);
    renumber(layout);

    Indices permutation(layout.n_dofs());
    Indices after(element.n_dofs_per_cell());
    for (const auto &cell : layout.active_cell_iterators())
      {
        cell->get_dof_indices(after);
        for (unsigned int local = 0; local < element.n_dofs_per_cell(); ++local)
          permutation[before[cell->active_cell_index()][local]] = after[local];
      }
    print(label, permutation);
  }
}

int
main()
{
  using namespace dealii;
  Triangulation<2> mesh;
  GridGenerator::subdivided_hyper_rectangle(
    mesh, {3, 2}, Point<2>(0., 0.), Point<2>(3., 1.));
  const FESystem<2> element(FE_Q<2>(2), 2, FE_Q<2>(1), 1);
  DoFHandler<2> layout(mesh);
  layout.distribute_dofs(element);
  print("components", DoFTools::count_dofs_per_fe_component(layout));
  print("grouped_components", DoFTools::count_dofs_per_fe_component(layout, false, {1, 1, 0}));
  print("blocks", DoFTools::count_dofs_per_fe_block(layout));
  print("grouped_blocks", DoFTools::count_dofs_per_fe_block(layout, {1, 1, 0}));

  reorder("component_wise", layout, element,
          [](auto &current) { DoFRenumbering::component_wise(current); });
  reorder("component_grouped", layout, element,
          [](auto &current) {
            DoFRenumbering::component_wise(current, std::vector<unsigned int>{1, 1, 0});
          });
  reorder("block_wise", layout, element,
          [](auto &current) { DoFRenumbering::block_wise(current); });
}
