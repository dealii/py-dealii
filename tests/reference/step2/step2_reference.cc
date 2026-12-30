#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_renumbering.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/sparsity_pattern.h>

#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>

namespace
{
  using namespace dealii;

  void
  print_snapshot(const DoFHandler<2> &handler)
  {
    DynamicSparsityPattern dynamic(handler.n_dofs());
    DoFTools::make_sparsity_pattern(handler, dynamic);
    SparsityPattern pattern;
    pattern.copy_from(dynamic);

    std::cout << handler.n_dofs() << ' ' << pattern.n_nonzero_elements() << ' '
              << pattern.bandwidth() << '\n';
    std::vector<Point<2>> points;
    DoFTools::map_dofs_to_support_points(MappingQ1<2>(), handler, points);
    for (const auto &point : points)
      std::cout << point[0] << ' ' << point[1] << '\n';
    for (const auto &entry : pattern)
      std::cout << entry.row() << ' ' << entry.column() << '\n';
  }
} // namespace

int
main()
{
  using namespace dealii;
  const Point<2> center(1, 0);
  constexpr double inner_radius = 0.5;
  Triangulation<2> mesh;
  GridGenerator::hyper_shell(mesh, center, inner_radius, 1., 5);
  std::cout << mesh.n_active_cells();
  for (unsigned int pass = 0; pass < 3; ++pass)
    {
      for (const auto &cell : mesh.active_cell_iterators())
        for (const auto vertex : cell->vertex_indices())
          if (std::abs(center.distance(cell->vertex(vertex)) - inner_radius) <=
              1e-6 * inner_radius)
            {
              cell->set_refine_flag();
              break;
            }
      mesh.execute_coarsening_and_refinement();
      std::cout << ' ' << mesh.n_active_cells();
    }
  std::cout << '\n' << std::setprecision(std::numeric_limits<double>::max_digits10);

  const FE_Q<2> element(1);
  DoFHandler<2> handler(mesh);
  handler.distribute_dofs(element);
  print_snapshot(handler);
  DoFRenumbering::Cuthill_McKee(handler);
  print_snapshot(handler);
}
