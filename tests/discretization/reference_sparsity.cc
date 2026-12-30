#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>

#include <iostream>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

namespace
{
  void
  print_couplings(const char *fixture,
                  const dealii::Triangulation<2> &mesh,
                  const dealii::FiniteElement<2> &element)
  {
    using Index = dealii::types::global_dof_index;
    using Coupling = std::pair<Index, Index>;

    dealii::DoFHandler<2> handler(mesh);
    handler.distribute_dofs(element);

    std::set<Coupling> cell_union;
    std::vector<Index> indices(element.n_dofs_per_cell());
    for (const auto &cell : handler.active_cell_iterators())
      {
        cell->get_dof_indices(indices);
        for (const auto i : indices)
          for (const auto j : indices)
            cell_union.emplace(i, j);
      }

    dealii::DynamicSparsityPattern pattern(handler.n_dofs());
    dealii::DoFTools::make_sparsity_pattern(handler, pattern);
    std::set<Coupling> native;
    for (const auto &entry : pattern)
      native.emplace(entry.row(), entry.column());
    if (native != cell_union)
      throw std::runtime_error("native graph differs from the active-cell coupling union");

    std::cout << fixture << ' ' << handler.n_dofs() << ' ' << pattern.bandwidth();
    for (const auto &[row, column] : native)
      std::cout << ' ' << row << ' ' << column;
    std::cout << '\n';
  }
}

int
main()
{
  const dealii::Point<2> lo(0, 0), hi(1, 1);
  dealii::Triangulation<2> quads, triangles;
  dealii::GridGenerator::subdivided_hyper_rectangle(quads, {2, 2}, lo, hi);
  print_couplings("square", quads, dealii::FE_Q<2>(1));
  for (const auto &cell : quads.active_cell_iterators())
    if (cell->center()[0] < .5 && cell->center()[1] < .5)
      cell->set_refine_flag();
  quads.execute_coarsening_and_refinement();
  print_couplings("adaptive", quads, dealii::FE_Q<2>(2));
  dealii::GridGenerator::subdivided_hyper_rectangle_with_simplices(triangles, {2, 2}, lo, hi);
  print_couplings("simplex", triangles, dealii::FE_SimplexP<2>(2));
}
