#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/mapping.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/grid/grid_generator.h>

#include <iomanip>
#include <iostream>
#include <vector>

namespace
{
  void
  print_points(const char *family,
               const dealii::Triangulation<2> &mesh,
               const dealii::FiniteElement<2> &element,
               const dealii::Mapping<2> &mapping)
  {
    dealii::DoFHandler<2> dofs(mesh);
    dofs.distribute_dofs(element);

    // Map reference coordinates cell by cell with independently distributed
    // DoF indices, without using DoFTools.
    std::vector<dealii::Point<2>> points(dofs.n_dofs());
    std::vector<dealii::types::global_dof_index> indices(element.n_dofs_per_cell());
    for (const auto &cell : dofs.active_cell_iterators())
      {
        cell->get_dof_indices(indices);
        for (unsigned int i = 0; i < indices.size(); ++i)
          points[indices[i]] =
            mapping.transform_unit_to_real_cell(cell, element.unit_support_point(i));
      }

    std::cout << family << ' ' << element.degree << ' ' << element.n_components();
    for (const auto &point : points)
      std::cout << ' ' << point[0] << ' ' << point[1];
    std::cout << '\n';
  }
}

int
main()
{
  const dealii::Point<2> lo(1, -3), hi(5, 3);
  dealii::Triangulation<2> quads, triangles;
  dealii::GridGenerator::subdivided_hyper_rectangle(quads, {2, 3}, lo, hi);
  dealii::GridGenerator::subdivided_hyper_rectangle_with_simplices(
    triangles, {2, 3}, lo, hi);
  const dealii::MappingQ1<2> quad_mapping;
  const auto &triangle_mapping = dealii::get_default_linear_mapping(triangles);

  std::cout << std::setprecision(17);
  for (const auto degree : {1U, 2U})
    {
      const dealii::FE_Q<2> q(degree);
      print_points("Q", quads, q, quad_mapping);
      print_points("Q", quads, dealii::FESystem<2>(q, 2), quad_mapping);
      print_points("P", triangles, dealii::FE_SimplexP<2>(degree), triangle_mapping);
    }
}
