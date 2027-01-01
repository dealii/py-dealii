#include <deal.II/base/quadrature_lib.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>

#include <iomanip>
#include <iostream>
#include <vector>

int
main()
{
  using namespace dealii;
  Triangulation<2> mesh;
  GridGenerator::subdivided_hyper_rectangle_with_simplices(
    mesh, {1, 1}, Point<2>(0., 0.), Point<2>(1., 1.));
  const auto &mapping = get_default_linear_mapping(mesh);
  const QGaussSimplex<2> rule(2);
  std::cout << std::setprecision(17);
  for (const unsigned int degree : {0, 1, 2, 3})
    {
      const FE_SimplexDGP<2> element(degree);
      DoFHandler<2> layout(mesh);
      layout.distribute_dofs(element);
      FEValues<2> values(mapping, element, rule, update_quadrature_points | update_JxW_values);
      std::vector<types::global_dof_index> indices(element.n_dofs_per_cell());
      if (degree == 1)
        {
          DynamicSparsityPattern flux(layout.n_dofs());
          DoFTools::make_flux_sparsity_pattern(layout, flux);
          std::cout << "flux " << layout.n_dofs();
          for (const auto &entry : flux)
            std::cout << ' ' << entry.row() << ' ' << entry.column();
          std::cout << '\n';
        }
      for (const auto &cell : layout.active_cell_iterators())
        {
          cell->get_dof_indices(indices);
          values.reinit(cell);
          double integral = 0.;
          for (const auto q : values.quadrature_point_indices())
            {
              const auto &point = values.quadrature_point(q);
              integral += (1. + point[0] + 2. * point[1]) * values.JxW(q);
            }
          std::cout << degree << ' ' << cell->active_cell_index() << ' ' << integral;
          for (const auto index : indices)
            std::cout << ' ' << index;
          std::cout << '\n';
        }
    }
}
