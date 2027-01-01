#include <deal.II/base/quadrature_lib.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe_raviart_thomas.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_in.h>

#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace
{
  using namespace dealii;

  void
  print_samples(const bool distorted,
                const unsigned int order,
                const DoFHandler<2>::active_cell_iterator &cell,
                const int face,
                const FEValuesBase<2> &values)
  {
    std::vector<types::global_dof_index> indices(values.get_fe().n_dofs_per_cell());
    cell->get_dof_indices(indices);
    const auto &view = values[FEValuesExtractors::Vector(0)];
    std::cout << distorted << ' ' << order << ' ' << cell->active_cell_index()
              << ' ' << face << ' ' << values.n_quadrature_points;
    for (const auto i : indices)
      std::cout << ' ' << i;
    for (const auto q : values.quadrature_point_indices())
      {
        const auto &point = values.quadrature_point(q);
        std::cout << ' ' << point[0] << ' ' << point[1] << ' ' << values.JxW(q);
        if (face >= 0)
          {
            const auto &normal = values.normal_vector(q);
            std::cout << ' ' << normal[0] << ' ' << normal[1];
          }
        for (const auto i : values.dof_indices())
          {
            const auto vector = view.value(i, q);
            std::cout << ' ' << vector[0] << ' ' << vector[1] << ' ' << view.divergence(i, q);
          }
      }
    std::cout << '\n';
  }
}

int
main(int argc, char **argv)
{
  using namespace dealii;
  if (argc != 2)
    throw std::invalid_argument("expected the distorted UCD fixture");
  std::cout << std::setprecision(17);
  for (const bool distorted : {false, true})
    {
      Triangulation<2> mesh;
      if (distorted)
        {
          std::ifstream input(argv[1]);
          GridIn<2> reader(mesh);
          reader.read_ucd(input);
        }
      else
        GridGenerator::subdivided_hyper_rectangle(
          mesh, {2, 1}, Point<2>(0., 0.), Point<2>(2., 1.));

      const MappingQ1<2> mapping;
      for (const unsigned int order : {0, 1})
        {
          const FE_RaviartThomas<2> element(order);
          DoFHandler<2> layout(mesh);
          layout.distribute_dofs(element);
          const auto flags = update_values | update_gradients | update_quadrature_points |
                                 update_JxW_values;
          FEValues<2> volume(mapping, element, QGauss<2>(3), flags);
          FEFaceValues<2> surface(mapping, element, QGauss<1>(3), flags | update_normal_vectors);
          for (const auto &cell : layout.active_cell_iterators())
            {
              volume.reinit(cell);
              print_samples(distorted, order, cell, -1, volume);
              for (const auto face : cell->face_indices())
                {
                  surface.reinit(cell, face);
                  print_samples(distorted, order, cell, face, surface);
                }
            }
        }
    }
}
