#include <deal.II/base/quadrature_lib.h>
#include <deal.II/fe/fe_nothing.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/grid/grid_generator.h>

#include <iomanip>
#include <iostream>

int main()
{
  using namespace dealii;
  const MappingQ1<2> mapping;
  const FE_Nothing<2> element;
  FEValues<2> volume(mapping, element, QGauss<2>(4), update_JxW_values);
  FEFaceValues<2> boundary(mapping, element, QGauss<1>(4),
                          update_JxW_values | update_normal_vectors);
  std::cout << std::setprecision(17);
  for (const bool disk : {false, true})
    {
      Triangulation<2> mesh;
      if (disk)
        GridGenerator::hyper_ball(mesh);
      else
        GridGenerator::hyper_cube(mesh);
      for (const auto &cell : mesh.active_cell_iterators())
        {
          volume.reinit(cell);
          for (const auto q : volume.quadrature_point_indices())
            std::cout << disk << ' ' << cell->active_cell_index() << " -1 " << q << ' '
                      << volume.JxW(q) << " 0 0\n";
          for (const auto f : cell->face_indices())
            if (cell->face(f)->at_boundary())
              {
                boundary.reinit(cell, f);
                for (const auto q : boundary.quadrature_point_indices())
                  {
                    const auto normal = boundary.normal_vector(q);
                    std::cout << disk << ' ' << cell->active_cell_index() << ' ' << f << ' '
                              << q << ' ' << boundary.JxW(q) << ' ' << normal[0] << ' '
                              << normal[1] << '\n';
                  }
              }
        }
    }
}
