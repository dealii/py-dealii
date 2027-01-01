#include <deal.II/base/quadrature_lib.h>
#include <deal.II/fe/fe_nothing.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>

#include <iomanip>
#include <iostream>
#include <limits>

int
main()
{
  using namespace dealii;
  Triangulation<2> tria;
  GridGenerator::hyper_ball(tria);
  const FE_Nothing<2> element;
  const QGauss<2> cell_rule(4);
  const QGauss<1> face_rule(4);
  std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
  for (unsigned int level = 0; level <= 5; ++level)
    {
      for (unsigned int degree = 1; degree <= 4; ++degree)
        {
          const MappingQ<2> mapping(degree);
          FEValues<2> cell_values(mapping, element, cell_rule, update_JxW_values);
          FEFaceValues<2> face_values(mapping, element, face_rule, update_JxW_values);
          double area = 0.;
          double perimeter = 0.;
          for (const auto &cell : tria.active_cell_iterators())
            {
              cell_values.reinit(cell);
              for (const double weight : cell_values.get_JxW_values())
                area += weight;
              for (const auto face : cell->face_indices())
                if (cell->at_boundary(face))
                  {
                    face_values.reinit(cell, face);
                    for (const double weight : face_values.get_JxW_values())
                      perimeter += weight;
                  }
            }
          std::cout << level << ' ' << degree << ' ' << tria.n_active_cells()
                    << ' ' << area << ' ' << perimeter << '\n';
        }
      if (level < 5)
        tria.refine_global(1);
    }
}
