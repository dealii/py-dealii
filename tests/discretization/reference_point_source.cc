#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/lac/vector.h>
#include <deal.II/numerics/vector_tools_point_value.h>

#include <array>
#include <iomanip>
#include <iostream>

int main()
{
  using namespace dealii;
  Triangulation<2> tria;
  GridGenerator::hyper_cube(tria, -1., 1.);
  tria.refine_global(2);
  const MappingQ1<2> mapping;
  const std::array<Point<2>, 3> points{
    Point<2>(.75, .75), Point<2>(.61, -.28), Point<2>(0., -.17)};
  std::cout << std::setprecision(17);
  for (const auto degree : {1U, 2U})
    {
      const FE_Q<2> element(degree);
      DoFHandler<2> dofs(tria);
      dofs.distribute_dofs(element);
      Vector<double> load(dofs.n_dofs());
      for (const auto &point : points)
        {
          VectorTools::create_point_source_vector(mapping, dofs, point, load);
          std::cout << degree << ' ' << point[0] << ' ' << point[1];
          for (const auto value : load)
            std::cout << ' ' << value;
          std::cout << '\n';
        }
    }
}
