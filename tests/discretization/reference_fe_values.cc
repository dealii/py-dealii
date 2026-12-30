#include <deal.II/base/quadrature_lib.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/grid/grid_generator.h>

#include <iomanip>
#include <iostream>
#include <string_view>

int
main(int argc, char **argv)
{
  using namespace dealii;
  if (argc != 3)
    return 1;
  const unsigned int degree = std::string_view(argv[1]) == "1" ? 1 : 2;
  const bool distorted = std::string_view(argv[2]) == "distorted";
  Triangulation<2> tria;
  if (distorted)
    GridGenerator::hyper_ball(tria);
  else
    GridGenerator::subdivided_hyper_rectangle(
      tria, {2, 1}, Point<2>(1, -3), Point<2>(5, 3));

  const FE_Q<2> element(degree);
  const MappingQ1<2> mapping;
  const QGauss<2> quadrature(3);
  FEValues<2> fe(mapping, element, quadrature,
                 update_quadrature_points | update_JxW_values | update_values |
                   update_gradients | update_hessians);
  std::cout << std::setprecision(17);
  for (const auto &cell : tria.active_cell_iterators())
    {
      fe.reinit(cell);
      for (const auto q : fe.quadrature_point_indices())
        {
          const auto &point = fe.quadrature_point(q);
          std::cout << point[0] << ' ' << point[1] << ' ' << fe.JxW(q);
          for (const auto i : fe.dof_indices())
            {
              const auto gradient = fe.shape_grad(i, q);
              const auto hessian = fe.shape_hessian(i, q);
              std::cout << ' ' << fe.shape_value(i, q)
                        << ' ' << gradient[0] << ' ' << gradient[1]
                        << ' ' << hessian[0][0] << ' ' << hessian[0][1]
                        << ' ' << hessian[1][0] << ' ' << hessian[1][1];
            }
          std::cout << '\n';
        }
    }
}
