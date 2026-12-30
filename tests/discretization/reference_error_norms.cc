#include <deal.II/base/quadrature_lib.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/vector.h>
#include <deal.II/numerics/vector_tools_interpolate.h>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>

namespace
{
  using namespace dealii;

  class Field : public Function<2>
  {
  public:
    double
    value(const Point<2> &point, const unsigned int) const override
    {
      const auto x = point[0], y = point[1];
      return x * x * x - 0.4 * y * y + 0.5 * x * y;
    }
  };

  void
  run(const unsigned int degree, const bool mapped)
  {
    Triangulation<2> mesh;
    if (mapped)
      GridGenerator::hyper_ball(mesh, Point<2>(0.4, -0.6), 1.3);
    else
      {
        GridGenerator::subdivided_hyper_rectangle(
          mesh, {2, 2}, Point<2>(-1., -1.), Point<2>(1., 1.), true);
        mesh.begin_active()->set_refine_flag();
        mesh.execute_coarsening_and_refinement();
      }

    const MappingQ1<2> mapping;
    const FE_Q<2> element(degree);
    DoFHandler<2> dofs(mesh);
    dofs.distribute_dofs(element);
    Vector<double> solution(dofs.n_dofs());
    VectorTools::interpolate(mapping, dofs, Field(), solution);
    AffineConstraints<double> constraints;
    DoFTools::make_hanging_node_constraints(dofs, constraints);
    constraints.close();
    constraints.distribute(solution);

    const Quadrature<2> rule = mapped
      ? QIterated<2>(QTrapezoid<1>(), 3)
      : Quadrature<2>({Point<2>(1., 0.8), Point<2>(0.1, 0.2), Point<2>(0.7, 0.4)},
                      {0.6, 0.5, -0.1});
    FEValues<2> fe_values(mapping, element, rule,
                          update_values | update_gradients | update_quadrature_points |
                          update_JxW_values);
    std::vector<double> field(rule.size());
    std::vector<Tensor<1, 2>> gradients(rule.size());

    std::cout << degree << ' ' << mapped << ' ' << mesh.n_active_cells() << '\n';
    for (const double value : solution)
      std::cout << value << ' ';
    std::cout << '\n';

    double sum_value = 0., sum_gradient = 0., maximum = 0.;
    for (const auto &cell : dofs.active_cell_iterators())
      {
        fe_values.reinit(cell);
        fe_values.get_function_values(solution, field);
        fe_values.get_function_gradients(solution, gradients);
        double value_error = 0., gradient_error = 0., maximum_error = 0.;
        for (const auto q : fe_values.quadrature_point_indices())
          {
            const auto &point = fe_values.quadrature_point(q);
            const auto x = point[0], y = point[1];
            const double value = 1.5 + 0.7 * x * x + 0.4 * x * y + 0.2 * y * y - field[q];
            const double dx = 1.4 * x + 0.4 * y - gradients[q][0];
            const double dy = 0.4 * x + 0.4 * y - gradients[q][1];
            value_error += value * value * fe_values.JxW(q);
            gradient_error += (dx * dx + dy * dy) * fe_values.JxW(q);
            maximum_error = std::max(maximum_error, std::abs(value));
          }
        std::cout << cell->id().to_string() << ' ' << std::sqrt(value_error) << ' '
                  << std::sqrt(value_error + gradient_error) << ' ' << std::sqrt(gradient_error)
                  << ' ' << maximum_error << '\n';
        sum_value += value_error;
        sum_gradient += gradient_error;
        maximum = std::max(maximum, maximum_error);
      }
    std::cout << std::sqrt(sum_value) << ' ' << std::sqrt(sum_value + sum_gradient) << ' '
              << std::sqrt(sum_gradient) << ' ' << maximum << '\n';
  }
}

int
main()
{
  std::cout << std::setprecision(17);
  for (const auto degree : {1U, 2U})
    for (const bool mapped : {false, true})
      run(degree, mapped);
}
