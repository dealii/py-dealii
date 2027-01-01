#include <deal.II/base/function.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/vector.h>
#include <deal.II/numerics/vector_tools_interpolate.h>
#include <deal.II/numerics/vector_tools_point_value.h>

#include <array>
#include <iomanip>
#include <iostream>

namespace
{
  using namespace dealii;

  class Field : public Function<2>
  {
  public:
    explicit Field(const unsigned int components) : Function<2>(components) {}

    double value(const Point<2> &point, const unsigned int component) const override
    {
      const auto x = point[0], y = point[1];
      return component == 0 ? 1. + 2. * x - 3. * y + x * y : y - 2. * x;
    }
  };

  void
  print_case(const FiniteElement<2> &element, const bool adaptive)
  {
    Triangulation<2> tria;
    GridGenerator::hyper_cube(tria, -1., 1.);
    tria.refine_global(2);
    if (adaptive)
      {
        tria.begin_active()->set_refine_flag();
        tria.execute_coarsening_and_refinement();
      }

    DoFHandler<2> dofs(tria);
    dofs.distribute_dofs(element);
    const MappingQ1<2> mapping;
    const auto components = element.n_components();
    Vector<double> coefficients(dofs.n_dofs());
    VectorTools::interpolate(mapping, dofs, Field(components), coefficients);
    AffineConstraints<double> constraints;
    DoFTools::make_hanging_node_constraints(dofs, constraints);
    constraints.close();
    for (const auto &row : constraints.get_lines())
      coefficients[row.index] = 123.;
    constraints.distribute(coefficients);

    const std::array<Point<2>, 6> points{Point<2>(.5, .5), Point<2>(.37, -.21),
                                       Point<2>(-.5, -.75), Point<2>(0., -.2),
                                       Point<2>(1., .17), Point<2>(-.81, -.78)};
    Vector<double> values(components);
    for (const auto &point : points)
      {
        VectorTools::point_value(mapping, dofs, coefficients, point, values);
        std::cout << components << ' ' << adaptive << ' ' << dofs.n_dofs() << ' '
                  << point[0] << ' ' << point[1];
        for (const auto value : values)
          std::cout << ' ' << value;
        std::cout << '\n';
      }
  }
}

int main()
{
  std::cout << std::setprecision(17);
  print_case(FE_Q<2>(1), false);
  print_case(FESystem<2>(FE_Q<2>(1), 2), false);
  print_case(FE_Q<2>(1), true);
}
