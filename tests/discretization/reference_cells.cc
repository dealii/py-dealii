#include <deal.II/base/quadrature_lib.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping.h>
#include <deal.II/grid/grid_generator.h>

#include <iomanip>
#include <iostream>

namespace
{
  // Independent of the Python bindings and assembly bridge.
  template <typename Element>
  void
  evaluate_rectangle(const char *name, const bool simplices)
  {
    dealii::Triangulation<2> tria;
    const dealii::Point<2> lo(1, 2), hi(3, 5);
    if (simplices)
      dealii::GridGenerator::subdivided_hyper_rectangle_with_simplices(
        tria, {2, 3}, lo, hi, true);
    else
      dealii::GridGenerator::subdivided_hyper_rectangle(tria, {2, 3}, lo, hi, true);

    Element linear(1), quadratic(2);
    dealii::DoFHandler<2> dofs(tria);
    dofs.distribute_dofs(linear);
    const auto linear_size = dofs.n_dofs();
    dofs.distribute_dofs(quadratic);
    const auto &mapping = dealii::get_default_linear_mapping(tria);
    const dealii::Quadrature<2> rule = simplices ?
      dealii::Quadrature<2>(dealii::QGaussSimplex<2>(3)) :
      dealii::Quadrature<2>(dealii::QGauss<2>(3));
    dealii::FEValues<2> values(mapping, quadratic, rule,
      dealii::update_quadrature_points | dealii::update_JxW_values);
    double area = 0, x_moment = 0, y_moment = 0, mixed_moment = 0;
    for (const auto &cell : dofs.active_cell_iterators())
      {
        values.reinit(cell);
        for (const auto q : values.quadrature_point_indices())
          {
            const auto &point = values.quadrature_point(q);
            const double weight = values.JxW(q);
            area += weight;
            x_moment += point[0] * weight;
            y_moment += point[1] * weight;
            mixed_moment += point[0] * point[0] * point[1] * weight;
          }
      }

    std::cout << name << ' ' << tria.n_active_cells() << ' ' << linear_size
              << ' ' << dofs.n_dofs() << ' ' << std::setprecision(17)
              << area << ' ' << x_moment << ' ' << y_moment << ' ' << mixed_moment;
    for (const auto id : tria.get_boundary_ids())
      std::cout << ' ' << static_cast<unsigned int>(id);
    std::cout << '\n';
  }
}

int
main()
{
  evaluate_rectangle<dealii::FE_Q<2>>("quadrilateral", false);
  evaluate_rectangle<dealii::FE_SimplexP<2>>("triangle", true);
}
