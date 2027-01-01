#include <deal.II/base/function.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/vector.h>
#include <deal.II/numerics/vector_tools_project.h>

#include <array>
#include <iomanip>
#include <iostream>

namespace
{
  class Pressure : public dealii::Function<2>
  {
  public:
    double value(const dealii::Point<2> &point, const unsigned int) const override
    {
      // Step-24 initial pressure disks. The Function overload integrates these
      // values independently of our quadrature sample binding.
      constexpr std::array<std::array<double, 3>, 5> disks{{
        {0., 0., .025}, {-.135, 0., .05}, {.17, 0., .03},
        {-.25, 0., .02}, {-.05, -.15, .015},
      }};
      for (const auto &[x, y, radius] : disks)
        if (point.distance(dealii::Point<2>(x, y)) < radius)
          return 1.;
      return 0.;
    }
  };
}

int main()
{
  dealii::Triangulation<2> mesh;
  dealii::GridGenerator::hyper_ball(mesh);
  mesh.refine_global(5);
  const dealii::FE_Q<2> element(1);
  dealii::DoFHandler<2> handler(mesh);
  handler.distribute_dofs(element);
  dealii::AffineConstraints<double> constraints;
  constraints.close();
  dealii::Vector<double> coefficients(handler.n_dofs());
  dealii::VectorTools::project(dealii::MappingQ1<2>(), handler, constraints,
                               dealii::QGauss<2>(2), Pressure(), coefficients);
  std::cout << std::setprecision(17);
  for (const double value : coefficients)
    std::cout << value << '\n';
}
