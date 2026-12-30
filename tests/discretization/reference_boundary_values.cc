#include <deal.II/base/function_lib.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/numerics/vector_tools_boundary.h>

#include <iomanip>
#include <iostream>
#include <map>

namespace
{
  void
  print_values(const unsigned int degree,
               const unsigned int refinements,
               const bool colorize,
               const dealii::types::boundary_id boundary,
               const double value)
  {
    dealii::Triangulation<2> tria;
    dealii::GridGenerator::hyper_cube(tria, -1., 1., colorize);
    tria.refine_global(refinements);
    const dealii::FE_Q<2> element(degree);
    dealii::DoFHandler<2> dofs(tria);
    dofs.distribute_dofs(element);
    std::map<dealii::types::global_dof_index, double> expected;
    dealii::VectorTools::interpolate_boundary_values(
      dealii::MappingQ1<2>(), dofs, boundary, dealii::Functions::ConstantFunction<2>(value), expected);

    std::cout << degree << ' ' << refinements << ' ' << colorize << ' ' << boundary
              << ' ' << value << ' ' << dofs.n_dofs();
    for (const auto &[index, prescribed] : expected)
      std::cout << ' ' << index << ' ' << prescribed;
    std::cout << '\n';
  }
}

int
main()
{
  std::cout << std::setprecision(17);
  print_values(1, 5, false, 0, 0.);
  print_values(2, 1, false, 0, -2.25);
  for (const auto degree : {1U, 2U})
    for (const auto boundary : {0U, 1U, 2U, 3U})
      print_values(degree, 1, true, boundary, boundary % 2 == 0 ? 0. : 3.125);
}
