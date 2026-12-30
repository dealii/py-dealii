#include <deal.II/base/function_lib.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/numerics/vector_tools_boundary.h>

#include <iomanip>
#include <iostream>
#include <map>

namespace
{
  class CoordinateValues : public dealii::Function<2>
  {
  public:
    double
    value(const dealii::Point<2> &point, const unsigned int = 0) const override
    {
      return 2. * point[0] * point[0] + point[1] * point[1] - point[1];
    }
  };

  void
  print_coordinate_values(const bool simplex, const unsigned int degree)
  {
    using namespace dealii;
    Triangulation<2> tria;
    const Point<2> lower(-1., -2.), upper(2., 1.);
    const FE_Q<2> tensor_element(degree);
    const FE_SimplexP<2> simplex_element(degree);
    const FiniteElement<2> *element = &tensor_element;
    if (simplex)
      {
        GridGenerator::subdivided_hyper_rectangle_with_simplices(
          tria, {2, 3}, lower, upper, true);
        element = &simplex_element;
      }
    else
      GridGenerator::subdivided_hyper_rectangle(tria, {2, 3}, lower, upper, true);

    DoFHandler<2> dofs(tria);
    dofs.distribute_dofs(*element);
    const auto &mapping = get_default_linear_mapping(tria);
    for (const auto boundary : tria.get_boundary_ids())
      {
        std::map<types::global_dof_index, double> expected;
        VectorTools::interpolate_boundary_values(mapping, dofs, boundary,
                                                 CoordinateValues(), expected);
        std::cout << (simplex ? "P" : "Q") << ' ' << degree << ' ' << boundary
                  << ' ' << dofs.n_dofs();
        for (const auto &[index, prescribed] : expected)
          std::cout << ' ' << index << ' ' << prescribed;
        std::cout << '\n';
      }
  }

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
  for (const auto degree : {1U, 2U})
    {
      print_coordinate_values(false, degree);
      print_coordinate_values(true, degree);
    }
}
